// SPDX-License-Identifier: Apache-2.0
// Host AVX2 + OpenMP helpers for AutoE2E:
//   - cm_geometry_c: bit-exact cell-major cross-attention geometry table (host/geometry.py)
//   - rgb_u8_to_bgr_f32_lut: fused RGB uint8 -> BGR float32 LUT pass (api.py)
//   - downsample2x_aa_hwc3: exact 2x antialiased bilinear downsample for HWC float32 (api.py)
//
// Build:
//   g++ -O3 -march=x86-64-v3 -ffp-contract=off -fopenmp -shared -fPIC -std=c++17 _cm_geo.cpp -o _cm_geo.so

#pragma GCC optimize("fp-contract=off")

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#if defined(__AVX2__)
#include <immintrin.h>
#endif
#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

constexpr int BEV_H = 300;
constexpr int BEV_W = 200;
constexpr float DEPTH_EPS = 1e-5f;

struct ActiveGuard {
    std::atomic<int>& a;
    int val;
    explicit ActiveGuard(std::atomic<int>& x) : a(x), val(x.fetch_add(1, std::memory_order_relaxed) + 1) {}
    ~ActiveGuard() { a.fetch_sub(1, std::memory_order_relaxed); }
};

inline int32_t quantize_uv(float val, double scale) {
    double d = static_cast<double>(val);
    if (d < -64.0) {
        d = -64.0;
    } else if (d > 64.0) {
        d = 64.0;
    }
    return static_cast<int32_t>(static_cast<int64_t>(std::nearbyint(d * scale)));
}

}  // namespace

extern "C" {

// Build CmGeometry (table [60000, 32] int32, observed [60000] float32, vis_rows [V] int32) bit-exact with
// host.geometry.cm_geometry. Returns the maximum number of cameras seeing any cell (caller checks > slots).
int cm_geometry_c(const float* P, const float* X, const float* Y, const float* Z,
                  int V, float fimage, double scale, int slots, int max_threads,
                  int32_t* table, float* observed, int32_t* vis_rows) {
    static std::atomic<int> active_calls{0};
    ActiveGuard guard(active_calls);

    const int n_init_slots = slots > 2 ? slots : 2;
    // Matches MKL sgemm (1..8 threads): standard sequential FMA for M = 3*V >= 16 (6-cam),
    // exact non-FMA sequential ((a0*x + a1*y) + a2*z) + a3 for M < 16 (1-cam front).
    const bool use_m0 = (3 * V >= 16);
    const bool pow2_img = (fimage > 0.0f) && (std::floor(fimage) == fimage) &&
                          ((static_cast<int>(fimage) & (static_cast<int>(fimage) - 1)) == 0);
    const float inv_img = 1.0f / fimage;

    for (int v = 0; v < V; ++v) {
        vis_rows[v] = 0;
    }

    int nthreads = 1;
#ifdef _OPENMP
    // Parallelize across rows when called sequentially; when invoked concurrently from a Python
    // ThreadPoolExecutor (guard.val > 1), run single-threaded per call to prevent oversubscription.
    if (guard.val == 1 && max_threads > 1) {
        nthreads = max_threads;
    }
#endif

    int max_cnt = 0;
    int32_t per_thread_vis[64 * 16] = {0};

    #pragma omp parallel num_threads(nthreads) reduction(max:max_cnt)
    {
#ifdef _OPENMP
        const int tid = omp_get_thread_num();
#else
        const int tid = 0;
#endif
        int32_t* my_vis = (tid < 64 && V <= 16) ? (per_thread_vis + tid * 16) : nullptr;
        int32_t cnt_c[BEV_W];

#if defined(__AVX2__) && defined(__FMA__)
        const __m256i vzero_i = _mm256_setzero_si256();
        alignas(32) int32_t init_slot_arr[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int s = 0; s < n_init_slots && s < 8; ++s) {
            init_slot_arr[s] = -1;
        }
        const __m256i vinit_slot = _mm256_load_si256(reinterpret_cast<const __m256i*>(init_slot_arr));
        const __m256 veps = _mm256_set1_ps(DEPTH_EPS);
        const __m256 vzero = _mm256_setzero_ps();
        const __m256 vone = _mm256_set1_ps(1.0f);
        const __m256 vinv = _mm256_set1_ps(inv_img);
        const __m256 vfimg = _mm256_set1_ps(fimage);
#endif

        #pragma omp for schedule(static)
        for (int r = 0; r < BEV_H; ++r) {
            const float x = X[r];
            int32_t* row_tbl = table + static_cast<std::size_t>(r) * BEV_W * 32;
            for (int c = 0; c < BEV_W; ++c) {
                int32_t* tr = row_tbl + c * 32;
#if defined(__AVX2__) && defined(__FMA__)
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(tr + 0), vzero_i);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(tr + 8), vzero_i);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(tr + 16), vinit_slot);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(tr + 24), vzero_i);
                for (int s = 8; s < n_init_slots && s < 16; ++s) {
                    tr[16 + s] = -1;
                }
#else
                std::memset(tr, 0, sizeof(int32_t) * 32);
                for (int s = 0; s < n_init_slots && s < 16; ++s) {
                    tr[16 + s] = -1;
                }
#endif
                cnt_c[c] = 0;
            }

            for (int v = 0; v < V; ++v) {
                const float* Pv = P + v * 12;
                int v_vis = 0;

                const float a0x_x = Pv[0] * x, a1_x = Pv[1], a2_x = Pv[2], a3_x = Pv[3];
                const float a0x_y = Pv[4] * x, a1_y = Pv[5], a2_y = Pv[6], a3_y = Pv[7];
                const float a0x_z = Pv[8] * x, a1_z = Pv[9], a2_z = Pv[10], a3_z = Pv[11];

#if defined(__AVX2__) && defined(__FMA__)
                const __m256 va0x_x = _mm256_set1_ps(a0x_x), va1_x = _mm256_set1_ps(a1_x);
                const __m256 va2_x = _mm256_set1_ps(a2_x), va3_x = _mm256_set1_ps(a3_x);
                const __m256 va0x_y = _mm256_set1_ps(a0x_y), va1_y = _mm256_set1_ps(a1_y);
                const __m256 va2_y = _mm256_set1_ps(a2_y), va3_y = _mm256_set1_ps(a3_y);
                const __m256 va0x_z = _mm256_set1_ps(a0x_z), va1_z = _mm256_set1_ps(a1_z);
                const __m256 va2_z = _mm256_set1_ps(a2_z), va3_z = _mm256_set1_ps(a3_z);

                for (int c = 0; c < BEV_W; c += 8) {
                    const __m256 vy = _mm256_loadu_ps(Y + c);
                    const __m256 sx = use_m0 ? _mm256_fmadd_ps(va1_x, vy, va0x_x)
                                             : _mm256_add_ps(va0x_x, _mm256_mul_ps(va1_x, vy));
                    const __m256 sy = use_m0 ? _mm256_fmadd_ps(va1_y, vy, va0x_y)
                                             : _mm256_add_ps(va0x_y, _mm256_mul_ps(va1_y, vy));
                    const __m256 sz = use_m0 ? _mm256_fmadd_ps(va1_z, vy, va0x_z)
                                             : _mm256_add_ps(va0x_z, _mm256_mul_ps(va1_z, vy));

                    alignas(32) float u_tmp[4][8];
                    alignas(32) float v_tmp[4][8];
                    __m256 any_ok = vzero;
                    for (int p = 0; p < 4; ++p) {
                        const __m256 vz = _mm256_set1_ps(Z[p]);
                        const __m256 px = use_m0 ? _mm256_add_ps(_mm256_fmadd_ps(va2_x, vz, sx), va3_x)
                                                 : _mm256_add_ps(_mm256_add_ps(sx, _mm256_mul_ps(va2_x, vz)), va3_x);
                        const __m256 py = use_m0 ? _mm256_add_ps(_mm256_fmadd_ps(va2_y, vz, sy), va3_y)
                                                 : _mm256_add_ps(_mm256_add_ps(sy, _mm256_mul_ps(va2_y, vz)), va3_y);
                        const __m256 pz = use_m0 ? _mm256_add_ps(_mm256_fmadd_ps(va2_z, vz, sz), va3_z)
                                                 : _mm256_add_ps(_mm256_add_ps(sz, _mm256_mul_ps(va2_z, vz)), va3_z);
                        const __m256 d = _mm256_max_ps(pz, veps);
                        __m256 u = _mm256_div_ps(px, d);
                        __m256 v_ = _mm256_div_ps(py, d);
                        if (pow2_img) {
                            u = _mm256_mul_ps(u, vinv);
                            v_ = _mm256_mul_ps(v_, vinv);
                        } else {
                            u = _mm256_div_ps(u, vfimg);
                            v_ = _mm256_div_ps(v_, vfimg);
                        }
                        _mm256_store_ps(u_tmp[p], u);
                        _mm256_store_ps(v_tmp[p], v_);
                        const __m256 ok_d = _mm256_cmp_ps(pz, veps, _CMP_GT_OQ);
                        const __m256 ok_u = _mm256_and_ps(_mm256_cmp_ps(u, vzero, _CMP_GE_OQ),
                                                          _mm256_cmp_ps(u, vone, _CMP_LE_OQ));
                        const __m256 ok_v = _mm256_and_ps(_mm256_cmp_ps(v_, vzero, _CMP_GE_OQ),
                                                          _mm256_cmp_ps(v_, vone, _CMP_LE_OQ));
                        any_ok = _mm256_or_ps(any_ok, _mm256_and_ps(ok_d, _mm256_and_ps(ok_u, ok_v)));
                    }
                    int mask = _mm256_movemask_ps(any_ok);
                    while (mask) {
                        const int bit = __builtin_ctz(mask);
                        mask &= mask - 1;
                        const int cc = c + bit;
                        v_vis++;
                        const int slot = cnt_c[cc]++;
                        if (slot < slots) {
                            int32_t* tr = row_tbl + cc * 32;
                            const int base = 8 * slot;
                            for (int p = 0; p < 4; ++p) {
                                tr[base + 2 * p] = quantize_uv(u_tmp[p][bit], scale);
                                tr[base + 2 * p + 1] = quantize_uv(v_tmp[p][bit], scale);
                            }
                            tr[16 + slot] = v;
                        }
                    }
                }
#else
                for (int c = 0; c < BEV_W; ++c) {
                    const float y = Y[c];
                    const float sx = use_m0 ? std::fmaf(a1_x, y, a0x_x) : (a0x_x + a1_x * y);
                    const float sy = use_m0 ? std::fmaf(a1_y, y, a0x_y) : (a0x_y + a1_y * y);
                    const float sz = use_m0 ? std::fmaf(a1_z, y, a0x_z) : (a0x_z + a1_z * y);
                    float u_tmp[4], v_tmp[4];
                    bool any_ok = false;
                    for (int p = 0; p < 4; ++p) {
                        const float px = use_m0 ? (std::fmaf(a2_x, Z[p], sx) + a3_x) : ((sx + a2_x * Z[p]) + a3_x);
                        const float py = use_m0 ? (std::fmaf(a2_y, Z[p], sy) + a3_y) : ((sy + a2_y * Z[p]) + a3_y);
                        const float pz = use_m0 ? (std::fmaf(a2_z, Z[p], sz) + a3_z) : ((sz + a2_z * Z[p]) + a3_z);
                        const float d = pz > DEPTH_EPS ? pz : DEPTH_EPS;
                        const float u = pow2_img ? ((px / d) * inv_img) : ((px / d) / fimage);
                        const float v_ = pow2_img ? ((py / d) * inv_img) : ((py / d) / fimage);
                        u_tmp[p] = u;
                        v_tmp[p] = v_;
                        if (pz > DEPTH_EPS && u >= 0.0f && u <= 1.0f && v_ >= 0.0f && v_ <= 1.0f) {
                            any_ok = true;
                        }
                    }
                    if (any_ok) {
                        v_vis++;
                        const int slot = cnt_c[c]++;
                        if (slot < slots) {
                            int32_t* tr = row_tbl + c * 32;
                            const int base = 8 * slot;
                            for (int p = 0; p < 4; ++p) {
                                tr[base + 2 * p] = quantize_uv(u_tmp[p], scale);
                                tr[base + 2 * p + 1] = quantize_uv(v_tmp[p], scale);
                            }
                            tr[16 + slot] = v;
                        }
                    }
                }
#endif
                if (my_vis) {
                    my_vis[v] += v_vis;
                } else {
                    #pragma omp atomic
                    vis_rows[v] += v_vis;
                }
            }

            float* obs_row = observed + static_cast<std::size_t>(r) * BEV_W;
            for (int c = 0; c < BEV_W; ++c) {
                const int cnt = cnt_c[c];
                row_tbl[c * 32 + 18] = cnt;
                obs_row[c] = cnt > 0 ? 1.0f : 0.0f;
                if (cnt > max_cnt) {
                    max_cnt = cnt;
                }
            }
        }
    }

    if (V > 0 && V <= 16) {
        const int nt_used = nthreads < 64 ? nthreads : 64;
        for (int t = 0; t < nt_used; ++t) {
            for (int v = 0; v < V; ++v) {
                vis_rows[v] += per_thread_vis[t * 16 + v];
            }
        }
    }
    return max_cnt;
}

// RGB uint8 [H, W, 3] -> BGR float32 [H, W, 3] via a precomputed [3, 256] float32 LUT
// (lut[0] for output B <- input R[2], lut[1] for G <- R[1], lut[2] for R <- R[0]).
void rgb_u8_to_bgr_f32_lut(const uint8_t* __restrict rgb, const float* __restrict lut,
                           float* __restrict out, int n_pixels) {
    const float* l0 = lut;
    const float* l1 = lut + 256;
    const float* l2 = lut + 512;
    for (int i = 0; i < n_pixels; ++i) {
        const uint8_t r = rgb[3 * i + 0];
        const uint8_t g = rgb[3 * i + 1];
        const uint8_t b = rgb[3 * i + 2];
        out[3 * i + 0] = l0[b];
        out[3 * i + 1] = l1[g];
        out[3 * i + 2] = l2[r];
    }
}

static inline uint16_t f32_to_bf16_rne(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

// RGB uint8 [H, W, 3] -> BGR bfloat16 (uint16 bits) [H, W, 3] via precomputed [3, 256] bf16 LUT.
// Bit-identical to rgb_u8_to_bgr_f32_lut followed by RNE float32 -> bfloat16 conversion.
void rgb_u8_to_bgr_bf16_lut(const uint8_t* __restrict rgb, const uint16_t* __restrict lut_bf16,
                            uint16_t* __restrict out, int n_pixels) {
    const uint16_t* l0 = lut_bf16;
    const uint16_t* l1 = lut_bf16 + 256;
    const uint16_t* l2 = lut_bf16 + 512;
    for (int i = 0; i < n_pixels; ++i) {
        const uint8_t r = rgb[3 * i + 0];
        const uint8_t g = rgb[3 * i + 1];
        const uint8_t b = rgb[3 * i + 2];
        out[3 * i + 0] = l0[b];
        out[3 * i + 1] = l1[g];
        out[3 * i + 2] = l2[r];
    }
}

// Fused L1-cache-resident pass for the front camera (H x W uint8 RGB, even H, W >= 4):
// emits BOTH the full-res BGR bfloat16 buffer [H, W, 3] AND the 2x antialiased bilinear
// downsampled BGR bfloat16 buffer [H/2, W/2, 3], bit-identical to rgb_u8_to_bgr_f32_lut +
// downsample2x_aa_hwc3 + RNE float32 -> bfloat16 without allocating the 12.6 MB f32 tensor.
void front_u8_to_bgr_bf16_2x(const uint8_t* __restrict rgb, const float* __restrict lut_f32,
                             const uint16_t* __restrict lut_bf16, uint16_t* __restrict out_full,
                             uint16_t* __restrict out_half, int H, int W) {
    const int ho = H / 2;
    const int wo = W / 2;
    const int n3 = wo * 3;
    const float w0 = 3.0f / 7.0f;
    const float w2 = 1.0f / 7.0f;
    const float* fl0 = lut_f32;
    const float* fl1 = lut_f32 + 256;
    const float* fl2 = lut_f32 + 512;
    const uint16_t* bl0 = lut_bf16;
    const uint16_t* bl1 = lut_bf16 + 256;
    const uint16_t* bl2 = lut_bf16 + 512;

    alignas(32) float src_stack[1024 * 3];
    alignas(32) float row_stack[4 * 1024 * 3];
    std::vector<float> src_heap, row_heap;
    float* srow = src_stack;
    if (W > 1024) {
        src_heap.resize(static_cast<std::size_t>(W) * 3);
        srow = src_heap.data();
    }
    float* row_base = row_stack;
    if (wo > 1024) {
        row_heap.resize(static_cast<std::size_t>(4) * n3);
        row_base = row_heap.data();
    }
    float* rowbuf[4] = {row_base, row_base + n3, row_base + 2 * n3, row_base + 3 * n3};

    auto horiz = [&](int sy, float* out_row) {
        const uint8_t* u = rgb + static_cast<std::size_t>(sy) * W * 3;
        uint16_t* bf = out_full + static_cast<std::size_t>(sy) * W * 3;
        for (int x = 0; x < W; ++x) {
            const uint8_t r = u[3 * x + 0];
            const uint8_t g = u[3 * x + 1];
            const uint8_t b = u[3 * x + 2];
            srow[3 * x + 0] = fl0[b];
            srow[3 * x + 1] = fl1[g];
            srow[3 * x + 2] = fl2[r];
            bf[3 * x + 0] = bl0[b];
            bf[3 * x + 1] = bl1[g];
            bf[3 * x + 2] = bl2[r];
        }
        for (int c = 0; c < 3; ++c) {
            out_row[c] = w0 * (srow[c] + srow[3 + c]) + w2 * srow[6 + c];
        }
        for (int x = 1; x < wo - 1; ++x) {
            const float* p = srow + (2 * x - 1) * 3;
            float* o = out_row + x * 3;
            for (int c = 0; c < 3; ++c) {
                o[c] = 0.125f * (p[c] + p[9 + c]) + 0.375f * (p[3 + c] + p[6 + c]);
            }
        }
        const float* p = srow + (W - 3) * 3;
        float* o = out_row + (wo - 1) * 3;
        for (int c = 0; c < 3; ++c) {
            o[c] = w2 * p[c] + w0 * (p[3 + c] + p[6 + c]);
        }
    };

    horiz(0, rowbuf[0]);
    horiz(1, rowbuf[1]);
    horiz(2, rowbuf[2]);
    {
        uint16_t* d = out_half;
        const float* r0 = rowbuf[0];
        const float* r1 = rowbuf[1];
        const float* r2 = rowbuf[2];
        for (int i = 0; i < n3; ++i) {
            d[i] = f32_to_bf16_rne(w0 * (r0[i] + r1[i]) + w2 * r2[i]);
        }
    }
    for (int y = 1; y < ho - 1; ++y) {
        const int sy = 2 * y - 1;
        horiz(sy + 2, rowbuf[(sy + 2) & 3]);
        horiz(sy + 3, rowbuf[(sy + 3) & 3]);
        const float* r0 = rowbuf[sy & 3];
        const float* r1 = rowbuf[(sy + 1) & 3];
        const float* r2 = rowbuf[(sy + 2) & 3];
        const float* r3 = rowbuf[(sy + 3) & 3];
        uint16_t* d = out_half + static_cast<std::size_t>(y) * n3;
        for (int i = 0; i < n3; ++i) {
            d[i] = f32_to_bf16_rne(0.125f * (r0[i] + r3[i]) + 0.375f * (r1[i] + r2[i]));
        }
    }
    {
        const int sy = H - 3;
        horiz(H - 1, rowbuf[(H - 1) & 3]);
        const float* r0 = rowbuf[sy & 3];
        const float* r1 = rowbuf[(sy + 1) & 3];
        const float* r2 = rowbuf[(sy + 2) & 3];
        uint16_t* d = out_half + static_cast<std::size_t>(ho - 1) * n3;
        for (int i = 0; i < n3; ++i) {
            d[i] = f32_to_bf16_rne(w2 * r0[i] + w0 * (r1[i] + r2[i]));
        }
    }
}

// Separable 2x antialiased bilinear downsample matching PyTorch's
// F.interpolate(..., size=(H/2, W/2), mode="bilinear", align_corners=False, antialias=True)
// on contiguous HWC float32 (C = 3, even H, W >= 4).
void downsample2x_aa_hwc3(const float* __restrict src, float* __restrict dst, int H, int W) {
    const int ho = H / 2;
    const int wo = W / 2;
    const int n3 = wo * 3;
    const float w0 = 3.0f / 7.0f;
    const float w2 = 1.0f / 7.0f;

    alignas(32) float stack_buf[4 * 1024 * 3];
    std::vector<float> heap_buf;
    float* row_base = stack_buf;
    if (wo > 1024) {
        heap_buf.resize(static_cast<std::size_t>(4) * n3);
        row_base = heap_buf.data();
    }
    float* rowbuf[4] = {row_base, row_base + n3, row_base + 2 * n3, row_base + 3 * n3};

    auto horiz = [&](int sy, float* out_row) {
        const float* s = src + static_cast<std::size_t>(sy) * W * 3;
        for (int c = 0; c < 3; ++c) {
            out_row[c] = w0 * (s[c] + s[3 + c]) + w2 * s[6 + c];
        }
        for (int x = 1; x < wo - 1; ++x) {
            const float* p = s + (2 * x - 1) * 3;
            float* o = out_row + x * 3;
            for (int c = 0; c < 3; ++c) {
                o[c] = 0.125f * (p[c] + p[9 + c]) + 0.375f * (p[3 + c] + p[6 + c]);
            }
        }
        const float* p = s + (W - 3) * 3;
        float* o = out_row + (wo - 1) * 3;
        for (int c = 0; c < 3; ++c) {
            o[c] = w2 * p[c] + w0 * (p[3 + c] + p[6 + c]);
        }
    };

    horiz(0, rowbuf[0]);
    horiz(1, rowbuf[1]);
    horiz(2, rowbuf[2]);
    {
        float* d = dst;
        const float* r0 = rowbuf[0];
        const float* r1 = rowbuf[1];
        const float* r2 = rowbuf[2];
        for (int i = 0; i < n3; ++i) {
            d[i] = w0 * (r0[i] + r1[i]) + w2 * r2[i];
        }
    }
    for (int y = 1; y < ho - 1; ++y) {
        const int sy = 2 * y - 1;
        horiz(sy + 2, rowbuf[(sy + 2) & 3]);
        horiz(sy + 3, rowbuf[(sy + 3) & 3]);
        const float* r0 = rowbuf[sy & 3];
        const float* r1 = rowbuf[(sy + 1) & 3];
        const float* r2 = rowbuf[(sy + 2) & 3];
        const float* r3 = rowbuf[(sy + 3) & 3];
        float* d = dst + static_cast<std::size_t>(y) * n3;
        for (int i = 0; i < n3; ++i) {
            d[i] = 0.125f * (r0[i] + r3[i]) + 0.375f * (r1[i] + r2[i]);
        }
    }
    {
        const int sy = H - 3;
        horiz(H - 1, rowbuf[(H - 1) & 3]);
        const float* r0 = rowbuf[sy & 3];
        const float* r1 = rowbuf[(sy + 1) & 3];
        const float* r2 = rowbuf[(sy + 2) & 3];
        float* d = dst + static_cast<std::size_t>(ho - 1) * n3;
        for (int i = 0; i < n3; ++i) {
            d[i] = w2 * r0[i] + w0 * (r1[i] + r2[i]);
        }
    }
}

}  // extern "C"
