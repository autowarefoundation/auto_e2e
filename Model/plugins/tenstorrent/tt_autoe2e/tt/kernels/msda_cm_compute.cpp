// SPDX-License-Identifier: Apache-2.0
// msda_cm (tt/msda_cm.py), compute (Phase AE-4d):
//   0. convert_item (1 item ahead):
//      - Offsets -> int32 + frame anchors -> cb_off0/1 (int32), cb_pos0/1 (raw 32-bit, float32 format when POS_F32).
//      - Single-acquire in-SFPU 32-col row softmax * (1/cam_count) via msda_cm_sm32 -> cb_sm (eliminates 4 passes
//        and 5 softmax CBs; 21-bit exp + 24-bit Newton-Raphson reciprocal).
//   1. Corner weights per chunk -> cb_w (bf16 when MSDA_CM_BF16W; single copy_init per chunk when MSDA_CM_POS_F32).
//   2. Tilize quad staging blocks (BW=4) -> cb_tl0/1.
//   3. 4-way interleaved fp32 DEST[0..3] ELWMUL accumulation (1 acquire, 4 L1-acc packs/chunk; exact HiFi2 on bf16xbf16).
#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/tilize.h"
#include "api/compute/cb_api.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_unary/typecast.h"
#include "api/compute/matmul.h"
#include "api/compute/add_int_sfpu.h"
#include "api/compute/eltwise_binary_sfpu.h"
#ifdef MSDA_K_TIMING
#include "tools/profiler/kernel_profiler.hpp"
#define TNOW() reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L)
#endif

#if defined(TRISC_MATH)
#include "llk_math_eltwise_unary_sfpu_macros.h"
#include "sfpi.h"
#include "ckernel_sfpu_exp.h"

namespace ckernel::sfpu {
// In-SFPU 32-column row softmax * factor (cb_at[2]) in ONE DEST acquire!
// DEST[0] = fp32 logits [32 x 32], DEST[1] = fp32 factor (1 / cam_count, uniform across each row),
// DEST[2] = scratch for row max (keeps live LREGs <= 2 during _sfpu_exp_21f_bf16_unsafe_ -> zero spills!).
template <int DUMMY = 0>
inline void msda_cm_sm32() {
    auto ror1 = [](sfpi::vFloat v) -> sfpi::vFloat { return sfpi::vFloat(sfpi::subvec_shflror1(v)); };
    auto ror2 = [&](sfpi::vFloat v) -> sfpi::vFloat { return ror1(ror1(v)); };
    auto ror4 = [&](sfpi::vFloat v) -> sfpi::vFloat { return ror2(ror2(v)); };
#pragma GCC unroll 4
    for (int g = 0; g < 4; g++) {
        // Pass A: exact 32-column row maximum -> DEST[2]
        sfpi::vFloat m = sfpi::dst_reg[0];
        m = sfpi::max(m, sfpi::vFloat(sfpi::dst_reg[1]));
        m = sfpi::max(m, sfpi::vFloat(sfpi::dst_reg[8]));
        m = sfpi::max(m, sfpi::vFloat(sfpi::dst_reg[9]));
        m = sfpi::max(m, ror1(m));
        m = sfpi::max(m, ror2(m));
        m = sfpi::max(m, ror4(m));
        sfpi::dst_reg[64] = m;

        // Pass B: exp(v - m) in-place across all 4 column groups (1 live input -> zero LREG spills)
        auto do_exp = [](int idx) {
            sfpi::vFloat d = sfpi::vFloat(sfpi::dst_reg[idx]) - sfpi::vFloat(sfpi::dst_reg[64]);
            sfpi::vFloat e = 0.0f;
            v_if (d > -80.0f) {
                e = _sfpu_exp_21f_bf16_unsafe_<true>(d);
            }
            v_endif;
            sfpi::dst_reg[idx] = e;
        };
        do_exp(0);
        do_exp(1);
        do_exp(8);
        do_exp(9);

        // Pass C: exact 32-column sum (s in [1.0, 32.0]) -> 24-bit Newton-Raphson recip * (1 / cam_count)
        sfpi::vFloat s = sfpi::vFloat(sfpi::dst_reg[0]) + sfpi::vFloat(sfpi::dst_reg[1]);
        s = s + sfpi::vFloat(sfpi::dst_reg[8]);
        s = s + sfpi::vFloat(sfpi::dst_reg[9]);
        s = s + ror1(s);
        s = s + ror2(s);
        s = s + ror4(s);
        sfpi::vFloat inv = sfpi::approx_recip(s);
        inv = inv * (2.0f - s * inv);
        inv = inv * (2.0f - s * inv);
        sfpi::vFloat sc = inv * sfpi::vFloat(sfpi::dst_reg[32]);
        sfpi::dst_reg[0] = sfpi::vFloat(sfpi::dst_reg[0]) * sc;
        sfpi::dst_reg[1] = sfpi::vFloat(sfpi::dst_reg[1]) * sc;
        sfpi::dst_reg[8] = sfpi::vFloat(sfpi::dst_reg[8]) * sc;
        sfpi::dst_reg[9] = sfpi::vFloat(sfpi::dst_reg[9]) * sc;
        sfpi::dst_reg++;
        sfpi::dst_reg++;
    }
}

template <uint32_t L, uint32_t H, int32_t XLIM, int32_t YLIM>
inline void msda_cm_w2() {
    constexpr int FX = 8 * (L >> 1);
    constexpr int FA = 32 + 8 * H + (L >> 1);
#pragma GCC unroll 4
    for (int g = 0; g < 4; g++) {
        sfpi::vInt x = sfpi::dst_reg[FX].mode<sfpi::DataLayout::I32>();
        sfpi::vInt y = sfpi::dst_reg[FX + 1].mode<sfpi::DataLayout::I32>();
        sfpi::vFloat a = sfpi::dst_reg[FA];
        sfpi::vFloat am = 0.0f;
        v_if (x >= -65536) {
            v_and(x < XLIM);
            v_and(y >= -65536);
            v_and(y < YLIM);
            am = a;
        }
        v_endif;
        sfpi::vInt qx = (x & 0xFFFF) | 0x4B000000;
        sfpi::vInt qy = (y & 0xFFFF) | 0x4B000000;
        sfpi::vFloat fx = (sfpi::as<sfpi::vFloat>(qx) - 8388608.0f) * 0.0000152587890625f;
        sfpi::vFloat fy = (sfpi::as<sfpi::vFloat>(qy) - 8388608.0f) * 0.0000152587890625f;
        sfpi::vFloat gx = 1.0f - fx;
        sfpi::vFloat ay0 = am * (1.0f - fy);
        sfpi::vFloat ay1 = am * fy;
        sfpi::vFloat w0 = gx * ay0;
        sfpi::vFloat w1 = fx * ay0;
        sfpi::vFloat w2 = gx * ay1;
        sfpi::vFloat w3 = fx * ay1;
        if constexpr (L & 1) {
            w0 = sfpi::subvec_shflror1(w0);
            w1 = sfpi::subvec_shflror1(w1);
            w2 = sfpi::subvec_shflror1(w2);
            w3 = sfpi::subvec_shflror1(w3);
        }
#ifdef MSDA_CM_BF16W
        auto ror2 = [](sfpi::vFloat v) -> sfpi::vFloat {
            return sfpi::vFloat(sfpi::subvec_shflror1(sfpi::vFloat(sfpi::subvec_shflror1(v))));
        };
        sfpi::dst_reg[0]   = w0;  sfpi::dst_reg[8]   = ror2(w0);
        sfpi::dst_reg[32]  = w1;  sfpi::dst_reg[40]  = ror2(w1);
        sfpi::dst_reg[64]  = w2;  sfpi::dst_reg[72]  = ror2(w2);
        sfpi::dst_reg[96]  = w3;  sfpi::dst_reg[104] = ror2(w3);
#else
        sfpi::dst_reg[0] = w0;
        sfpi::dst_reg[32] = w1;
        sfpi::dst_reg[64] = w2;
        sfpi::dst_reg[96] = w3;
#endif
        sfpi::dst_reg++;
        sfpi::dst_reg++;
    }
}
}  // namespace ckernel::sfpu
#endif

#if defined(TRISC_UNPACK)
inline void unpack_ab_col_ofs(uint32_t cba, uint32_t cbb, uint32_t ta, uint32_t tb, uint32_t ofs16) {
    const uint32_t ida = get_operand_id(cba);
    const uint32_t idb = get_operand_id(cbb);
    const uint32_t aa = get_local_cb_interface(ida).fifo_rd_ptr - 1 + get_local_cb_interface(ida).fifo_page_size * ta;
    const uint32_t ab =
        get_local_cb_interface(idb).fifo_rd_ptr - 1 + get_local_cb_interface(idb).fifo_page_size * tb + ofs16;
    llk_unpack_AB_impl<BroadcastType::COL>(aa, ab, 0, unpack_src_format[idb]);
}
#endif

constexpr uint32_t NWORK = get_compile_time_arg_val(0);
constexpr uint32_t NC = get_compile_time_arg_val(1);
constexpr uint32_t GX = get_compile_time_arg_val(2);
constexpr int32_t HV[4] = {get_compile_time_arg_val(3), get_compile_time_arg_val(4), get_compile_time_arg_val(5),
                           get_compile_time_arg_val(6)};
constexpr int32_t WV[4] = {get_compile_time_arg_val(7), get_compile_time_arg_val(8), get_compile_time_arg_val(9),
                           get_compile_time_arg_val(10)};
constexpr uint32_t P = 8;
constexpr uint32_t PH = P / 2;
constexpr uint32_t NS = PH * 4;
constexpr uint32_t BW = 4;
#ifdef MSDA_CM_BF16W
constexpr uint32_t NW = 9;
#else
constexpr uint32_t NW = 8;
#endif
constexpr uint32_t cb_in0 = 0, cb_in1 = 1, cb_pos0 = 2, cb_pos1 = 3, cb_w = 5, cb_acc = 6, cb_ctl = 9,
                   cb_out = 16, cb_tl0 = 19, cb_tl1 = 20;
constexpr uint32_t cb_lg = 12, cb_raw0 = 17, cb_raw1 = 18, cb_off0 = 21, cb_off1 = 22, cb_sm = 23, cb_at = 27;

static inline void add_anchors_and_pack(uint32_t co, uint32_t cp) {
    reconfig_data_format_srca(cb_at);
    copy_init(cb_at);
    copy_tile(cb_at, 0, 1);
    copy_tile(cb_at, 1, 2);
    add_int_tile_init();
    add_int_tile<DataFormat::Int32>(0, 1, 1);
    add_int_tile<DataFormat::Int32>(0, 2, 2);
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(co);
    pack_tile(1, co);
    pack_tile(2, co);
#ifdef MSDA_CM_POS_F32
    pack_reconfig_data_format(cp);
#endif
    pack_tile(1, cp);
    pack_tile(2, cp);
    tile_regs_release();
}

#ifdef MSDA_CM_FUSED
constexpr uint32_t cb_q = 4, cb_wt = 25, cb_bias = 26;
static inline void project_item() {
    cb_wait_front(cb_q, 8);
    for (uint32_t n = 0; n < 3; ++n) {
        const uint32_t co = n == 0 ? cb_off0 : (n == 1 ? cb_off1 : cb_lg);
        const uint32_t cp = n == 0 ? cb_pos0 : cb_pos1;
        cb_reserve_back(co, n < 2 ? 2 : 1);
        if (n < 2) {
            cb_reserve_back(cp, 2);
        }
        tile_regs_acquire();
        reconfig_data_format_srca(cb_bias);
        copy_init(cb_bias);
        copy_tile(cb_bias, n, 0);
        reconfig_data_format(cb_wt, cb_q);
        matmul_init(cb_q, cb_wt);
        for (uint32_t kt = 0; kt < 8; ++kt) {
            matmul_tiles(cb_q, cb_wt, kt, 3 * kt + n, 0);
        }
        if (n < 2) {
            typecast_tile_init<static_cast<uint32_t>(DataFormat::Float32), static_cast<uint32_t>(DataFormat::Int32)>();
            typecast_tile<static_cast<uint32_t>(DataFormat::Float32), static_cast<uint32_t>(DataFormat::Int32)>(0);
            add_anchors_and_pack(co, cp);
            cb_push_back(co, 2);
            cb_push_back(cp, 2);
            continue;
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(co);
        pack_tile(0, co);
        tile_regs_release();
        cb_push_back(co, 1);
    }
    cb_pop_front(cb_q, 8);
}
#endif

#if defined(MSDA_CM_FUSED) && defined(MSDA_CM_PRECONV)
#error "msda_cm: MSDA_CM_FUSED and MSDA_CM_PRECONV are mutually exclusive"
#endif

static inline void convert_item() {
    cb_wait_front(cb_at, 3);
#ifdef MSDA_CM_FUSED
    project_item();
#else
    for (uint32_t h = 0; h < 2; ++h) {
        const uint32_t cr = h ? cb_raw1 : cb_raw0;
        const uint32_t co = h ? cb_off1 : cb_off0;
        const uint32_t cp = h ? cb_pos1 : cb_pos0;
        cb_wait_front(cr, 1);
        cb_reserve_back(co, 2);
        cb_reserve_back(cp, 2);
        tile_regs_acquire();
        reconfig_data_format_srca(cr);
        copy_init(cr);
        copy_tile(cr, 0, 0);
#ifndef MSDA_CM_PRECONV
        typecast_tile_init<static_cast<uint32_t>(DataFormat::Float32), static_cast<uint32_t>(DataFormat::Int32)>();
        typecast_tile<static_cast<uint32_t>(DataFormat::Float32), static_cast<uint32_t>(DataFormat::Int32)>(0);
#endif
        add_anchors_and_pack(co, cp);
        cb_push_back(co, 2);
        cb_push_back(cp, 2);
        cb_pop_front(cr, 1);
    }
#endif
    cb_wait_front(cb_lg, 1);
    cb_reserve_back(cb_sm, 1);
    tile_regs_acquire();
    reconfig_data_format_srca(cb_lg);
    copy_init(cb_lg);
    copy_tile(cb_lg, 0, 0);
    reconfig_data_format_srca(cb_at);
    copy_init(cb_at);
    copy_tile(cb_at, 2, 1);
#ifdef MSDA_CM_PRECONV
    mul_binary_tile_init();
    mul_binary_tile(0, 1, 0);
#else
    MATH((SFPU_UNARY_INIT(unused)));
    MATH((SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, msda_cm_sm32, (0), 0, VectorMode::C)));
#endif
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(cb_sm);
    pack_tile(0, cb_sm);
    tile_regs_release();
    cb_push_back(cb_sm, 1);
    cb_pop_front(cb_lg, 1);
    cb_pop_front(cb_at, 3);
}

template <uint32_t L, uint32_t H>
static inline void weights_lh() {
    MATH((SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, msda_cm_w2, (L, H, WV[L] * 65536, HV[L] * 65536), 0,
                          VectorMode::C)));
}

template <uint32_t H>
static inline void weights_h(uint32_t l) {
    if (l == 0) {
        weights_lh<0, H>();
    } else if (l == 1) {
        weights_lh<1, H>();
    } else if (l == 2) {
        weights_lh<2, H>();
    } else {
        weights_lh<3, H>();
    }
}

void kernel_main() {
    const uint32_t ci = get_absolute_logical_y() * GX + get_absolute_logical_x();
    if (ci >= NC || ci >= NWORK) {
        return;
    }
    compute_kernel_hw_startup(cb_lg, cb_lg, cb_sm);
#ifdef MSDA_CM_FUSED
    cb_wait_front(cb_wt, 24);
    cb_wait_front(cb_bias, 3);
#endif
#ifdef MSDA_K_TIMING
    uint32_t t_w = 0, t_tl = 0, t_st = 0, t_acq = 0, t_pw = 0, t0, t1;
#endif
    auto run_item = [&](uint32_t nch) {
        cb_wait_front(cb_pos0, 2);
        cb_wait_front(cb_pos1, 2);
        cb_wait_front(cb_sm, 1);
        cb_reserve_back(cb_acc, 1);
        for (uint32_t ch = 0; ch < nch; ++ch) {
            const uint32_t k = ch >> 2;
            const uint32_t l = ch & 3;
#ifdef MSDA_K_TIMING
            t1 = TNOW();
#endif
#ifdef MSDA_K_CPNONE
            for (uint32_t h = 0; h < 2; ++h) {
                cb_wait_front(h ? cb_in1 : cb_in0, NS);
                cb_pop_front(h ? cb_in1 : cb_in0, NS);
            }
            continue;
#endif
            // ---- 1. Corner weights for h=0 and h=1
            cb_reserve_back(cb_w, NW);
            pack_reconfig_data_format(cb_w);
#ifdef MSDA_CM_POS_F32
            // cb_pos0, cb_pos1, cb_sm all share Float32 raw 32-bit format -> ONE copy_init per chunk!
            reconfig_data_format_srca(cb_sm);
            copy_init(cb_sm);
            for (uint32_t h = 0; h < 2; ++h) {
                const uint32_t cp = h ? cb_pos1 : cb_pos0;
                tile_regs_acquire();
                copy_tile(cp, k, 0);
                copy_tile(cb_sm, 0, 1);
                MATH((SFPU_UNARY_INIT(unused)));
                if (h == 0) {
                    weights_h<0>(l);
                } else {
                    weights_h<1>(l);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t c = 0; c < 4; ++c) {
                    pack_tile<true>(c, cb_w, h * 4 + c);
                }
                tile_regs_release();
            }
#else
            {
                tile_regs_acquire();
                reconfig_data_format_srca(cb_pos0);
                copy_init(cb_pos0);
                copy_tile(cb_pos0, k, 0);
                reconfig_data_format_srca(cb_sm);
                copy_init(cb_sm);
                copy_tile(cb_sm, 0, 1);
                MATH((SFPU_UNARY_INIT(unused)));
                weights_h<0>(l);
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t c = 0; c < 4; ++c) {
                    pack_tile<true>(c, cb_w, c);
                }
                tile_regs_release();
            }
            {
                tile_regs_acquire();
                copy_tile(cb_sm, 0, 1);
                reconfig_data_format_srca(cb_pos1);
                copy_init(cb_pos1);
                copy_tile(cb_pos1, k, 0);
                MATH((SFPU_UNARY_INIT(unused)));
                weights_h<1>(l);
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t c = 0; c < 4; ++c) {
                    pack_tile<true>(c, cb_w, 4 + c);
                }
                tile_regs_release();
            }
#endif
            cb_push_back(cb_w, NW);
            cb_wait_front(cb_w, NW);
#ifdef MSDA_K_TIMING
            t0 = TNOW();
            t_w += t0 - t1;
#endif
            // ---- 2. Quad staging blocks -> corner tiles
            for (uint32_t h = 0; h < 2; ++h) {
                const uint32_t cin = h ? cb_in1 : cb_in0;
                const uint32_t ct = h ? cb_tl1 : cb_tl0;
                cb_wait_front(cin, NS);
                cb_reserve_back(ct, NS);
#ifdef MSDA_K_NOTL
                cb_push_back(ct, NS);
                cb_pop_front(cin, NS);
                continue;
#endif
                reconfig_data_format_srca(cin);
                pack_reconfig_data_format(ct);
                fast_tilize_init(cin, BW, ct);
                for (uint32_t bk = 0; bk < NS / BW; ++bk) {
                    fast_tilize_block(cin, BW, ct, BW * bk, BW * bk);
                }
                fast_tilize_uninit(cin, ct, BW);
                cb_push_back(ct, NS);
                cb_pop_front(cin, NS);
            }
#ifdef MSDA_K_TIMING
            t1 = TNOW();
            t_tl += t1 - t0;
#endif
            // ---- 3. Accumulate ALL 32 (point, corner) products in 4-way interleaved fp32 DEST[0..3]
            cb_wait_front(cb_tl0, NS);
            cb_wait_front(cb_tl1, NS);
#ifdef MSDA_K_TIMING
            uint32_t ta = TNOW();
#endif
            tile_regs_acquire();
#ifdef MSDA_K_TIMING
            t_acq += TNOW() - ta;
#endif
#ifndef MSDA_K_NOMUL
#ifndef MSDA_CM_MUL_FID
#define MSDA_CM_MUL_FID MATH_FIDELITY
#endif
            reconfig_data_format(cb_tl0, cb_w);
            UNPACK((llk_unpack_AB_init<BroadcastType::COL>(cb_tl0, cb_w)));
            MATH((llk_math_eltwise_binary_init<EltwiseBinaryType::ELWMUL, BroadcastType::COL, MSDA_CM_MUL_FID>(
                cb_tl0, cb_w)));
            for (uint32_t h = 0; h < 2; ++h) {
                const uint32_t ci_ = h ? cb_tl1 : cb_tl0;
#ifdef MSDA_K_NOSTEPS
                for (uint32_t kk = 0; kk < 4; kk += 4) {
#else
                for (uint32_t kk = 0; kk < NS; kk += 4) {
#endif
#ifdef MSDA_CM_BF16W
                    constexpr uint32_t W_OFS16[4] = {0u, 33u, 1u, 32u};
                    const uint32_t wofs = W_OFS16[kk >> 2];
#else
                    const uint32_t wofs = kk >> 2;
#endif
                    for (uint32_t c = 0; c < 4; ++c) {
                        MATH((llk_math_eltwise_binary<EltwiseBinaryType::ELWMUL, BroadcastType::COL,
                                                      DST_ACCUM_MODE, MSDA_CM_MUL_FID,
                                                      EltwiseBinaryReuseDestType::NONE>(ci_, cb_w, c, false)));
                        UNPACK((unpack_ab_col_ofs(ci_, cb_w, kk + c, h * 4 + c, wofs)));
                    }
                }
            }
#endif
            tile_regs_commit();
#ifdef MSDA_K_TIMING
            ta = TNOW();
#endif
            tile_regs_wait();
#ifdef MSDA_K_TIMING
            t_pw += TNOW() - ta;
#endif
            pack_reconfig_data_format(cb_acc);
            uint32_t c0 = 0;
            if (ch == 0) {
                pack_tile<true>(0, cb_acc, 0);
                c0 = 1;
            }
            pack_reconfig_l1_acc(1);
            for (uint32_t c = c0; c < 4; ++c) {
                pack_tile<true>(c, cb_acc, 0);
            }
            pack_reconfig_l1_acc(0);
            tile_regs_release();

            cb_pop_front(cb_tl0, NS);
            cb_pop_front(cb_tl1, NS);
            cb_pop_front(cb_w, NW);
#ifdef MSDA_K_TIMING
            t0 = TNOW();
            t_st += t0 - t1;
#endif
        }
        cb_pop_front(cb_pos0, 2);
        cb_pop_front(cb_pos1, 2);
        cb_pop_front(cb_sm, 1);
#ifdef MSDA_K_CPNONE
        cb_reserve_back(cb_out, 1);
        cb_push_back(cb_out, 1);
        return;
#endif
        cb_push_back(cb_acc, 1);
        // ---- fp32 sum -> bf16 output tile
        cb_wait_front(cb_acc, 1);
        cb_reserve_back(cb_out, 1);
        tile_regs_acquire();
        reconfig_data_format_srca(cb_acc);
        copy_init(cb_acc);
        copy_tile(cb_acc, 0, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_out);
        pack_tile(0, cb_out);
        tile_regs_release();
        cb_push_back(cb_out, 1);
        cb_pop_front(cb_acc, 1);
    };

#ifdef MSDA_CM_SKIP0
    cb_wait_front(cb_ctl, 1);
    uint32_t nch = read_tile_value(cb_ctl, 0, 0);
    cb_pop_front(cb_ctl, 1);
    if (nch != 0) {
        convert_item();
    }
    while (nch != 0) {
        cb_wait_front(cb_ctl, 1);
        const uint32_t next_nch = read_tile_value(cb_ctl, 0, 0);
        cb_pop_front(cb_ctl, 1);
        if (next_nch != 0) {
            convert_item();
        }
        run_item(nch);
        nch = next_nch;
    }
#else
    convert_item();
    for (uint32_t w = ci; w < NWORK; w += NC) {
        if (w + NC < NWORK) {
            convert_item();
        }
        cb_wait_front(cb_ctl, 1);
        const uint32_t nch = read_tile_value(cb_ctl, 0, 0);
        cb_pop_front(cb_ctl, 1);
        run_item(nch);
    }
#endif
#ifdef MSDA_K_TIMING
    DeviceTimestampedData("w", t_w);
    DeviceTimestampedData("tl", t_tl);
    DeviceTimestampedData("st", t_st);
    DeviceTimestampedData("acq", t_acq);
    DeviceTimestampedData("pw", t_pw);
#endif
}
