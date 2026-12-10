// SPDX-License-Identifier: Apache-2.0
// msda_tsa v3 (tt/msda_tsa.py), compute (TRISC):
//   0. convert_item (1 item ahead): ONE DEST acquire computes exact fp32 (proj + const_oa) into
//      DEST[2] (fp32 -> cb_pos_f) and DEST[0] (typecast fp32->int32 -> cb_off0, cb_off1, cb_pos_i).
//   1. In-SFPU 4-element softmax + bilinear corner weights for both halves h = 0, 1:
//      msda_tsa_sm_w<h> -> cb_w[0..7] (zero full-tile softmax passes / CBs!).
//   2. Tilize pair staging blocks (BW = 2) -> cb_tl0/1.
//   3. Accumulate ALL 32 (point, corner) products directly in fp32 DEST[0] via Blackhole ELWMUL
//      accumulation (1 DEST acquire, 1 bf16 pack directly to cb_out).
#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/tilize.h"
#include "api/compute/cb_api.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_unary/typecast.h"

#if defined(TRISC_MATH)
#include "llk_math_eltwise_unary_sfpu_macros.h"
#include "sfpi.h"
#include "ckernel_sfpu_exp.h"

namespace ckernel::sfpu {
// DEST[0] = int32 Q16.16 positions (cb_pos_i), DEST[1] = exact fp32 proj+const (cb_pos_f).
// Face HALF (0 = Face 0/2 Q0, 1 = Face 1/3 Q1):
//   x_q at even cols 4q (lanes 0,2,4,6 of dst_reg[FX]),
//   y_q at odd  cols 4q+1 (lanes 0,2,4,6 of dst_reg[FX+1]),
//   lg_q at even cols (14,2,6,10) (lanes 7,1,3,5 of dst_reg[FL]) -> shflror1 aligns onto lanes 0,2,4,6!
// Outputs 4 fp32 bilinear corner weights (NW, NE, SW, SE) to DEST[0..3] cols 0, 4, 8, 12.
template <uint32_t HALF, int32_t XLIM, int32_t YLIM>
inline void msda_tsa_sm_w() {
    constexpr int FX = 8 * HALF;
    constexpr int FL = 32 + 8 * HALF;
#pragma GCC unroll 4
    for (int g = 0; g < 4; g++) {
        // ---- 1. In-SFPU 4-element softmax across even lanes 0, 2, 4, 6 (odd lanes never mix!)
        auto ror1 = [](sfpi::vFloat v) -> sfpi::vFloat { return sfpi::vFloat(sfpi::subvec_shflror1(v)); };
        sfpi::vFloat lg_raw = sfpi::dst_reg[FL];
        sfpi::vFloat lg = ror1(lg_raw);
        sfpi::vFloat r2 = ror1(ror1(lg));
        sfpi::vFloat m2 = sfpi::max(lg, r2);
        sfpi::vFloat m4 = sfpi::max(m2, ror1(ror1(ror1(ror1(m2)))));
        sfpi::vFloat d = lg - m4;
        sfpi::vFloat e = 0.0f;
        v_if (d > -80.0f) {
            e = _sfpu_exp_21f_bf16_unsafe_<true>(d);
        }
        v_endif;
        sfpi::vFloat e2 = e + ror1(ror1(e));
        sfpi::vFloat s4 = e2 + ror1(ror1(ror1(ror1(e2))));
        // s4 in [1.0, 4.0]: 2 Newton-Raphson iterations from 7b approx_recip -> 24-bit exact FP32!
        sfpi::vFloat inv = sfpi::approx_recip(s4);
        inv = inv * (2.0f - s4 * inv);
        inv = inv * (2.0f - s4 * inv);
        sfpi::vFloat a = e * (0.5f * inv);

        // ---- 2. Bilinear bounds mask & 4 corner weights
        sfpi::vInt x = sfpi::dst_reg[FX].mode<sfpi::DataLayout::I32>();
        sfpi::vInt y = sfpi::dst_reg[FX + 1].mode<sfpi::DataLayout::I32>();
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
        sfpi::dst_reg[0]  = gx * ay0;
        sfpi::dst_reg[32] = fx * ay0;
        sfpi::dst_reg[64] = gx * ay1;
        sfpi::dst_reg[96] = fx * ay1;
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
    const uint32_t aa  = get_local_cb_interface(ida).fifo_rd_ptr - 1
                       + get_local_cb_interface(ida).fifo_page_size * ta;
    const uint32_t ab  = get_local_cb_interface(idb).fifo_rd_ptr - 1
                       + get_local_cb_interface(idb).fifo_page_size * tb + ofs16;
    llk_unpack_AB_impl<BroadcastType::COL>(aa, ab, 0, unpack_src_format[idb]);
}
#endif

constexpr uint32_t NWORK = get_compile_time_arg_val(0);
constexpr uint32_t NC    = get_compile_time_arg_val(1);
constexpr uint32_t GX    = get_compile_time_arg_val(2);
constexpr int32_t  HV    = get_compile_time_arg_val(3);
constexpr int32_t  WV    = get_compile_time_arg_val(4);

constexpr uint32_t cb_in0   = 0,  cb_in1   = 1;
constexpr uint32_t cb_pos_i = 2,  cb_pos_f = 3;
constexpr uint32_t cb_proj  = 4;
constexpr uint32_t cb_w     = 5;
constexpr uint32_t cb_const = 7;
constexpr uint32_t cb_out   = 16;
constexpr uint32_t cb_off0  = 17, cb_off1  = 18;
constexpr uint32_t cb_tl0   = 19, cb_tl1   = 20;

constexpr uint32_t PH = 4;
constexpr uint32_t NS = PH * 4;  // 16 staging tiles per half
constexpr uint32_t BW = 2;       // pair map: 2 tiles per [32 x 64] staging block

// Convert one item ahead: ONE DEST acquire computes exact fp32 (proj + const_oa) -> cb_pos_f (fp32)
// and int32 typecast -> cb_off0, cb_off1, cb_pos_i.
static inline void convert_item() {
    cb_wait_front(cb_proj, 1);
    cb_wait_front(cb_const, 1);
    cb_reserve_back(cb_off0, 1);
    cb_reserve_back(cb_off1, 1);
    cb_reserve_back(cb_pos_i, 1);
    cb_reserve_back(cb_pos_f, 1);

    tile_regs_acquire();
    reconfig_data_format_srca(cb_proj);
    copy_init(cb_proj);
    copy_tile(cb_proj, 0, 0);
#ifdef MSDA_TSA_PROJ_BF16
    reconfig_data_format_srca(cb_const);
    copy_init(cb_const);
#endif
    copy_tile(cb_const, 0, 1);
    add_binary_tile_init();
    add_binary_tile(0, 1, 2);        // DEST[2] = proj + const (stays exact fp32 for logits)
    add_binary_tile(0, 1, 0);        // DEST[0] = proj + const -> typecast to int32

    typecast_tile_init<static_cast<uint32_t>(DataFormat::Float32), static_cast<uint32_t>(DataFormat::Int32)>();
    typecast_tile<static_cast<uint32_t>(DataFormat::Float32), static_cast<uint32_t>(DataFormat::Int32)>(0);

    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(cb_off0);
    pack_tile(0, cb_off0);
    pack_tile(0, cb_off1);
    pack_tile(0, cb_pos_i);
    pack_reconfig_data_format(cb_pos_f);
    pack_tile(2, cb_pos_f);
    tile_regs_release();

    cb_push_back(cb_off0, 1);
    cb_push_back(cb_off1, 1);
    cb_push_back(cb_pos_i, 1);
    cb_push_back(cb_pos_f, 1);
    cb_pop_front(cb_proj, 1);
    cb_pop_front(cb_const, 1);
}

void kernel_main() {
    const uint32_t ci = get_absolute_logical_y() * GX + get_absolute_logical_x();
    if (ci >= NC || ci >= NWORK) return;

    compute_kernel_hw_startup(cb_proj, cb_const, cb_pos_f);

    convert_item();

    for (uint32_t w = ci; w < NWORK; w += NC) {
        if (w + NC < NWORK) {
            convert_item();
        }

        // ---- 1. In-SFPU 4-element softmax + corner weights for Queue 0 (h=0) and Queue 1 (h=1)
        cb_wait_front(cb_pos_i, 1);
        cb_wait_front(cb_pos_f, 1);
        cb_reserve_back(cb_w, 8);
        for (uint32_t h = 0; h < 2; ++h) {
            tile_regs_acquire();
            reconfig_data_format_srca(cb_pos_i);
            copy_init(cb_pos_i);
            copy_tile(cb_pos_i, 0, 0);
            reconfig_data_format_srca(cb_pos_f);
            copy_init(cb_pos_f);
            copy_tile(cb_pos_f, 0, 1);
            MATH((SFPU_UNARY_INIT(unused)));
            if (h == 0) {
                MATH((SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, msda_tsa_sm_w,
                                      (0, WV * 65536, HV * 65536), 0, VectorMode::C)));
            } else {
                MATH((SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, msda_tsa_sm_w,
                                      (1, WV * 65536, HV * 65536), 0, VectorMode::C)));
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(cb_w);
            for (uint32_t c = 0; c < 4; ++c) {
                pack_tile<true>(c, cb_w, h * 4 + c);
            }
            tile_regs_release();
        }
        cb_push_back(cb_w, 8);
        cb_pop_front(cb_pos_i, 1);
        cb_pop_front(cb_pos_f, 1);
        cb_wait_front(cb_w, 8);

#ifdef MSDA_TSA_CPNONE
        cb_wait_front(cb_in0, NS); cb_pop_front(cb_in0, NS);
        cb_wait_front(cb_in1, NS); cb_pop_front(cb_in1, NS);
        cb_pop_front(cb_w, 8);
        cb_reserve_back(cb_out, 1); cb_push_back(cb_out, 1);
        continue;
#endif
        // ---- 2. Tilize pair staging blocks (BW = 2, 8 blocks/half)
        for (uint32_t h = 0; h < 2; ++h) {
            const uint32_t cin = h ? cb_in1 : cb_in0;
            const uint32_t ct  = h ? cb_tl1 : cb_tl0;
            cb_wait_front(cin, NS);
            cb_reserve_back(ct, NS);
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

        // ---- 3. Accumulate ALL 32 (point, corner) products directly in fp32 DEST[0] -> bf16 cb_out!
        cb_wait_front(cb_tl0, NS);
        cb_wait_front(cb_tl1, NS);
        cb_reserve_back(cb_out, 1);
        tile_regs_acquire();
        reconfig_data_format(cb_tl0, cb_w);
        mul_bcast_cols_init(cb_tl0, cb_w);
        for (uint32_t h = 0; h < 2; ++h) {
            const uint32_t ci_ = h ? cb_tl1 : cb_tl0;
            for (uint32_t k = 0; k < NS; k += 4) {
                for (uint32_t c = 0; c < 4; ++c) {
                    MATH((llk_math_eltwise_binary<EltwiseBinaryType::ELWMUL, BroadcastType::COL,
                                                  DST_ACCUM_MODE, MATH_FIDELITY,
                                                  EltwiseBinaryReuseDestType::NONE>(
                        ci_, cb_w, 0, false)));
                    UNPACK((unpack_ab_col_ofs(ci_, cb_w, k + c, h * 4 + c, k >> 2)));
                }
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_out);
        pack_tile(0, cb_out);
        tile_regs_release();
        cb_push_back(cb_out, 1);
        cb_pop_front(cb_tl0, NS);
        cb_pop_front(cb_tl1, NS);
        cb_pop_front(cb_w, 8);
    }
}
