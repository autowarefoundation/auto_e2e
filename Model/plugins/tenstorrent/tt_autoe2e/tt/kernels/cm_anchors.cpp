// SPDX-License-Identifier: Apache-2.0
// cm_anchors (tt/msda_cm.py): the frame's per-cell terms for msda_cm, once per frame (all heads and layers use them).
// In: the cell table (int32 TILE [1, 1, NQ, 32], host.geometry.cm_table: per slot k the 4 anchors as
// round(uv * 2^(16 + SMAX)) in columns 8 k + 2 a + (x, y), the slot's camera in 16 + k (-1: none), the count in 18).
// Out: int32 TILE [1, 1, NQ, 96], per block b three tiles:
//   3 b + k (k = 0, 1): in column 16 (l >> 1) + 2 ((2 a + 7 (l & 1)) & 7) + (x, y) (the offsets' column layout,
//          tt/encoder.py cm_column_orders) the term (anchor_{k, a} >> l) - 2^15 (level l, Q16.16 pixels with the
//          half-pixel shift) that msda_cm's compute kernel adds to the offsets of both reader RISCs (point 4 h + a uses
//          anchor a); rows without slot k and rows past NQ get -2^30 (every position far outside every map);
//   3 b + 2: the fp32 factor of the cell's softmax weights in every column: 1 / 2 on 2-camera rows (upstream's mean
//          over the cameras that see the cell), else 1.
// Optional (WITH_OBS = 1): bf16 TILE [1, 1, NQ, 1] observed mask (1.0 in col 0 where count > 0, else 0.0), replacing
// ttnn.slice(table, 18:19) + typecast + gtz (27 programs / ~4.9 ms per step).
// Blocks strided over the cores; one data-movement RISC per core.
#include <stdint.h>

#include "api/dataflow/dataflow_api.h"

constexpr uint32_t NB = get_compile_time_arg_val(0);
constexpr uint32_t NC = get_compile_time_arg_val(1);
constexpr uint32_t GX = get_compile_time_arg_val(2);
constexpr uint32_t cb_s = get_compile_time_arg_val(3);
constexpr uint32_t NQ = get_compile_time_arg_val(4);
constexpr uint32_t WITH_OBS = get_compile_time_arg_val(5);
constexpr auto t_args = TensorAccessorArgs<6>();
constexpr auto o_args = TensorAccessorArgs<t_args.next_compile_time_args_offset()>();
constexpr auto obs_args = TensorAccessorArgs<o_args.next_compile_time_args_offset()>();
constexpr uint32_t TB16 = 2048;
constexpr uint32_t TB32 = 4096;
constexpr int32_t SENT = -(1 << 30);
constexpr uint32_t ONE = 0x3F800000u, HALF = 0x3F000000u;
constexpr uint16_t ONE16 = 0x3F80u;

// the element offset of (level l, anchor a) inside a row of a tile (x; y = + 1)
constexpr uint32_t col_of(uint32_t l, uint32_t a) { return (l >> 1) * 256 + 2 * ((2 * a + 7 * (l & 1)) & 7); }

void kernel_main() {
    const uint32_t ci = get_absolute_logical_y() * GX + get_absolute_logical_x();
    if (ci >= NC || ci >= NB) {
        return;
    }
    const auto t_acc = TensorAccessor(t_args, get_common_arg_val<uint32_t>(0), TB32);
    const auto o_acc = TensorAccessor(o_args, get_common_arg_val<uint32_t>(1), TB32);
    const auto obs_acc = TensorAccessor(obs_args, get_common_arg_val<uint32_t>(2), TB16);
    cb_reserve_back(cb_s, WITH_OBS ? 5 : 4);
    const uint32_t tin = get_write_ptr(cb_s);
    const int32_t* T = reinterpret_cast<const int32_t*>(tin);
    int32_t* A0 = reinterpret_cast<int32_t*>(tin + TB32);
    uint32_t* F = reinterpret_cast<uint32_t*>(tin + 3 * TB32);
    uint16_t* OBS = reinterpret_cast<uint16_t*>(tin + 4 * TB32);
    if constexpr (WITH_OBS) {
        const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
        for (uint32_t q = 0; q < TB16; q += 512) {
            noc_async_read(zeros, tin + 4 * TB32 + q, 512);
        }
        noc_async_read_barrier();
    }
    for (uint32_t b = ci; b < NB; b += NC) {
        noc_async_read(t_acc.get_noc_addr(b), tin, TB32);
        noc_async_read_barrier();
        noc_async_write_barrier();      // the previous block's tiles left the scratch pages
        for (uint32_t r = 0; r < 32; ++r) {
            const uint32_t rb = ((r >> 4) << 9) + ((r & 15) << 4);   // element of (r, 0) in a tile
            const bool valid_row = b * 32 + r < NQ;
            for (uint32_t k = 0; k < 2; ++k) {
                int32_t* A = A0 + k * 1024 + rb;
                const bool on = valid_row && T[rb + 256 + k] >= 0;
#pragma GCC unroll 4
                for (uint32_t a = 0; a < 4; ++a) {
                    const int32_t tx = T[rb + 8 * k + 2 * a];
                    const int32_t ty = T[rb + 8 * k + 2 * a + 1];
#pragma GCC unroll 4
                    for (uint32_t l = 0; l < 4; ++l) {
                        A[col_of(l, a)] = on ? (tx >> l) - 32768 : SENT;
                        A[col_of(l, a) + 1] = on ? (ty >> l) - 32768 : SENT;
                    }
                }
            }
            const int32_t cnt = T[rb + 256 + 2];
            const uint32_t f = valid_row && cnt >= 2 ? HALF : ONE;
            uint32_t* fr = F + rb;
#pragma GCC unroll 16
            for (uint32_t c = 0; c < 16; ++c) {
                fr[c] = f;
                fr[256 + c] = f;
            }
            if constexpr (WITH_OBS) {
                OBS[rb] = (valid_row && cnt > 0) ? ONE16 : 0;
            }
        }
        for (uint32_t i = 0; i < 3; ++i) {
            noc_async_write(tin + (1 + i) * TB32, o_acc.get_noc_addr(3 * b + i), TB32);
        }
        if constexpr (WITH_OBS) {
            noc_async_write(tin + 4 * TB32, obs_acc.get_noc_addr(b), TB16);
        }
    }
    noc_async_write_barrier();
}
