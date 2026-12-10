// SPDX-License-Identifier: Apache-2.0
// img_s2d_tile (tt/image.py): fused 2x2 space-to-depth + 32-channel zero-pad + tilize for ResNet stem conv1.
// Reads ROW_MAJOR DRAM-interleaved [1, 1, N * H, W * 3] bf16 (64 B aligned 384 B slices from pairs of image rows:
// H even, W multiple of 64) and writes TILE_LAYOUT DRAM-interleaved [1, 1, N * (H / 2) * (W / 2), 32] bf16 directly
// (2048 B aligned TILE pages). Eliminates the slow 6-byte RM reshape (Blackhole SYS-1419 single-kernel fallback) and
// feeds conv1 (rewritten as 4x4 stride 1 pad (2, 1, 2, 1) Cin=32) its native TILE layout.
//
// Per output tile t (32 consecutive 2x2 superpixels in superpixel row sy = t / TILES_PER_ROW, column tile tc):
//   even row 2 * sy, byte offset tc * 384 -> 384 B (64 pixels x 3 ch = 32 superpixels x 6 bf16 = cols 0..5)
//   odd  row 2 * sy + 1, byte offset tc * 384 -> 384 B (cols 6..11); cols 12..31 stay zero (Faces 1 & 3 all zero).
// One RISC / NOC per core (no two-NOC DRAM writes), double-buffered in L1, common RT args only.
#include <cstdint>

#include "api/dataflow/dataflow_api.h"

constexpr uint32_t NTILES = get_compile_time_arg_val(0);
constexpr uint32_t NC = get_compile_time_arg_val(1);
constexpr uint32_t GX = get_compile_time_arg_val(2);
constexpr uint32_t TILES_PER_ROW = get_compile_time_arg_val(3);
constexpr uint32_t IN_PAGE = get_compile_time_arg_val(4);
constexpr auto in_args = TensorAccessorArgs<5>();
constexpr auto out_args = TensorAccessorArgs<in_args.next_compile_time_args_offset()>();

constexpr uint32_t cb_in = 0, cb_out = 1;
constexpr uint32_t CHUNK_BYTES = 384;      // 32 superpixels x 2 pixels x 3 bf16 = 192 bf16 = 384 B (6 x 64 B)
constexpr uint32_t IN_SLOT = 2 * CHUNK_BYTES;
constexpr uint32_t TB16 = 2048;

void kernel_main() {
    const uint32_t core = get_absolute_logical_y() * GX + get_absolute_logical_x();
    if (core >= NC) {
        return;
    }
    constexpr uint32_t B = NTILES / NC, E = NTILES % NC;
    const uint32_t t0 = core * B + (core < E ? core : E);
    const uint32_t nt = B + (core < E ? 1 : 0);
    if (nt == 0) {
        return;
    }
    const auto in_acc = TensorAccessor(in_args, get_common_arg_val<uint32_t>(0), IN_PAGE);
    const auto out_acc = TensorAccessor(out_args, get_common_arg_val<uint32_t>(1), TB16);

    cb_reserve_back(cb_in, 2);
    cb_reserve_back(cb_out, 2);
    const uint32_t in0 = get_write_ptr(cb_in);
    const uint32_t out0 = get_write_ptr(cb_out);

    // Zero both output TILE slots once (cols 12..15 of Faces 0/2 and all of Faces 1/3 remain zero forever).
    const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
    for (uint32_t o = 0; o < 2 * TB16; o += MEM_ZEROS_SIZE) {
        noc_async_read(zeros, out0 + o, MEM_ZEROS_SIZE);
    }
    noc_async_read_barrier();

    auto issue_read = [&](uint32_t t, uint32_t dst_addr) {
        const uint32_t sy = t / TILES_PER_ROW;
        const uint32_t tc = t - sy * TILES_PER_ROW;
        const uint32_t col_off = tc * CHUNK_BYTES;
        noc_async_read(in_acc.get_noc_addr(2 * sy, col_off), dst_addr, CHUNK_BYTES);
        noc_async_read(in_acc.get_noc_addr(2 * sy + 1, col_off), dst_addr + CHUNK_BYTES, CHUNK_BYTES);
    };

    issue_read(t0, in0);
    for (uint32_t i = 0; i < nt; ++i) {
        const uint32_t slot = i & 1;
        const uint32_t in_buf = in0 + slot * IN_SLOT;
        const uint32_t out_buf = out0 + slot * TB16;
        noc_async_read_barrier();
        asm volatile("" ::: "memory");
        if (i + 1 < nt) {
            issue_read(t0 + i + 1, in0 + (slot ^ 1) * IN_SLOT);
        }
        if (i >= 2) {
            noc_async_writes_flushed();
        }
        const uint32_t* se = reinterpret_cast<const uint32_t*>(in_buf);
        const uint32_t* so = reinterpret_cast<const uint32_t*>(in_buf + CHUNK_BYTES);
        uint32_t* d = reinterpret_cast<uint32_t*>(out_buf);
        // Face 0: rows 0..15, cols 0..11 (6 uint32 words per 32-byte face row)
        for (uint32_t r = 0; r < 16; ++r) {
            const uint32_t s = 3 * r;
            uint32_t* dr = d + r * 8;
            dr[0] = se[s];
            dr[1] = se[s + 1];
            dr[2] = se[s + 2];
            dr[3] = so[s];
            dr[4] = so[s + 1];
            dr[5] = so[s + 2];
        }
        // Face 2: rows 16..31, cols 0..11 (starts at byte 1024 = uint32 offset 256)
        for (uint32_t r = 0; r < 16; ++r) {
            const uint32_t s = 3 * (r + 16);
            uint32_t* dr = d + 256 + r * 8;
            dr[0] = se[s];
            dr[1] = se[s + 1];
            dr[2] = se[s + 2];
            dr[3] = so[s];
            dr[4] = so[s + 1];
            dr[5] = so[s + 2];
        }
        asm volatile("" ::: "memory");
        noc_async_write(out_buf, out_acc.get_noc_addr(t0 + i), TB16);
    }
    noc_async_write_barrier();
}
