// SPDX-License-Identifier: Apache-2.0
// msda_tsa v3 (tt/msda_tsa.py), reader/writer:
//   PART 0 (NCRISC): Queue 0 pair gathers + feeds cb_proj[w]  (1 x 4KB fp32 tile from proj)
//   PART 1 (BRISC):  Queue 1 pair gathers + feeds cb_const[w] (1 x 4KB fp32 tile from const_oa) + writes out[prev]
// Zero CPU scatter! Both DRAM reads are 50/50 balanced across NOC0/NOC1 and overlapped with L1 pair gathers.
#include <stdint.h>

#include "api/dataflow/dataflow_api.h"

constexpr uint32_t PART       = get_compile_time_arg_val(0);
constexpr uint32_t NB         = get_compile_time_arg_val(1);
constexpr uint32_t H          = get_compile_time_arg_val(2);
constexpr uint32_t NC         = get_compile_time_arg_val(3);
constexpr uint32_t GX         = get_compile_time_arg_val(4);
constexpr int32_t  HV         = get_compile_time_arg_val(5);
constexpr int32_t  WV         = get_compile_time_arg_val(6);
constexpr uint32_t NQ         = get_compile_time_arg_val(7);
constexpr uint32_t WRITES_OUT = get_compile_time_arg_val(8);   // 1 for PART 1
constexpr auto proj_args  = TensorAccessorArgs<9>();
constexpr auto const_args = TensorAccessorArgs<proj_args.next_compile_time_args_offset()>();
constexpr auto out_args   = TensorAccessorArgs<const_args.next_compile_time_args_offset()>();

constexpr uint32_t cb_in   = PART ? 1 : 0;
constexpr uint32_t cb_raw  = PART ? 7 : 4;   // PART 0 -> cb_proj (4), PART 1 -> cb_const (7)
constexpr uint32_t cb_out  = 16;
constexpr uint32_t cb_off  = PART ? 18 : 17;
constexpr uint32_t cb_ylut = 21;

constexpr uint32_t PH      = 4;
constexpr uint32_t NS      = PH * 4;
constexpr uint32_t TB16    = 2048;
constexpr uint32_t TB32    = 4096;
#ifdef MSDA_TSA_PROJ_BF16
constexpr uint32_t PROJ_TB = TB16;
#else
constexpr uint32_t PROJ_TB = TB32;
#endif
constexpr uint32_t RAW_TB  = (PART == 0) ? PROJ_TB : TB32;
constexpr uint32_t VPAGE   = 128;
constexpr uint32_t NWORK   = NB * H;
constexpr uint32_t YLUT_PG = (static_cast<uint32_t>(HV) * 4u + TB16 - 1u) / TB16;

static inline void zero_l1(uint32_t addr, uint32_t bytes) {
    const uint64_t z = get_noc_addr(MEM_ZEROS_BASE);
    for (uint32_t o = 0; o < bytes; o += MEM_ZEROS_SIZE) {
        const uint32_t n = (bytes - o < MEM_ZEROS_SIZE) ? (bytes - o) : MEM_ZEROS_SIZE;
        noc_async_read(z, addr + o, n);
    }
}

static inline void pair_read_state() {
    noc_async_read_one_packet_set_state(get_noc_addr(MEM_ZEROS_BASE), VPAGE);
}

static inline void pair_read(uint32_t xy, uint32_t src, uint32_t dst) {
    while (!noc_cmd_buf_ready(noc_index, read_cmd_buf));
    NOC_CMD_BUF_WRITE_REG(noc_index, read_cmd_buf, NOC_RET_ADDR_LO, dst);
    NOC_CMD_BUF_WRITE_REG(noc_index, read_cmd_buf, NOC_TARG_ADDR_LO, src);
    NOC_CMD_BUF_WRITE_REG(noc_index, read_cmd_buf, NOC_TARG_ADDR_COORDINATE, xy);
    NOC_CMD_BUF_WRITE_REG(noc_index, read_cmd_buf, NOC_CMD_CTRL, NOC_CTRL_SEND_REQ);
}

void kernel_main() {
    const uint32_t ci = get_absolute_logical_y() * GX + get_absolute_logical_x();
    if (ci >= NC || ci >= NWORK) return;

    const uint32_t j0    = ci % H;
    const uint32_t vaddr = get_common_arg_val<uint32_t>(0);
    const auto proj_acc  = TensorAccessor(proj_args,  get_common_arg_val<uint32_t>(1), PROJ_TB);
    const auto const_acc = TensorAccessor(const_args, get_common_arg_val<uint32_t>(2), TB32);
    const auto out_acc   = TensorAccessor(out_args,   get_common_arg_val<uint32_t>(3), TB16);

    auto raw_noc_addr = [&](uint32_t w) -> uint64_t {
        if constexpr (PART == 0) {
            return proj_acc.get_noc_addr(w);
        } else {
            return const_acc.get_noc_addr(w);
        }
    };

    cb_reserve_back(cb_in, 2 * NS);
    zero_l1(get_write_ptr(cb_in), 2 * NS * TB16);
    noc_async_read_barrier();

    // Prime pipeline 1 item ahead: push item ci and item ci + NC
    auto feed_raw_sync = [&](uint32_t w) {
        cb_reserve_back(cb_raw, 1);
        noc_async_read(raw_noc_addr(w), get_write_ptr(cb_raw), RAW_TB);
        noc_async_read_barrier();
        cb_push_back(cb_raw, 1);
    };
    feed_raw_sync(ci);
    if (ci + NC < NWORK) {
        feed_raw_sync(ci + NC);
    }

    const uint32_t my_xy = NOC_XY_ENCODING(my_x[noc_index], my_y[noc_index]);
    const uint32_t wv1   = static_cast<uint32_t>(WV + 1);
    const uint32_t vbase = j0 * static_cast<uint32_t>(HV) * wv1;

    // Precompute DMEM bank_xy + L1 y_lut[(row << 8) | bank] once per core: eliminates all udivsi3_const_divisor in loop.
    uint32_t bank_xy[NUM_L1_BANKS];
    bool has_bank_off = false;
    for (uint32_t b = 0; b < NUM_L1_BANKS; ++b) {
        bank_xy[b] = l1_bank_to_noc_xy[noc_index][b];
        if (bank_to_l1_offset[b] != 0) {
            has_bank_off = true;
        }
    }
    uint32_t* ylut = reinterpret_cast<uint32_t*>(get_write_ptr(cb_ylut) + PART * YLUT_PG * TB16);
    {
        uint32_t row = udivsi3_const_divisor<NUM_L1_BANKS>(vbase);
        uint32_t b   = vbase - row * NUM_L1_BANKS;
        const uint32_t wq = udivsi3_const_divisor<NUM_L1_BANKS>(wv1);
        const uint32_t wr = wv1 - wq * NUM_L1_BANKS;
        for (uint32_t y = 0; y < static_cast<uint32_t>(HV); ++y) {
            ylut[y] = (row << 8) | b;
            row += wq;
            b += wr;
            if (b >= NUM_L1_BANKS) {
                b -= NUM_L1_BANKS;
                row += 1;
            }
        }
    }

    uint32_t prev = 0xFFFFFFFFu;

    for (uint32_t w = ci; w < NWORK; w += NC) {
        const uint32_t b    = w / H;
        const uint32_t rows = (NQ - b * 32 < 32) ? (NQ - b * 32) : 32;

        cb_wait_front(cb_off, 1);

        // Overlap 1-tile read for w + 2*NC with item w's L1 pair gathers (single barrier!)
        const bool has_feed = (w + 2 * NC < NWORK);
        if (has_feed) {
            cb_reserve_back(cb_raw, 1);
            noc_async_read(raw_noc_addr(w + 2 * NC), get_write_ptr(cb_raw), RAW_TB);
        }

        cb_reserve_back(cb_in, NS);
        const int32_t* POS     = reinterpret_cast<const int32_t*>(get_read_ptr(cb_off));
        const uint32_t in_base = get_write_ptr(cb_in);

#ifndef MSDA_TSA_NOREAD
        pair_read_state();
        uint32_t nrd = 0;

        for (uint32_t r = 0; r < rows; ++r) {
            const uint32_t rb   = ((r >> 4) << 9) + ((r & 15) << 4);
            const int32_t* prow = POS + rb + PART * 256;
            const uint32_t sb   = in_base + r * VPAGE;
#pragma GCC unroll 4
            for (uint32_t q = 0; q < PH; ++q) {
                const int32_t vx = prow[4 * q];
                const int32_t vy = prow[4 * q + 1];
                const int32_t x0 = vx >> 16;
                const int32_t y0 = vy >> 16;
                const bool xp  = static_cast<uint32_t>(x0 + 1) <= static_cast<uint32_t>(WV);
                const bool yv0 = static_cast<uint32_t>(y0)     <  static_cast<uint32_t>(HV);
                const bool yv1 = static_cast<uint32_t>(y0 + 1) <  static_cast<uint32_t>(HV);
                if (!(xp && (yv0 || yv1))) {
                    continue;
                }
                const uint32_t blk = sb + q * 4 * TB16;
                uint32_t xq = 0;
                uint32_t xr = static_cast<uint32_t>(x0 + 1);
                while (xr >= NUM_L1_BANKS) {
                    xr -= NUM_L1_BANKS;
                    xq += VPAGE;
                }
                if (yv0) {
                    const uint32_t e = ylut[static_cast<uint32_t>(y0)];
                    uint32_t bk = (e & 0xFFu) + xr;
                    uint32_t roff = ((e & ~0xFFu) >> 1) + xq;
                    if (bk >= NUM_L1_BANKS) {
                        bk -= NUM_L1_BANKS;
                        roff += VPAGE;
                    }
                    uint32_t src = vaddr + roff;
                    if (__builtin_expect(has_bank_off, 0)) {
                        src += bank_to_l1_offset[bk];
                    }
                    pair_read(bank_xy[bk], src, blk);
                } else {
                    pair_read(my_xy, MEM_ZEROS_BASE, blk);
                }
                if (yv1) {
                    const uint32_t e = ylut[static_cast<uint32_t>(y0 + 1)];
                    uint32_t bk = (e & 0xFFu) + xr;
                    uint32_t roff = ((e & ~0xFFu) >> 1) + xq;
                    if (bk >= NUM_L1_BANKS) {
                        bk -= NUM_L1_BANKS;
                        roff += VPAGE;
                    }
                    uint32_t src = vaddr + roff;
                    if (__builtin_expect(has_bank_off, 0)) {
                        src += bank_to_l1_offset[bk];
                    }
                    pair_read(bank_xy[bk], src, blk + 2 * TB16);
                } else {
                    pair_read(my_xy, MEM_ZEROS_BASE, blk + 2 * TB16);
                }
                nrd += 2;
            }
        }
        asm volatile("" ::: "memory");
        noc_reads_num_issued[noc_index] += nrd;
#endif

        noc_async_read_barrier();

        cb_push_back(cb_in, NS);
        cb_pop_front(cb_off, 1);
        if (has_feed) {
            cb_push_back(cb_raw, 1);
        }

        if constexpr (WRITES_OUT) {
            if (prev != 0xFFFFFFFFu) {
                cb_wait_front(cb_out, 1);
                noc_async_write(get_read_ptr(cb_out), out_acc.get_noc_addr(prev), TB16);
                noc_async_writes_flushed();
                cb_pop_front(cb_out, 1);
            }
        }
        prev = w;
    }

    if constexpr (WRITES_OUT) {
        cb_wait_front(cb_out, 1);
        noc_async_write(get_read_ptr(cb_out), out_acc.get_noc_addr(prev), TB16);
        noc_async_write_barrier();
        cb_pop_front(cb_out, 1);
    }
}
