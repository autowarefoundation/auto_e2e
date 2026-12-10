// SPDX-License-Identifier: Apache-2.0
// msda_cm (tt/msda_cm.py): the AutoE2E spatial cross-attention as ONE kernel per layer, cell-major.
// Phase AE-4a reader optimizations:
//   - MSDA_CM_PINL3:   pin head j0's entire L3 quad map in local L1 at startup (zero remote L3 NOC / division).
//   - MSDA_CM_FASTLUT: precompute (row_y << 8) | bank_y LUT for L0..L2 + 1-cycle DMEM bank_xy[2*NUM_L1_BANKS]
//                      (eliminates per-point udivsi3_const_divisor<120> and y0 * wv1 multiply).
//   - Compact active rows (act_r, act_rb, act_cam) once per slot k instead of rescanning T across all 4 levels.
#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#ifdef MSDA_K_TIMING
#include "tools/profiler/kernel_profiler.hpp"
#define TNOW() reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L)
#endif

constexpr uint32_t PART = get_compile_time_arg_val(0);
constexpr uint32_t cb_in = get_compile_time_arg_val(1);
constexpr uint32_t cb_t = get_compile_time_arg_val(3);     // own scratch: 2 or 3 T pages
constexpr uint32_t cb_out = get_compile_time_arg_val(5);
constexpr uint32_t cb_ctl = get_compile_time_arg_val(6);
constexpr uint32_t NB = get_compile_time_arg_val(7);
constexpr uint32_t NQ = get_compile_time_arg_val(8);
constexpr uint32_t H = get_compile_time_arg_val(9);
constexpr uint32_t NC = get_compile_time_arg_val(10);
constexpr uint32_t GX = get_compile_time_arg_val(11);
constexpr uint32_t WRITES_OUT = get_compile_time_arg_val(12);
constexpr uint32_t PUSHES_CTL = get_compile_time_arg_val(13);
constexpr uint32_t NCAM = get_compile_time_arg_val(14);
constexpr uint32_t K = get_compile_time_arg_val(15);
constexpr int32_t HV[4] = {get_compile_time_arg_val(16), get_compile_time_arg_val(17), get_compile_time_arg_val(18),
                           get_compile_time_arg_val(19)};
constexpr int32_t WV[4] = {get_compile_time_arg_val(20), get_compile_time_arg_val(21), get_compile_time_arg_val(22),
                           get_compile_time_arg_val(23)};
constexpr uint32_t OFF_TW = get_compile_time_arg_val(24);
constexpr uint32_t OFF_C0 = get_compile_time_arg_val(25);
constexpr uint32_t LG_TW = get_compile_time_arg_val(26);
constexpr uint32_t LG_C0 = get_compile_time_arg_val(27);
#ifdef MSDA_CM_FUSED
constexpr bool FUSED = true;
#else
constexpr bool FUSED = false;
#endif
#ifdef MSDA_CM_PINL3
constexpr bool PIN_L3 = true;
#else
constexpr bool PIN_L3 = false;
#endif
#ifdef MSDA_CM_FASTLUT
constexpr bool FAST_LUT = true;
#else
constexpr bool FAST_LUT = false;
#endif
#if defined(MSDA_CM_FUSED) && defined(MSDA_CM_PRECONV)
#error "msda_cm: MSDA_CM_FUSED and MSDA_CM_PRECONV are mutually exclusive"
#endif
constexpr uint32_t L_PAGE = FUSED ? 2048 : 4096;
constexpr uint32_t cb_q = 4, cb_wt = 25, cb_bias = 26;
constexpr auto t_args = TensorAccessorArgs<28>();
constexpr auto l_args = TensorAccessorArgs<t_args.next_compile_time_args_offset()>();
constexpr auto a_args = TensorAccessorArgs<l_args.next_compile_time_args_offset()>();
constexpr auto o_args = TensorAccessorArgs<a_args.next_compile_time_args_offset()>();
constexpr auto at_args = TensorAccessorArgs<o_args.next_compile_time_args_offset()>();
constexpr uint32_t cb_at = 27;
constexpr uint32_t cb_l3 = 28;
constexpr uint32_t cb_ylut = 29;

constexpr uint32_t cb_lg = 12;
constexpr uint32_t cb_raw = PART ? 18 : 17, cb_off = PART ? 22 : 21;
#ifdef MSDA_CM_SKIP0
constexpr uint32_t cb_z = 24;
#endif

constexpr uint32_t P = 8;
constexpr uint32_t PH = P / 2;
constexpr uint32_t NS = PH * 4;
constexpr uint32_t TB16 = 2048, TB32 = 4096, QPAGE = 256;
constexpr uint32_t NWORK = NB * H;
static_assert(K >= 1 && K <= 2, "msda_cm: 1 or 2 camera slots");

constexpr uint32_t YOFF[3] = {
    0u,
    NCAM * static_cast<uint32_t>(HV[0] + 1),
    NCAM * (static_cast<uint32_t>(HV[0] + 1) + static_cast<uint32_t>(HV[1] + 1)),
};

template <uint32_t L, uint32_t Q>
constexpr uint32_t pos_col() { return (L >> 1) * 256 + 2 * ((2 * Q + 7 * (L & 1)) & 7); }

static inline void zero_l1(uint32_t addr, uint32_t bytes) {
    const uint64_t z = get_noc_addr(MEM_ZEROS_BASE);
    for (uint32_t o = 0; o < bytes; o += MEM_ZEROS_SIZE) {
        noc_async_read(z, addr + o, MEM_ZEROS_SIZE);
    }
}

static inline void quad_read(uint32_t xy, uint32_t src, uint32_t dst) {
    while (!noc_cmd_buf_ready(noc_index, read_cmd_buf));
    NOC_CMD_BUF_WRITE_REG(noc_index, read_cmd_buf, NOC_RET_ADDR_LO, dst);
    NOC_CMD_BUF_WRITE_REG(noc_index, read_cmd_buf, NOC_TARG_ADDR_LO, src);
    NOC_CMD_BUF_WRITE_REG(noc_index, read_cmd_buf, NOC_TARG_ADDR_COORDINATE, xy);
    NOC_CMD_BUF_WRITE_REG(noc_index, read_cmd_buf, NOC_CMD_CTRL, NOC_CTRL_SEND_REQ);
}

static inline void quad_read_local(uint32_t src, uint32_t dst) {
    while (!noc_cmd_buf_ready(noc_index, read_cmd_buf));
    NOC_CMD_BUF_WRITE_REG(noc_index, read_cmd_buf, NOC_RET_ADDR_LO, dst);
    NOC_CMD_BUF_WRITE_REG(noc_index, read_cmd_buf, NOC_TARG_ADDR_LO, src);
    NOC_CMD_BUF_WRITE_REG(noc_index, read_cmd_buf, NOC_CMD_CTRL, NOC_CTRL_SEND_REQ);
}

struct ReadCtx {
    uint32_t my_xy;
    uint32_t l3_base;
    const uint32_t* ylut;
    const uint32_t* bank_xy;
    bool has_bank_off;
};

struct ActiveSlot {
    uint32_t n;
    uint8_t r[32];
    uint8_t cam[32];
    uint16_t rb[32];
};

static inline void build_active(const int32_t* T, uint32_t k, uint32_t rows, ActiveSlot& act) {
    uint32_t n = 0;
    for (uint32_t r = 0; r < rows; ++r) {
        const uint32_t rb = ((r >> 4) << 9) + ((r & 15) << 4);
        const int32_t cam = T[rb + 256 + k];
        if (cam >= 0) {
            act.r[n] = static_cast<uint8_t>(r);
            act.cam[n] = static_cast<uint8_t>(cam);
            act.rb[n] = static_cast<uint16_t>(rb);
            ++n;
        }
    }
    act.n = n;
}

template <uint32_t L, uint32_t Q>
static inline uint32_t point(const int32_t* prow, uint32_t pbase, uint32_t mbase, uint32_t dst,
                             const uint32_t* ylut_cam, uint32_t l3_cam_addr, const ReadCtx& ctx) {
    constexpr int32_t hv = HV[L], wv = WV[L];
    constexpr uint32_t wv1 = static_cast<uint32_t>(wv + 1);
    const int32_t vx = prow[pos_col<L, Q>()];
    const int32_t vy = prow[pos_col<L, Q>() + 1];
    const uint32_t x0p = static_cast<uint32_t>((vx >> 16) + 1);
    const uint32_t y0p = static_cast<uint32_t>((vy >> 16) + 1);
    if (x0p > static_cast<uint32_t>(wv) || y0p > static_cast<uint32_t>(hv)) {
        return 0;
    }
#ifdef MSDA_K_NOREAD
    return 0;
#endif
    if constexpr (L == 3 && PIN_L3) {
        const uint32_t src = l3_cam_addr + ((y0p * wv1 + x0p) << 8);
        quad_read_local(src, dst);
        return 1;
    } else if constexpr (L < 3 && FAST_LUT && WV[L] < static_cast<int32_t>(NUM_L1_BANKS)) {
        const uint32_t e = ylut_cam[y0p];
        const uint32_t b = (e & 0xFFu) + x0p;
        const uint32_t wrap = (b >= NUM_L1_BANKS) ? QPAGE : 0u;
        uint32_t src = mbase + (e & ~0xFFu) + wrap;
        if (__builtin_expect(ctx.has_bank_off, 0)) {
            src += bank_to_l1_offset[b >= NUM_L1_BANKS ? b - NUM_L1_BANKS : b];
        }
        quad_read(ctx.bank_xy[b], src, dst);
        return 1;
    } else if constexpr (L < 3 && FAST_LUT) {
        const uint32_t e = ylut_cam[y0p];
        uint32_t b = (e & 0xFFu) + x0p;
        uint32_t roff = e & ~0xFFu;
        while (b >= NUM_L1_BANKS) {
            b -= NUM_L1_BANKS;
            roff += QPAGE;
        }
        uint32_t src = mbase + roff;
        if (__builtin_expect(ctx.has_bank_off, 0)) {
            src += bank_to_l1_offset[b];
        }
        quad_read(ctx.bank_xy[b], src, dst);
        return 1;
    } else {
        const uint32_t pg = pbase + y0p * wv1 + x0p;
        const uint32_t row = udivsi3_const_divisor<NUM_L1_BANKS>(pg);
        const uint32_t bank = pg - row * NUM_L1_BANKS;
        quad_read(l1_bank_to_noc_xy[noc_index][bank], mbase + row * QPAGE + bank_to_l1_offset[bank], dst);
        return 1;
    }
}

template <uint32_t L>
static inline uint32_t chunk(const ActiveSlot& act, const int32_t* POS, uint32_t nslot,
                             uint32_t jcam, uint32_t mbase, uint32_t in_base, const ReadCtx& ctx) {
    constexpr uint32_t hv1 = static_cast<uint32_t>(HV[L] + 1);
    constexpr uint32_t wv1 = static_cast<uint32_t>(WV[L] + 1);
    constexpr uint32_t plane = hv1 * wv1;
    if (!nslot || act.n == 0) {
        return 0;
    }
    if constexpr (L == 3 && PIN_L3) {
        while (!noc_cmd_buf_ready(noc_index, read_cmd_buf));
        NOC_CMD_BUF_WRITE_REG(noc_index, read_cmd_buf, NOC_TARG_ADDR_COORDINATE, ctx.my_xy);
    }
    const uint32_t* ylut_l = nullptr;
    if constexpr (L < 3 && FAST_LUT) {
        ylut_l = ctx.ylut + YOFF[L];
    }
    uint32_t nrd = 0;
    const uint32_t n = act.n;
    for (uint32_t i = 0; i < n; ++i) {
        const uint32_t cam = act.cam[i];
        const uint32_t rb = act.rb[i];
        const uint32_t r = act.r[i];
        const uint32_t pbase = (jcam + cam) * plane;
        const uint32_t* ylut_cam = (L < 3 && FAST_LUT) ? (ylut_l + cam * hv1) : nullptr;
        const uint32_t l3_cam_addr = (L == 3 && PIN_L3) ? (ctx.l3_base + ((cam * plane) << 8)) : 0u;
        const int32_t* prow = POS + rb;
        const uint32_t sbase = in_base + r * QPAGE;
        nrd += point<L, 0>(prow, pbase, mbase, sbase,            ylut_cam, l3_cam_addr, ctx);
        nrd += point<L, 1>(prow, pbase, mbase, sbase + 4 * TB16, ylut_cam, l3_cam_addr, ctx);
        nrd += point<L, 2>(prow, pbase, mbase, sbase + 8 * TB16, ylut_cam, l3_cam_addr, ctx);
        nrd += point<L, 3>(prow, pbase, mbase, sbase + 12 * TB16, ylut_cam, l3_cam_addr, ctx);
    }
    return nrd;
}

void kernel_main() {
    const uint32_t ci = get_absolute_logical_y() * GX + get_absolute_logical_x();
    if (ci >= NC || ci >= NWORK) {
        return;
    }
    const auto t_acc = TensorAccessor(t_args, get_common_arg_val<uint32_t>(0), TB32);
    const auto l_acc = TensorAccessor(l_args, get_common_arg_val<uint32_t>(1), L_PAGE);
    const auto a_acc = TensorAccessor(a_args, get_common_arg_val<uint32_t>(2), TB32);
    const auto o_acc = TensorAccessor(o_args, get_common_arg_val<uint32_t>(3), TB16);
    const auto at_acc = TensorAccessor(at_args, get_common_arg_val<uint32_t>(8), TB32);
    const uint32_t maddr[4] = {get_common_arg_val<uint32_t>(4), get_common_arg_val<uint32_t>(5),
                               get_common_arg_val<uint32_t>(6), get_common_arg_val<uint32_t>(7)};
    const uint32_t j0 = ci % H;

    // 1-cycle local DMEM bank_xy[2*NUM_L1_BANKS] table + bank_to_l1_offset zero check
    uint32_t bank_xy[2 * NUM_L1_BANKS];
    uint32_t off_or = 0;
    for (uint32_t b = 0; b < NUM_L1_BANKS; ++b) {
        const uint32_t xy = l1_bank_to_noc_xy[noc_index][b];
        bank_xy[b] = xy;
        bank_xy[b + NUM_L1_BANKS] = xy;
        off_or |= static_cast<uint32_t>(bank_to_l1_offset[b]);
    }
    ReadCtx rctx{NOC_XY_ENCODING(my_x[noc_index], my_y[noc_index]), 0u, nullptr, bank_xy, off_or != 0u};

    // the staging blocks: zero once (rows that read nothing keep earlier finite values; their weights are 0)
    cb_reserve_back(cb_in, 2 * NS);
    zero_l1(get_write_ptr(cb_in), 2 * NS * TB16);
#ifdef MSDA_CM_SKIP0
    uint32_t zbuf = 0;
    if constexpr (WRITES_OUT) {
        cb_reserve_back(cb_z, 1);
        zbuf = get_write_ptr(cb_z);
        zero_l1(zbuf, TB16);
    }
#endif
    if constexpr (FUSED && PUSHES_CTL) {
        cb_reserve_back(cb_wt, 24);
        cb_reserve_back(cb_bias, 3);
        const uint32_t wa = get_write_ptr(cb_wt);
        const uint32_t ba = get_write_ptr(cb_bias);
        for (uint32_t kt = 0; kt < 8; ++kt) {
            for (uint32_t n = 0; n < 3; ++n) {
                noc_async_read(a_acc.get_noc_addr(kt * LG_TW + 3 * j0 + n), wa + (3 * kt + n) * TB32, TB32);
            }
        }
        for (uint32_t n = 0; n < 3; ++n) {
            noc_async_read(a_acc.get_noc_addr(8 * LG_TW + 3 * j0 + n), ba + n * TB32, TB32);
        }
    }
    if constexpr (PIN_L3 && PUSHES_CTL) {
        constexpr uint32_t L3_PLANE = static_cast<uint32_t>((HV[3] + 1) * (WV[3] + 1));
        constexpr uint32_t L3_PAGES = NCAM * L3_PLANE;
        cb_reserve_back(cb_l3, 1);
        rctx.l3_base = get_write_ptr(cb_l3);
        const uint32_t pg0 = j0 * L3_PAGES;
        noc_async_read_one_packet_set_state(get_noc_addr(MEM_ZEROS_BASE), QPAGE);
        for (uint32_t i = 0; i < L3_PAGES; ++i) {
            const uint32_t pg = pg0 + i;
            const uint32_t row = udivsi3_const_divisor<NUM_L1_BANKS>(pg);
            const uint32_t bank = pg - row * NUM_L1_BANKS;
            quad_read(bank_xy[bank], maddr[3] + row * QPAGE + bank_to_l1_offset[bank], rctx.l3_base + (i << 8));
        }
        asm volatile("" ::: "memory");
        noc_reads_num_issued[noc_index] += L3_PAGES;
    }
    if constexpr (FAST_LUT && PUSHES_CTL) {
        cb_reserve_back(cb_ylut, 1);
        uint32_t* ydst = reinterpret_cast<uint32_t*>(get_write_ptr(cb_ylut));
        auto fill_ylut = [&](uint32_t* dst, uint32_t hv1, uint32_t wv1) {
            const uint32_t plane = hv1 * wv1;
            const uint32_t pg0 = j0 * NCAM * plane;
            uint32_t row = udivsi3_const_divisor<NUM_L1_BANKS>(pg0);
            uint32_t bank = pg0 - row * NUM_L1_BANKS;
            for (uint32_t c = 0; c < NCAM; ++c) {
                for (uint32_t y = 0; y < hv1; ++y) {
                    dst[c * hv1 + y] = (row << 8) | bank;
                    bank += wv1;
                    while (bank >= NUM_L1_BANKS) {
                        bank -= NUM_L1_BANKS;
                        ++row;
                    }
                }
            }
        };
        fill_ylut(ydst + YOFF[0], static_cast<uint32_t>(HV[0] + 1), static_cast<uint32_t>(WV[0] + 1));
        fill_ylut(ydst + YOFF[1], static_cast<uint32_t>(HV[1] + 1), static_cast<uint32_t>(WV[1] + 1));
        fill_ylut(ydst + YOFF[2], static_cast<uint32_t>(HV[2] + 1), static_cast<uint32_t>(WV[2] + 1));
        asm volatile("" ::: "memory");
        rctx.ylut = ydst;
        cb_push_back(cb_ylut, 1);
    }
#ifdef MSDA_CM_SKIP0
    cb_reserve_back(cb_t, 3);
#else
    cb_reserve_back(cb_t, 2);
#endif
    const uint32_t sbuf = get_write_ptr(cb_t);
    noc_async_read_barrier();
    if constexpr (FUSED && PUSHES_CTL) {
        cb_push_back(cb_wt, 24);
        cb_push_back(cb_bias, 3);
    }
    if constexpr (PIN_L3) {
        if constexpr (PUSHES_CTL) {
            cb_push_back(cb_l3, 1);
        } else {
            cb_wait_front(cb_l3, 1);
            rctx.l3_base = get_read_ptr(cb_l3);
        }
    }
    if constexpr (FAST_LUT && !PUSHES_CTL) {
        cb_wait_front(cb_ylut, 1);
        rctx.ylut = reinterpret_cast<const uint32_t*>(get_read_ptr(cb_ylut));
    }

    auto raw = [&](uint32_t w) {
        const uint32_t b = w / H;
        if constexpr (FUSED) {
            if constexpr (PUSHES_CTL) {
                cb_reserve_back(cb_q, 8);
                const uint32_t qa = get_write_ptr(cb_q);
                for (uint32_t kt = 0; kt < 8; ++kt) {
                    noc_async_read(l_acc.get_noc_addr(b * OFF_TW + kt), qa + kt * L_PAGE, L_PAGE);
                }
                cb_reserve_back(cb_at, 3);
                for (uint32_t i = 0; i < 3; ++i) {
                    noc_async_read(at_acc.get_noc_addr(3 * b + i), get_write_ptr(cb_at) + i * TB32, TB32);
                }
            }
            return;
        }
        const uint32_t j = w - b * H;
        cb_reserve_back(cb_raw, 1);
        noc_async_read(l_acc.get_noc_addr(b * OFF_TW + OFF_C0 + 2 * j + PART), get_write_ptr(cb_raw), TB32);
        if constexpr (PUSHES_CTL) {
            cb_reserve_back(cb_lg, 1);
            noc_async_read(a_acc.get_noc_addr(b * LG_TW + LG_C0 + j), get_write_ptr(cb_lg), TB32);
            cb_reserve_back(cb_at, 3);
            for (uint32_t i = 0; i < 3; ++i) {
                noc_async_read(at_acc.get_noc_addr(3 * b + i), get_write_ptr(cb_at) + i * TB32, TB32);
            }
        }
    };
    auto raw_push = [&]() {
        if constexpr (FUSED) {
            if constexpr (PUSHES_CTL) {
                cb_push_back(cb_q, 8);
                cb_push_back(cb_at, 3);
            }
            return;
        }
        cb_push_back(cb_raw, 1);
        if constexpr (PUSHES_CTL) {
            cb_push_back(cb_lg, 1);
            cb_push_back(cb_at, 3);
        }
    };
#ifdef MSDA_K_TIMING
    uint32_t t_res = 0, t_loop = 0, t_bar = 0, t_out = 0, t_hdr = 0, t0, t1;
#endif

    ActiveSlot act;
    uint32_t prev = 0xFFFFFFFF;
#ifdef MSDA_CM_SKIP0
    auto block_nslot = [](const volatile tt_l1_ptr int32_t* T, uint32_t b) -> uint32_t {
        const uint32_t rows = NQ - b * 32 < 32 ? NQ - b * 32 : 32;
        uint32_t nslot = 0;
        for (uint32_t r = 0; r < rows; ++r) {
            const uint32_t c = static_cast<uint32_t>(T[((r >> 4) << 9) + ((r & 15) << 4) + 256 + 2]);
            nslot = c > nslot ? c : nslot;
        }
        return nslot > K ? K : nslot;
    };
    auto push_ctl = [](uint32_t nch) {
        if constexpr (PUSHES_CTL) {
            cb_reserve_back(cb_ctl, 1);
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_ctl))[0] = nch;
            cb_push_back(cb_ctl, 1);
        }
    };
    auto sync_scan = [&](uint32_t w, uint32_t slot, uint32_t& ow, uint32_t& ons) -> bool {
        const uint32_t dst = sbuf + slot * TB32;
        for (; w < NWORK; w += NC) {
            noc_async_read(t_acc.get_noc_addr(w / H), dst, TB32);
            noc_async_read_barrier();
            asm volatile("" ::: "memory");
            const uint32_t ns = block_nslot(reinterpret_cast<const volatile tt_l1_ptr int32_t*>(dst), w / H);
            if (ns > 0) {
                ow = w;
                ons = ns;
                return true;
            }
            if constexpr (WRITES_OUT) {
                noc_async_write(zbuf, o_acc.get_noc_addr(w), TB16);
            }
        }
        return false;
    };

    uint32_t cur_w = 0, cur_nslot = 0, cur_slot = 0;
    if (!sync_scan(ci, cur_slot, cur_w, cur_nslot)) {
        push_ctl(0);
        if constexpr (WRITES_OUT) {
            noc_async_write_barrier();
        }
#ifdef MSDA_K_TIMING
        DeviceTimestampedData("res", t_res);
        DeviceTimestampedData("hdr", t_hdr);
        DeviceTimestampedData("loop", t_loop);
        DeviceTimestampedData("bar", t_bar);
        DeviceTimestampedData("out", t_out);
#endif
        return;
    }
    raw(cur_w);
    noc_async_read_barrier();
    raw_push();
    push_ctl(cur_nslot * 4);

    uint32_t nxt_w = 0, nxt_nslot = 0, nxt_slot = 1;
    bool has_nxt = sync_scan(cur_w + NC, nxt_slot, nxt_w, nxt_nslot);
    if (has_nxt) {
        raw(nxt_w);
        noc_async_read_barrier();
        raw_push();
        push_ctl(nxt_nslot * 4);
    } else {
        push_ctl(0);
    }

    while (true) {
#ifdef MSDA_K_TIMING
        t0 = TNOW();
#endif
        const uint32_t b = cur_w / H;
        const uint32_t j = cur_w - b * H;
        const uint32_t rows = NQ - b * 32 < 32 ? NQ - b * 32 : 32;
        const uint32_t nch = cur_nslot * 4;
        const int32_t* T = reinterpret_cast<const int32_t*>(sbuf + cur_slot * TB32);
        cb_wait_front(cb_off, 2);
        const int32_t* POS = reinterpret_cast<const int32_t*>(get_read_ptr(cb_off));
#ifdef MSDA_K_TIMING
        t1 = TNOW();
        t_hdr += t1 - t0;
#endif
        const uint32_t scn_slot = 3 - cur_slot - nxt_slot;
        uint32_t scn_w = has_nxt ? nxt_w + NC : NWORK;
        uint32_t scn_nslot = 0;
        uint32_t scn_st = 0;
        const uint32_t jcam = j * NCAM;
        for (uint32_t ch = 0; ch < nch; ++ch) {
            const uint32_t k = ch >> 2;
            const uint32_t l = ch & 3;
            if (l == 0) {
                build_active(T, k, rows, act);
            }
#ifdef MSDA_K_TIMING
            t0 = TNOW();
#endif
            cb_reserve_back(cb_in, NS);
#ifdef MSDA_K_TIMING
            t1 = TNOW();
            t_res += t1 - t0;
#endif
            if (scn_st == 0 && scn_w < NWORK) {
                noc_async_read(t_acc.get_noc_addr(scn_w / H), sbuf + scn_slot * TB32, TB32);
                scn_st = 1;
            }
#ifdef MSDA_K_RDNONE
            if (scn_st == 1 || scn_st == 2) {
                noc_async_read_barrier();
            }
            cb_push_back(cb_in, NS);
#else
            const uint32_t in_base = get_write_ptr(cb_in);
            noc_async_read_one_packet_set_state(get_noc_addr(MEM_ZEROS_BASE), QPAGE);
            uint32_t nrd;
            const int32_t* PK = POS + k * 1024;
            if (l == 0) {
                nrd = chunk<0>(act, PK, cur_nslot, jcam, maddr[0], in_base, rctx);
            } else if (l == 1) {
                nrd = chunk<1>(act, PK, cur_nslot, jcam, maddr[1], in_base, rctx);
            } else if (l == 2) {
                nrd = chunk<2>(act, PK, cur_nslot, jcam, maddr[2], in_base, rctx);
            } else {
                nrd = chunk<3>(act, PK, cur_nslot, jcam, maddr[3], in_base, rctx);
            }
            asm volatile("" ::: "memory");
            noc_reads_num_issued[noc_index] += nrd;
#ifdef MSDA_K_TIMING
            t0 = TNOW();
            t_loop += t0 - t1;
#endif
            noc_async_read_barrier();
            asm volatile("" ::: "memory");
#ifdef MSDA_K_TIMING
            t1 = TNOW();
            t_bar += t1 - t0;
#endif
            cb_push_back(cb_in, NS);
#endif
            if (scn_st == 1) {
                const uint32_t ns = block_nslot(
                    reinterpret_cast<const volatile tt_l1_ptr int32_t*>(sbuf + scn_slot * TB32), scn_w / H);
                if (ns > 0) {
                    scn_nslot = ns;
                    raw(scn_w);
                    scn_st = 2;
                } else {
                    if constexpr (WRITES_OUT) {
                        noc_async_write(zbuf, o_acc.get_noc_addr(scn_w), TB16);
                    }
                    scn_w += NC;
                    scn_st = 0;
                }
            } else if (scn_st == 2) {
                scn_st = 3;
            }
        }
        cb_pop_front(cb_off, 2);
        if constexpr (WRITES_OUT) {
            if (prev != 0xFFFFFFFF) {
#ifdef MSDA_K_TIMING
                t0 = TNOW();
#endif
                cb_wait_front(cb_out, 1);
#ifdef MSDA_K_TIMING
                t_out += TNOW() - t0;
#endif
                noc_async_write(get_read_ptr(cb_out), o_acc.get_noc_addr(prev), TB16);
                noc_async_writes_flushed();
                cb_pop_front(cb_out, 1);
            }
        }
        prev = cur_w;
        if (!has_nxt) {
            break;
        }
        cur_w = nxt_w;
        cur_nslot = nxt_nslot;
        cur_slot = nxt_slot;
        nxt_slot = scn_slot;
        if (scn_st == 2) {
            noc_async_read_barrier();
            scn_st = 3;
        } else if (scn_st == 0 && scn_w < NWORK) {
            if (sync_scan(scn_w, nxt_slot, scn_w, scn_nslot)) {
                raw(scn_w);
                noc_async_read_barrier();
                scn_st = 3;
            }
        }
        if (scn_st == 3) {
            has_nxt = true;
            nxt_w = scn_w;
            nxt_nslot = scn_nslot;
            raw_push();
            push_ctl(nxt_nslot * 4);
        } else {
            has_nxt = false;
            push_ctl(0);
        }
    }
    if constexpr (WRITES_OUT) {
        cb_wait_front(cb_out, 1);
        noc_async_write(get_read_ptr(cb_out), o_acc.get_noc_addr(prev), TB16);
        noc_async_write_barrier();
        cb_pop_front(cb_out, 1);
    }
#else
    uint32_t set = 0;
    noc_async_read(t_acc.get_noc_addr(ci / H), sbuf, TB32);
    raw(ci);
    noc_async_read_barrier();
    raw_push();
    if (ci + NC < NWORK) {
        raw(ci + NC);
    }
    for (uint32_t w = ci; w < NWORK; w += NC) {
        const uint32_t b = w / H;
        const uint32_t j = w - b * H;
#ifdef MSDA_K_TIMING
        t0 = TNOW();
#endif
        noc_async_read_barrier();
        const uint32_t tbase = sbuf + set * TB32;
        if (w + NC < NWORK) {
            raw_push();
            noc_async_read(t_acc.get_noc_addr((w + NC) / H), sbuf + (set ^ 1) * TB32, TB32);
            if (w + 2 * NC < NWORK) {
                raw(w + 2 * NC);
            }
        }
        set ^= 1;
        int32_t* T = reinterpret_cast<int32_t*>(tbase);
        cb_wait_front(cb_off, 2);
        const int32_t* POS = reinterpret_cast<const int32_t*>(get_read_ptr(cb_off));
        const uint32_t rows = NQ - b * 32 < 32 ? NQ - b * 32 : 32;
        uint32_t nslot = 0;
        for (uint32_t r = 0; r < rows; ++r) {
            const uint32_t c = static_cast<uint32_t>(T[((r >> 4) << 9) + ((r & 15) << 4) + 256 + 2]);
            nslot = c > nslot ? c : nslot;
        }
        nslot = nslot > K ? K : nslot;
        const uint32_t nch = nslot ? nslot * 4 : 1;
        if constexpr (PUSHES_CTL) {
            cb_reserve_back(cb_ctl, 1);
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_ctl))[0] = nch;
            cb_push_back(cb_ctl, 1);
        }
#ifdef MSDA_K_TIMING
        t1 = TNOW();
        t_hdr += t1 - t0;
#endif
        const uint32_t jcam = j * NCAM;
        for (uint32_t ch = 0; ch < nch; ++ch) {
            const uint32_t k = ch >> 2;
            const uint32_t l = ch & 3;
            if (l == 0) {
                build_active(T, k, rows, act);
            }
#ifdef MSDA_K_TIMING
            t0 = TNOW();
#endif
            cb_reserve_back(cb_in, NS);
#ifdef MSDA_K_TIMING
            t1 = TNOW();
            t_res += t1 - t0;
#endif
#ifdef MSDA_K_RDNONE
            cb_push_back(cb_in, NS);
            continue;
#endif
            const uint32_t in_base = get_write_ptr(cb_in);
            noc_async_read_one_packet_set_state(get_noc_addr(MEM_ZEROS_BASE), QPAGE);
            uint32_t nrd;
            const int32_t* PK = POS + k * 1024;
            if (l == 0) {
                nrd = chunk<0>(act, PK, nslot, jcam, maddr[0], in_base, rctx);
            } else if (l == 1) {
                nrd = chunk<1>(act, PK, nslot, jcam, maddr[1], in_base, rctx);
            } else if (l == 2) {
                nrd = chunk<2>(act, PK, nslot, jcam, maddr[2], in_base, rctx);
            } else {
                nrd = chunk<3>(act, PK, nslot, jcam, maddr[3], in_base, rctx);
            }
            asm volatile("" ::: "memory");
            noc_reads_num_issued[noc_index] += nrd;
#ifdef MSDA_K_TIMING
            t0 = TNOW();
            t_loop += t0 - t1;
#endif
            noc_async_read_barrier();
#ifdef MSDA_K_TIMING
            t1 = TNOW();
            t_bar += t1 - t0;
#endif
            cb_push_back(cb_in, NS);
        }
        cb_pop_front(cb_off, 2);
        if constexpr (WRITES_OUT) {
            if (prev != 0xFFFFFFFF) {
#ifdef MSDA_K_TIMING
                t0 = TNOW();
#endif
                cb_wait_front(cb_out, 1);
#ifdef MSDA_K_TIMING
                t_out += TNOW() - t0;
#endif
                noc_async_write(get_read_ptr(cb_out), o_acc.get_noc_addr(prev), TB16);
                noc_async_writes_flushed();
                cb_pop_front(cb_out, 1);
            }
        }
        prev = w;
    }
    if constexpr (WRITES_OUT) {
        cb_wait_front(cb_out, 1);
        noc_async_write(get_read_ptr(cb_out), o_acc.get_noc_addr(prev), TB16);
        noc_async_write_barrier();
        cb_pop_front(cb_out, 1);
    }
#endif
#ifdef MSDA_K_TIMING
    DeviceTimestampedData("res", t_res);
    DeviceTimestampedData("hdr", t_hdr);
    DeviceTimestampedData("loop", t_loop);
    DeviceTimestampedData("bar", t_bar);
    DeviceTimestampedData("out", t_out);
#endif
}
