#include "flagos-spacemit-qsa-ops.h"

#include "flagos-spacemit-ime-kernels.h"
#include "flagos-spacemit-kernels.h"
#include "flagos-spacemit-weights.h"

#include "ggml-backend.h"
#include "ggml-impl.h"

#if defined(GGML_FLAGOS_SPACEMIT_RVV)
#    include <riscv_vector.h>
#endif

#include <algorithm>
#include <atomic>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace {

constexpr ggml_fp16_t k_f16_zero    = 0x0000u;
constexpr ggml_fp16_t k_f16_neg_inf = 0xFC00u;

inline bool is_plain_storage(const ggml_tensor * t) {
    const ggml_backend_buffer_t buffer = t->view_src != nullptr ? t->view_src->buffer : t->buffer;
    return (buffer != nullptr && ggml_backend_buffer_is_host(buffer)) ||
           spacemit_storage_layout(t) == spacemit_layout::plain;
}

inline int64_t wrap_around(int64_t coord, int64_t size) {
    const int64_t r = coord % size;
    return r < 0 ? r + size : r;
}

int parse_qsa_kv_rows_setting() {
    const char * v = std::getenv("FLAGOS_SPACEMIT_QSA_KV_ROWS");
    if (v == nullptr || *v == '\0' || std::strcmp(v, "supported") == 0 || std::strcmp(v, "on") == 0 ||
        std::strcmp(v, "1") == 0) {
        return static_cast<int>(spacemit_kv_rows_mode::supported);
    }
    if (std::strcmp(v, "off") == 0 || std::strcmp(v, "0") == 0) {
        return static_cast<int>(spacemit_kv_rows_mode::off);
    }
    if (std::strcmp(v, "qsa") == 0) {
        return static_cast<int>(spacemit_kv_rows_mode::qsa);
    }
    if (std::strcmp(v, "all") == 0) {
        return static_cast<int>(spacemit_kv_rows_mode::all);
    }
    static std::atomic<bool> warned{ false };
    if (!warned.exchange(true)) {
        GGML_LOG_WARN("%s: FLAGOS_SPACEMIT_QSA_KV_ROWS=%s: not all/supported/qsa/off (or on/1/0), taken as supported\n",
                      __func__, v);
    }
    return static_cast<int>(spacemit_kv_rows_mode::supported);
}

int qsa_kv_rows_setting_from_env() {
    static std::atomic<int>      value{ static_cast<int>(spacemit_kv_rows_mode::supported) };
    static std::atomic<uint32_t> seen{ 0 };
    return spacemit_cached_switch(value, seen, parse_qsa_kv_rows_setting);
}

#if defined(GGML_FLAGOS_SPACEMIT_RVV)

inline bool use_rvv_vlen1024() {
    return !spacemit_use_reference() && __riscv_vlenb() == 128;
}

// 4-way unrolled RVV vse8m8 zero-fill (4096 B/iter at VLEN 1024).
void rvv_zero_bytes(void * dst, size_t n_bytes) {
    auto * p = static_cast<uint8_t *>(dst);
    size_t n = n_bytes;
    if (n >= 4096) {
        const size_t     vl = __riscv_vsetvl_e8m8(1024);
        const vuint8m8_t z  = __riscv_vmv_v_x_u8m8(0, vl);
        while (n >= 4 * vl) {
            __riscv_vse8_v_u8m8(p, z, vl);
            __riscv_vse8_v_u8m8(p + vl, z, vl);
            __riscv_vse8_v_u8m8(p + 2 * vl, z, vl);
            __riscv_vse8_v_u8m8(p + 3 * vl, z, vl);
            p += 4 * vl;
            n -= 4 * vl;
        }
    }
    while (n > 0) {
        const size_t     vl = __riscv_vsetvl_e8m8(n);
        const vuint8m8_t z  = __riscv_vmv_v_x_u8m8(0, vl);
        __riscv_vse8_v_u8m8(p, z, vl);
        p += vl;
        n -= vl;
    }
}

// 4-way unrolled RVV vse16m8 fill (4096 B/iter at VLEN 1024).
void rvv_fill_u16(uint16_t * dst, uint16_t val, int64_t count) {
    size_t n = static_cast<size_t>(count);
    if (n >= 2048) {
        const size_t      vl = __riscv_vsetvl_e16m8(512);
        const vuint16m8_t v  = __riscv_vmv_v_x_u16m8(val, vl);
        while (n >= 4 * vl) {
            __riscv_vse16_v_u16m8(dst, v, vl);
            __riscv_vse16_v_u16m8(dst + vl, v, vl);
            __riscv_vse16_v_u16m8(dst + 2 * vl, v, vl);
            __riscv_vse16_v_u16m8(dst + 3 * vl, v, vl);
            dst += 4 * vl;
            n -= 4 * vl;
        }
    }
    while (n > 0) {
        const size_t      vl = __riscv_vsetvl_e16m8(n);
        const vuint16m8_t v  = __riscv_vmv_v_x_u16m8(val, vl);
        __riscv_vse16_v_u16m8(dst, v, vl);
        dst += vl;
        n -= vl;
    }
}

// 4-way unrolled RVV vse32m8 fill for int32_t (4096 B/iter at VLEN 1024).
void rvv_fill_i32(int32_t * dst, int32_t val, int64_t count) {
    size_t n = static_cast<size_t>(count);
    if (n >= 1024) {
        const size_t     vl = __riscv_vsetvl_e32m8(256);
        const vint32m8_t v  = __riscv_vmv_v_x_i32m8(val, vl);
        while (n >= 4 * vl) {
            __riscv_vse32_v_i32m8(dst, v, vl);
            __riscv_vse32_v_i32m8(dst + vl, v, vl);
            __riscv_vse32_v_i32m8(dst + 2 * vl, v, vl);
            __riscv_vse32_v_i32m8(dst + 3 * vl, v, vl);
            dst += 4 * vl;
            n -= 4 * vl;
        }
    }
    while (n > 0) {
        const size_t     vl = __riscv_vsetvl_e32m8(n);
        const vint32m8_t v  = __riscv_vmv_v_x_i32m8(val, vl);
        __riscv_vse32_v_i32m8(dst, v, vl);
        dst += vl;
        n -= vl;
    }
}

// 4-way unrolled RVV vse32m8 fill for float (4096 B/iter at VLEN 1024).
void rvv_fill_f32(float * dst, float val, int64_t count) {
    size_t n = static_cast<size_t>(count);
    if (n >= 1024) {
        const size_t       vl = __riscv_vsetvl_e32m8(256);
        const vfloat32m8_t v  = __riscv_vfmv_v_f_f32m8(val, vl);
        while (n >= 4 * vl) {
            __riscv_vse32_v_f32m8(dst, v, vl);
            __riscv_vse32_v_f32m8(dst + vl, v, vl);
            __riscv_vse32_v_f32m8(dst + 2 * vl, v, vl);
            __riscv_vse32_v_f32m8(dst + 3 * vl, v, vl);
            dst += 4 * vl;
            n -= 4 * vl;
        }
    }
    while (n > 0) {
        const size_t       vl = __riscv_vsetvl_e32m8(n);
        const vfloat32m8_t v  = __riscv_vfmv_v_f_f32m8(val, vl);
        __riscv_vse32_v_f32m8(dst, v, vl);
        dst += vl;
        n -= vl;
    }
}

#endif  // defined(GGML_FLAGOS_SPACEMIT_RVV)

inline void fast_copy_bytes(void * dst, const void * src, size_t n_bytes) {
    if (n_bytes == 0) {
        return;
    }
#if defined(GGML_FLAGOS_SPACEMIT_RVV)
    if (use_rvv_vlen1024()) {
        spacemit_ime::copy(dst, src, n_bytes);
        return;
    }
#endif
    std::memcpy(dst, src, n_bytes);
}

inline void fast_zero_bytes(void * dst, size_t n_bytes) {
    if (n_bytes == 0) {
        return;
    }
#if defined(GGML_FLAGOS_SPACEMIT_RVV)
    if (use_rvv_vlen1024()) {
        rvv_zero_bytes(dst, n_bytes);
        return;
    }
#endif
    std::memset(dst, 0, n_bytes);
}

inline void store_top_k_elem(char * dst_row, ggml_type type, int64_t pos, int32_t c, bool keep) {
    if (type == GGML_TYPE_I32) {
        reinterpret_cast<int32_t *>(dst_row)[pos] = c;
    } else if (type == GGML_TYPE_F16) {
        reinterpret_cast<ggml_fp16_t *>(dst_row)[pos] = keep ? k_f16_zero : k_f16_neg_inf;
    } else {
        reinterpret_cast<float *>(dst_row)[pos] = keep ? 0.0f : -INFINITY;
    }
}

void fill_top_k_tail(char * dst_row, ggml_type type, int64_t offset, int64_t count) {
    if (count <= 0) {
        return;
    }
#if defined(GGML_FLAGOS_SPACEMIT_RVV)
    if (use_rvv_vlen1024()) {
        if (type == GGML_TYPE_I32) {
            rvv_fill_i32(reinterpret_cast<int32_t *>(dst_row) + offset, -1, count);
            return;
        }
        if (type == GGML_TYPE_F16) {
            rvv_fill_u16(reinterpret_cast<uint16_t *>(dst_row) + offset, k_f16_neg_inf, count);
            return;
        }
        rvv_fill_f32(reinterpret_cast<float *>(dst_row) + offset, -INFINITY, count);
        return;
    }
#endif
    if (type == GGML_TYPE_I32) {
        auto * p = reinterpret_cast<int32_t *>(dst_row) + offset;
        for (int64_t i = 0; i < count; ++i) {
            p[i] = -1;
        }
    } else if (type == GGML_TYPE_F16) {
        auto * p = reinterpret_cast<ggml_fp16_t *>(dst_row) + offset;
        for (int64_t i = 0; i < count; ++i) {
            p[i] = k_f16_neg_inf;
        }
    } else {
        auto * p = reinterpret_cast<float *>(dst_row) + offset;
        for (int64_t i = 0; i < count; ++i) {
            p[i] = -INFINITY;
        }
    }
}

bool kernel_top_k_rows_grouped(spacemit_tile * tile, ggml_tensor * dst) {
    const ggml_tensor * top_k  = dst->src[0];
    const ggml_tensor * score  = dst->src[1];
    const ggml_tensor * blocks = dst->src[2];
    const ggml_tensor * extra  = dst->src[3];

    const int64_t n_kv    = ggml_get_op_params_i32(dst, GGML_INTERNAL_OP_PARAMS + 0);
    const int64_t n_group = ggml_get_op_params_i32(dst, GGML_INTERNAL_OP_PARAMS + 1);
    const int64_t n_res   = dst->ne[0];
    const int64_t n_top   = top_k->ne[0];
    const int64_t ne1     = top_k->ne[1];
    const int64_t ne2     = top_k->ne[2];
    const int64_t ne3     = top_k->ne[3];
    const int64_t n_grp1  = (ne1 + n_group - 1) / n_group;
    const int64_t n_blk   = blocks != nullptr ? blocks->ne[0] : 1;
    const int64_t n_pick  = blocks != nullptr ? blocks->ne[1] : (score != nullptr ? score->ne[0] : n_kv);
    const int64_t n_extra = extra != nullptr ? extra->ne[0] : 0;
    const bool    is_list = dst->type == GGML_TYPE_I32;

    const int64_t n_groups = n_grp1 * ne2 * ne3;
    int64_t       ig_begin = 0;
    int64_t       ig_end   = 0;
    tile_range(n_groups, *tile, ig_begin, ig_end);
    if (static_cast<int64_t>(tile->ith) >= n_groups || ig_begin >= ig_end) {
        return true;
    }

    const size_t per_tile = GGML_PAD(static_cast<size_t>(std::max<int64_t>(0, n_pick)) * sizeof(uint32_t), 64);
    uint32_t *   rows_of  = nullptr;
    const bool   tcm_ok   = tile->tcm != nullptr && reinterpret_cast<uintptr_t>(tile->tcm) % 64 == 0;
    bool         rows_in_tcm = false;
    if (per_tile > 0) {
        if (tcm_ok && tile->tcm_size >= per_tile) {
            rows_of     = static_cast<uint32_t *>(tile->tcm);
            rows_in_tcm = true;
        } else {
            if (tile->workspace == nullptr) {
                return false;
            }
            rows_of = reinterpret_cast<uint32_t *>(static_cast<char *>(tile->workspace) +
                                                   static_cast<size_t>(tile->ith) * per_tile);
        }
    }

    // Stage emitted keep-masks (or clamped I32 cell indices) sequentially in TCM (else 4 KiB stack chunk)
    // and flush one output row j at a time with wide sequential stores to avoid 8-way cache-set thrashing
    // across rows spaced 36 KiB apart (n_res = 18432 F16 = 9 * 4096 B).
    alignas(64) uint32_t stack_live[1024];
    uint32_t *           live_buf = stack_live;
    int64_t              live_cap = 1024;
    if (tcm_ok) {
        const size_t used = rows_in_tcm ? per_tile : 0;
        if (tile->tcm_size > used + 4096) {
            const size_t avail_u32 = (tile->tcm_size - used) / sizeof(uint32_t);
            live_buf               = reinterpret_cast<uint32_t *>(static_cast<char *>(tile->tcm) + used);
            live_cap = static_cast<int64_t>(std::min<size_t>(avail_u32, static_cast<size_t>(std::max<int64_t>(1, n_res))));
            if (live_cap < 4 && avail_u32 >= 4) {
                live_cap = 4;
            }
        }
    }

#if defined(GGML_FLAGOS_SPACEMIT_RVV)
    const bool use_rvv = use_rvv_vlen1024();
#endif
    const bool tk_contig    = top_k->nb[0] == sizeof(int32_t);
    const bool score_contig = score == nullptr || score->nb[0] == sizeof(float);
    const bool blk_contig_4 =
        blocks != nullptr && n_blk == 4 && blocks->nb[0] == sizeof(int32_t) && n_kv <= INT32_MAX;
    const uint32_t n_kv_u32   = n_kv <= INT32_MAX ? static_cast<uint32_t>(n_kv) : 0u;
    const uint32_t n_pick_u32 = n_pick <= INT32_MAX ? static_cast<uint32_t>(n_pick) : 0u;

    for (int64_t ig = ig_begin; ig < ig_end; ++ig) {
        const int64_t g  = ig % n_grp1;
        const int64_t i2 = (ig / n_grp1) % ne2;
        const int64_t i3 = ig / (n_grp1 * ne2);

        if (n_pick > 0) {
#if defined(GGML_FLAGOS_SPACEMIT_RVV)
            if (use_rvv) {
                rvv_zero_bytes(rows_of, static_cast<size_t>(n_pick) * sizeof(uint32_t));
            } else {
                std::memset(rows_of, 0, static_cast<size_t>(n_pick) * sizeof(uint32_t));
            }
#else
            std::memset(rows_of, 0, static_cast<size_t>(n_pick) * sizeof(uint32_t));
#endif
        }

        for (int64_t j = 0; j < n_group && g * n_group + j < ne1; ++j) {
            const int64_t i1        = g * n_group + j;
            const char *  top_k_row = static_cast<const char *>(top_k->data) +
                                      i1 * static_cast<int64_t>(top_k->nb[1]) +
                                      i2 * static_cast<int64_t>(top_k->nb[2]) +
                                      i3 * static_cast<int64_t>(top_k->nb[3]);
            const char *  score_row = score != nullptr
                                          ? static_cast<const char *>(score->data) +
                                                i1 * static_cast<int64_t>(score->nb[1]) +
                                                i2 * static_cast<int64_t>(score->nb[2]) +
                                                i3 * static_cast<int64_t>(score->nb[3])
                                          : nullptr;
            const uint32_t bit = 1u << static_cast<uint32_t>(j);
            if (tk_contig && score_contig && n_pick <= (INT32_MAX >> 2)) {
                const auto * tk_ptr = reinterpret_cast<const int32_t *>(top_k_row);
                const auto * sc_ptr = score_row != nullptr ? reinterpret_cast<const float *>(score_row) : nullptr;
#if defined(GGML_FLAGOS_SPACEMIT_RVV)
                if (use_rvv && sc_ptr != nullptr) {
                    int64_t k = 0;
                    while (k < n_top) {
                        const size_t       vl   = __riscv_vsetvl_e32m4(static_cast<size_t>(n_top - k));
                        const vuint32m4_t  pu   = __riscv_vreinterpret_v_i32m4_u32m4(__riscv_vle32_v_i32m4(tk_ptr + k, vl));
                        const vbool8_t     in   = __riscv_vmsltu_vx_u32m4_b8(pu, n_pick_u32, vl);
                        const vfloat32m4_t sv   = __riscv_vluxei32_v_f32m4_m(in, sc_ptr, __riscv_vsll_vx_u32m4(pu, 2, vl), vl);
                        const vbool8_t     ok   = __riscv_vmand_mm_b8(in, __riscv_vmfgt_vf_f32m4_b8_m(in, sv, -INFINITY, vl), vl);
                        if (__riscv_vfirst_m_b8(ok, vl) >= 0) {
                            uint64_t words[2] = { 0, 0 };
                            __riscv_vsm_v_b8(reinterpret_cast<uint8_t *>(words), ok, vl);
                            const size_t n_words = (vl + 63) / 64;
                            for (size_t wi = 0; wi < n_words; ++wi) {
                                uint64_t     w        = words[wi];
                                const size_t rem_bits = vl - wi * 64;
                                if (rem_bits < 64) {
                                    w &= (uint64_t(1) << rem_bits) - 1;
                                }
                                while (w != 0) {
                                    const int b = __builtin_ctzll(w);
                                    w &= w - 1;
                                    rows_of[tk_ptr[k + static_cast<int64_t>(wi * 64 + static_cast<size_t>(b))]] |= bit;
                                }
                            }
                        }
                        k += static_cast<int64_t>(vl);
                    }
                    continue;
                }
#endif
                if (sc_ptr != nullptr) {
                    for (int64_t k = 0; k < n_top; ++k) {
                        const int32_t p = tk_ptr[k];
                        if (static_cast<uint32_t>(p) < n_pick_u32 && sc_ptr[p] > -INFINITY) {
                            rows_of[p] |= bit;
                        }
                    }
                } else {
                    for (int64_t k = 0; k < n_top; ++k) {
                        const int32_t p = tk_ptr[k];
                        if (static_cast<uint32_t>(p) < n_pick_u32) {
                            rows_of[p] |= bit;
                        }
                    }
                }
                continue;
            }
            for (int64_t k = 0; k < n_top; ++k) {
                int32_t p = 0;
                std::memcpy(&p, top_k_row + k * static_cast<int64_t>(top_k->nb[0]), sizeof(int32_t));
                if (p < 0 || p >= n_pick) {
                    continue;
                }
                if (score_row != nullptr) {
                    float s = 0.0f;
                    std::memcpy(&s, score_row + static_cast<int64_t>(p) * static_cast<int64_t>(score->nb[0]),
                                sizeof(float));
                    if (!(s > -INFINITY)) {
                        continue;
                    }
                }
                rows_of[p] |= bit;
            }
        }

        char * dst_rows[32];
        if (is_list) {
            dst_rows[0] = static_cast<char *>(dst->data) +
                          g * static_cast<int64_t>(dst->nb[1]) +
                          i2 * static_cast<int64_t>(dst->nb[2]) +
                          i3 * static_cast<int64_t>(dst->nb[3]);
        } else {
            for (int64_t j = 0; j < n_group; ++j) {
                dst_rows[j] = static_cast<char *>(dst->data) +
                              (g * n_group + j) * static_cast<int64_t>(dst->nb[1]) +
                              i2 * static_cast<int64_t>(dst->nb[2]) +
                              i3 * static_cast<int64_t>(dst->nb[3]);
            }
        }

        int64_t flush_base = 0;
        int64_t live_n     = 0;
        int64_t e          = 0;

        auto flush_live = [&](bool is_final) {
            const int64_t tail_off = flush_base + live_n;
            const int64_t tail_len = is_final && tail_off < n_res ? (n_res - tail_off) : 0;
            if (is_list) {
                if (live_n > 0) {
                    fast_copy_bytes(dst_rows[0] + static_cast<size_t>(flush_base) * sizeof(int32_t), live_buf,
                                    static_cast<size_t>(live_n) * sizeof(int32_t));
                }
                if (tail_len > 0) {
                    fill_top_k_tail(dst_rows[0], GGML_TYPE_I32, tail_off, tail_len);
                }
            } else if (dst->type == GGML_TYPE_F16) {
                for (int64_t j = 0; j < n_group; ++j) {
                    auto *         out_row = reinterpret_cast<uint16_t *>(dst_rows[j]) + flush_base;
                    const uint32_t bit     = 1u << static_cast<uint32_t>(j);
                    if (live_n > 0) {
#if defined(GGML_FLAGOS_SPACEMIT_RVV)
                        if (use_rvv) {
                            const size_t      vl0  = __riscv_vsetvl_e16m4(static_cast<size_t>(live_n));
                            const vuint16m4_t vneg = __riscv_vmv_v_x_u16m4(k_f16_neg_inf, vl0);
                            int64_t           pos  = 0;
                            while (pos < live_n) {
                                const size_t      vl   = __riscv_vsetvl_e32m8(static_cast<size_t>(live_n - pos));
                                const vuint32m8_t mv   = __riscv_vle32_v_u32m8(live_buf + pos, vl);
                                const vbool4_t    keep = __riscv_vmsne_vx_u32m8_b4(__riscv_vand_vx_u32m8(mv, bit, vl), 0u, vl);
                                const vuint16m4_t ov   = __riscv_vmerge_vxm_u16m4(vneg, k_f16_zero, keep, vl);
                                __riscv_vse16_v_u16m4(out_row + pos, ov, vl);
                                pos += static_cast<int64_t>(vl);
                            }
                        } else
#endif
                        {
                            for (int64_t pos = 0; pos < live_n; ++pos) {
                                out_row[pos] = (live_buf[pos] & bit) != 0u ? k_f16_zero : k_f16_neg_inf;
                            }
                        }
                    }
                    if (tail_len > 0) {
                        fill_top_k_tail(dst_rows[j], GGML_TYPE_F16, tail_off, tail_len);
                    }
                }
            } else {
                for (int64_t j = 0; j < n_group; ++j) {
                    auto *         out_row = reinterpret_cast<float *>(dst_rows[j]) + flush_base;
                    const uint32_t bit     = 1u << static_cast<uint32_t>(j);
                    if (live_n > 0) {
#if defined(GGML_FLAGOS_SPACEMIT_RVV)
                        if (use_rvv) {
                            const size_t       vl0  = __riscv_vsetvl_e32m8(static_cast<size_t>(live_n));
                            const vfloat32m8_t vneg = __riscv_vfmv_v_f_f32m8(-INFINITY, vl0);
                            int64_t            pos  = 0;
                            while (pos < live_n) {
                                const size_t       vl   = __riscv_vsetvl_e32m8(static_cast<size_t>(live_n - pos));
                                const vuint32m8_t  mv   = __riscv_vle32_v_u32m8(live_buf + pos, vl);
                                const vbool4_t     keep = __riscv_vmsne_vx_u32m8_b4(__riscv_vand_vx_u32m8(mv, bit, vl), 0u, vl);
                                const vfloat32m8_t ov   = __riscv_vfmerge_vfm_f32m8(vneg, 0.0f, keep, vl);
                                __riscv_vse32_v_f32m8(out_row + pos, ov, vl);
                                pos += static_cast<int64_t>(vl);
                            }
                        } else
#endif
                        {
                            for (int64_t pos = 0; pos < live_n; ++pos) {
                                out_row[pos] = (live_buf[pos] & bit) != 0u ? 0.0f : -INFINITY;
                            }
                        }
                    }
                    if (tail_len > 0) {
                        fill_top_k_tail(dst_rows[j], GGML_TYPE_F32, tail_off, tail_len);
                    }
                }
            }
            flush_base += live_n;
            live_n = 0;
        };

        auto emit = [&](int32_t c, uint32_t rows) {
            if (e >= n_res) {
                ++e;
                return;
            }
            ++e;
            const bool valid = c >= 0 && c < n_kv;
            live_buf[live_n++] = is_list ? static_cast<uint32_t>(valid ? c : -1) : (valid ? rows : 0u);
            if (live_n == live_cap) {
                flush_live(false);
            }
        };

        auto emit_pick = [&](int64_t p, uint32_t mask) {
            if (blk_contig_4 && e + 4 <= n_res) {
                if (live_n + 4 > live_cap) {
                    flush_live(false);
                }
                const char * blk_row =
                    static_cast<const char *>(blocks->data) + p * static_cast<int64_t>(blocks->nb[1]);
                int32_t c[4];
                std::memcpy(c, blk_row, sizeof(c));
                const bool v0 = static_cast<uint32_t>(c[0]) < n_kv_u32;
                const bool v1 = static_cast<uint32_t>(c[1]) < n_kv_u32;
                const bool v2 = static_cast<uint32_t>(c[2]) < n_kv_u32;
                const bool v3 = static_cast<uint32_t>(c[3]) < n_kv_u32;
                if (is_list) {
                    live_buf[live_n + 0] = static_cast<uint32_t>(v0 ? c[0] : -1);
                    live_buf[live_n + 1] = static_cast<uint32_t>(v1 ? c[1] : -1);
                    live_buf[live_n + 2] = static_cast<uint32_t>(v2 ? c[2] : -1);
                    live_buf[live_n + 3] = static_cast<uint32_t>(v3 ? c[3] : -1);
                } else {
                    live_buf[live_n + 0] = v0 ? mask : 0u;
                    live_buf[live_n + 1] = v1 ? mask : 0u;
                    live_buf[live_n + 2] = v2 ? mask : 0u;
                    live_buf[live_n + 3] = v3 ? mask : 0u;
                }
                live_n += 4;
                e += 4;
                if (live_n == live_cap) {
                    flush_live(false);
                }
                return;
            }
            if (blocks != nullptr) {
                const char * blk_row =
                    static_cast<const char *>(blocks->data) + p * static_cast<int64_t>(blocks->nb[1]);
                for (int64_t i = 0; i < n_blk; ++i) {
                    int32_t c = -1;
                    std::memcpy(&c, blk_row + i * static_cast<int64_t>(blocks->nb[0]), sizeof(int32_t));
                    emit(c, mask);
                }
            } else {
                emit(static_cast<int32_t>(p), mask);
            }
        };

#if defined(GGML_FLAGOS_SPACEMIT_RVV)
        if (use_rvv) {
            int64_t p = 0;
            while (p < n_pick) {
                const size_t      vl = __riscv_vsetvl_e32m4(static_cast<size_t>(n_pick - p));
                const vuint32m4_t v  = __riscv_vle32_v_u32m4(rows_of + p, vl);
                const vbool8_t    nz = __riscv_vmsne_vx_u32m4_b8(v, 0u, vl);
                if (__riscv_vfirst_m_b8(nz, vl) >= 0) {
                    // VLMAX(e32m4) == 128 at VLEN 1024, so nz fits in two uint64_t words (16 bytes).
                    uint64_t words[2] = { 0, 0 };
                    __riscv_vsm_v_b8(reinterpret_cast<uint8_t *>(words), nz, vl);
                    const size_t n_words = (vl + 63) / 64;
                    for (size_t wi = 0; wi < n_words; ++wi) {
                        uint64_t     w        = words[wi];
                        const size_t rem_bits = vl - wi * 64;
                        if (rem_bits < 64) {
                            w &= (uint64_t(1) << rem_bits) - 1;
                        }
                        while (w != 0) {
                            const int     bit = __builtin_ctzll(w);
                            w &= w - 1;
                            const int64_t idx = p + static_cast<int64_t>(wi * 64 + static_cast<size_t>(bit));
                            emit_pick(idx, rows_of[idx]);
                        }
                    }
                }
                p += static_cast<int64_t>(vl);
            }
        } else {
            for (int64_t p = 0; p < n_pick; ++p) {
                if (rows_of[p] != 0u) {
                    emit_pick(p, rows_of[p]);
                }
            }
        }
#else
        for (int64_t p = 0; p < n_pick; ++p) {
            if (rows_of[p] != 0u) {
                emit_pick(p, rows_of[p]);
            }
        }
#endif

        for (int64_t j = 0; j < n_group; ++j) {
            const int64_t i1        = g * n_group + j;
            const char *  extra_row = (n_extra > 0 && i1 < ne1)
                                          ? static_cast<const char *>(extra->data) +
                                                i1 * static_cast<int64_t>(extra->nb[1]) +
                                                i2 * static_cast<int64_t>(extra->nb[2]) +
                                                i3 * static_cast<int64_t>(extra->nb[3])
                                          : nullptr;
            const uint32_t bit = 1u << static_cast<uint32_t>(j);
            for (int64_t i = 0; i < n_extra; ++i) {
                int32_t c = -1;
                if (extra_row != nullptr) {
                    std::memcpy(&c, extra_row + i * static_cast<int64_t>(extra->nb[0]), sizeof(int32_t));
                }
                emit(c, bit);
            }
        }

        flush_live(true);
    }
    return true;
}

}  // namespace

spacemit_kv_rows_mode spacemit_qsa_kv_rows_mode() {
    return static_cast<spacemit_kv_rows_mode>(qsa_kv_rows_setting_from_env());
}

bool spacemit_qsa_kv_rows_enabled() {
    return spacemit_qsa_kv_rows_mode() != spacemit_kv_rows_mode::off;
}

void spacemit_qsa_read_switch() {
    (void) qsa_kv_rows_setting_from_env();
}

int64_t spacemit_kv_rows_active_len(const int32_t * rows, int64_t n_rows, int64_t n_cells) {
    if (rows == nullptr || n_rows <= 0 || n_cells <= 0) {
        return 0;
    }
#if defined(GGML_FLAGOS_SPACEMIT_RVV)
    if (use_rvv_vlen1024() && n_cells <= INT32_MAX) {
        const uint32_t limit = static_cast<uint32_t>(n_cells);
        int64_t        end   = n_rows;
        while (end > 0) {
            const size_t     vl   = __riscv_vsetvl_e32m4(static_cast<size_t>(end));
            const int64_t    base = end - static_cast<int64_t>(vl);
            const vint32m4_t v    = __riscv_vle32_v_i32m4(rows + base, vl);
            const vbool8_t   ok   = __riscv_vmsltu_vx_u32m4_b8(__riscv_vreinterpret_v_i32m4_u32m4(v), limit, vl);
            if (__riscv_vfirst_m_b8(ok, vl) >= 0) {
                const vuint32m4_t idx      = __riscv_vadd_vx_u32m4(__riscv_vid_v_u32m4(vl), 1u, vl);
                const vuint32m4_t selected = __riscv_vmerge_vvm_u32m4(__riscv_vmv_v_x_u32m4(0u, vl), idx, ok, vl);
                const vuint32m1_t last = __riscv_vredmaxu_vs_u32m4_u32m1(selected, __riscv_vmv_v_x_u32m1(0u, 1), vl);
                return base + static_cast<int64_t>(__riscv_vmv_x_s_u32m1_u32(last));
            }
            end = base;
        }
        return 0;
    }
#endif
    for (int64_t i = n_rows - 1; i >= 0; --i) {
        const int64_t r = static_cast<int64_t>(rows[i]);
        if (r >= 0 && r < n_cells) {
            return i + 1;
        }
    }
    return 0;
}

bool spacemit_pad_f32_supported(const ggml_tensor * op) {
    if (op == nullptr || op->op != GGML_OP_PAD) {
        return false;
    }
    const ggml_tensor * src0 = op->src[0];
    if (src0 == nullptr || src0->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_is_contiguous(op)) {
        return false;
    }
    if (!is_plain_storage(src0) || !is_plain_storage(op)) {
        return false;
    }
    const bool circular = ggml_get_op_params_i32(op, 8) != 0;
    if (circular && (src0->ne[0] <= 0 || src0->ne[1] <= 0 || src0->ne[2] <= 0 || src0->ne[3] <= 0)) {
        return false;
    }
    return true;
}

bool spacemit_kernel_pad_f32(spacemit_tile * tile, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];

    const int64_t ne00 = src0->ne[0];
    const int64_t ne01 = src0->ne[1];
    const int64_t ne02 = src0->ne[2];
    const int64_t ne03 = src0->ne[3];
    const int64_t nb00 = static_cast<int64_t>(src0->nb[0]);
    const int64_t nb01 = static_cast<int64_t>(src0->nb[1]);
    const int64_t nb02 = static_cast<int64_t>(src0->nb[2]);
    const int64_t nb03 = static_cast<int64_t>(src0->nb[3]);

    const int64_t ne0 = dst->ne[0];
    const int64_t ne1 = dst->ne[1];
    const int64_t ne2 = dst->ne[2];
    const int64_t ne3 = dst->ne[3];

    const int32_t lp0      = ggml_get_op_params_i32(dst, 0);
    const int32_t rp0      = ggml_get_op_params_i32(dst, 1);
    const int32_t lp1      = ggml_get_op_params_i32(dst, 2);
    const int32_t rp1      = ggml_get_op_params_i32(dst, 3);
    const int32_t lp2      = ggml_get_op_params_i32(dst, 4);
    const int32_t rp2      = ggml_get_op_params_i32(dst, 5);
    const int32_t lp3      = ggml_get_op_params_i32(dst, 6);
    const int32_t rp3      = ggml_get_op_params_i32(dst, 7);
    const bool    circular = ggml_get_op_params_i32(dst, 8) != 0;

    auto * dst_ptr = static_cast<float *>(dst->data);

    // Fast contiguous path: covers qwen4exp's ggml_pad(ctx0, q, 0, 0, pad_tokens, 0)
    // (including pad_tokens == 0 during decode) and trailing-dim zero-padding.
    if (!circular && lp0 == 0 && rp0 == 0 && lp1 == 0 && lp2 == 0 && lp3 == 0 &&
        rp1 >= 0 && rp2 >= 0 && rp3 >= 0 && ggml_is_contiguous(src0)) {
        if (rp1 == 0 && (rp2 == 0 || (ne03 == 1 && ne3 == 1))) {
            const auto *  src_ptr   = static_cast<const float *>(src0->data);
            const int64_t src_elems = ne00 * ne01 * ne02 * ne03;
            const int64_t dst_elems = ne0 * ne1 * ne2 * ne3;

            int64_t c_begin = 0;
            int64_t c_end   = 0;
            tile_range(src_elems, *tile, c_begin, c_end);
            if (c_begin < c_end) {
                fast_copy_bytes(dst_ptr + c_begin, src_ptr + c_begin,
                                static_cast<size_t>(c_end - c_begin) * sizeof(float));
            }
            if (dst_elems > src_elems) {
                int64_t z_begin = 0;
                int64_t z_end   = 0;
                tile_range(dst_elems - src_elems, *tile, z_begin, z_end);
                if (z_begin < z_end) {
                    fast_zero_bytes(dst_ptr + src_elems + z_begin,
                                    static_cast<size_t>(z_end - z_begin) * sizeof(float));
                }
            }
            return true;
        }
    }

    const int64_t nrows     = ne1 * ne2 * ne3;
    int64_t       row_begin = 0;
    int64_t       row_end   = 0;
    tile_range(nrows, *tile, row_begin, row_end);

    if (circular) {
        for (int64_t row = row_begin; row < row_end; ++row) {
            const int64_t i1 = row % ne1;
            const int64_t i2 = (row / ne1) % ne2;
            const int64_t i3 = row / (ne1 * ne2);

            float * dst_row = dst_ptr + row * ne0;

            const int64_t src_i1   = wrap_around(i1 - lp1, ne01);
            const int64_t src_i2   = wrap_around(i2 - lp2, ne02);
            const int64_t src_i3   = wrap_around(i3 - lp3, ne03);
            const char *  src_base = static_cast<const char *>(src0->data) +
                                     src_i3 * nb03 + src_i2 * nb02 + src_i1 * nb01;

            for (int64_t i0 = 0; i0 < ne0; ++i0) {
                const int64_t src_i0 = wrap_around(i0 - lp0, ne00);
                std::memcpy(&dst_row[i0], src_base + src_i0 * nb00, sizeof(float));
            }
        }
        return true;
    }

    const bool src_row_contig = nb00 == static_cast<int64_t>(sizeof(float));
    for (int64_t row = row_begin; row < row_end; ++row) {
        const int64_t i1 = row % ne1;
        const int64_t i2 = (row / ne1) % ne2;
        const int64_t i3 = row / (ne1 * ne2);

        float * dst_row = dst_ptr + row * ne0;

        const bool interior = (i1 >= lp1 && i1 < ne1 - rp1) &&
                              (i2 >= lp2 && i2 < ne2 - rp2) &&
                              (i3 >= lp3 && i3 < ne3 - rp3);
        if (!interior) {
            fast_zero_bytes(dst_row, static_cast<size_t>(ne0) * sizeof(float));
            continue;
        }

        const char * src_row = static_cast<const char *>(src0->data) +
                               (i3 - lp3) * nb03 + (i2 - lp2) * nb02 + (i1 - lp1) * nb01;

        if (src_row_contig && lp0 >= 0 && rp0 >= 0) {
            fast_zero_bytes(dst_row, static_cast<size_t>(lp0) * sizeof(float));
            fast_copy_bytes(dst_row + lp0, src_row, static_cast<size_t>(ne00) * sizeof(float));
            fast_zero_bytes(dst_row + lp0 + ne00, static_cast<size_t>(rp0) * sizeof(float));
        } else {
            for (int64_t i0 = 0; i0 < ne0; ++i0) {
                if (i0 >= lp0 && i0 < ne0 - rp0) {
                    std::memcpy(&dst_row[i0], src_row + (i0 - lp0) * nb00, sizeof(float));
                } else {
                    dst_row[i0] = 0.0f;
                }
            }
        }
    }
    return true;
}

bool spacemit_top_k_rows_supported(const ggml_tensor * op) {
    if (op == nullptr || !spacemit_qsa_kv_rows_enabled()) {
        return false;
    }
    const char * id = ggml_internal_op_id(op);
    if (id == nullptr || std::strcmp(id, "ggml_internal_top_k_rows") != 0) {
        return false;
    }
    const ggml_tensor * top_k  = op->src[0];
    const ggml_tensor * score  = op->src[1];
    const ggml_tensor * blocks = op->src[2];
    const ggml_tensor * extra  = op->src[3];
    if (top_k == nullptr || top_k->type != GGML_TYPE_I32) {
        return false;
    }
    if (score != nullptr && score->type != GGML_TYPE_F32) {
        return false;
    }
    if (blocks != nullptr && blocks->type != GGML_TYPE_I32) {
        return false;
    }
    if (extra != nullptr && extra->type != GGML_TYPE_I32) {
        return false;
    }
    if (op->type != GGML_TYPE_I32 && op->type != GGML_TYPE_F16 && op->type != GGML_TYPE_F32) {
        return false;
    }
    if (op->nb[0] != ggml_type_size(op->type)) {
        return false;
    }
    if (!is_plain_storage(op) || !is_plain_storage(top_k)) {
        return false;
    }
    if ((score != nullptr && !is_plain_storage(score)) ||
        (blocks != nullptr && !is_plain_storage(blocks)) ||
        (extra != nullptr && !is_plain_storage(extra))) {
        return false;
    }

    const int64_t n_kv    = ggml_get_op_params_i32(op, GGML_INTERNAL_OP_PARAMS + 0);
    const int64_t n_group = ggml_get_op_params_i32(op, GGML_INTERNAL_OP_PARAMS + 1);
    if (n_kv < 0 || n_group < 1 || n_group > 32) {
        return false;
    }

    const int64_t n_blk   = blocks != nullptr ? blocks->ne[0] : 1;
    const int64_t n_pick  = blocks != nullptr ? blocks->ne[1] : (score != nullptr ? score->ne[0] : n_kv);
    const int64_t n_extra = extra != nullptr ? extra->ne[0] : 0;
    if (n_blk < 1 || n_pick < 0) {
        return false;
    }

    if (op->ne[2] != top_k->ne[2] || op->ne[3] != top_k->ne[3]) {
        return false;
    }
    if (n_group == 1) {
        if (op->ne[1] != top_k->ne[1]) {
            return false;
        }
        if (op->ne[0] < top_k->ne[0] * n_blk + n_extra) {
            return false;
        }
    } else {
        const int64_t n_grp1  = (top_k->ne[1] + n_group - 1) / n_group;
        const bool    is_list = op->type == GGML_TYPE_I32;
        if (op->ne[1] != (is_list ? n_grp1 : n_grp1 * n_group)) {
            return false;
        }
        if (op->ne[0] < n_group * n_extra) {
            return false;
        }
    }
    return true;
}

size_t spacemit_top_k_rows_workspace(const ggml_tensor * node, uint32_t n_tiles) {
    const ggml_tensor * top_k  = node->src[0];
    const ggml_tensor * score  = node->src[1];
    const ggml_tensor * blocks = node->src[2];

    const int64_t n_kv    = ggml_get_op_params_i32(node, GGML_INTERNAL_OP_PARAMS + 0);
    const int64_t n_group = ggml_get_op_params_i32(node, GGML_INTERNAL_OP_PARAMS + 1);

    int64_t n_work   = 0;
    size_t  per_tile = 0;
    if (n_group == 1) {
        n_work   = ggml_nrows(node);
        per_tile = GGML_PAD(static_cast<size_t>(std::max<int64_t>(0, top_k->ne[0])) * sizeof(int32_t), 64);
    } else {
        const int64_t n_pick = blocks != nullptr ? blocks->ne[1] : (score != nullptr ? score->ne[0] : n_kv);
        const int64_t n_grp1 = (top_k->ne[1] + n_group - 1) / n_group;
        n_work               = n_grp1 * top_k->ne[2] * top_k->ne[3];
        per_tile             = GGML_PAD(static_cast<size_t>(std::max<int64_t>(0, n_pick)) * sizeof(uint32_t), 64);
    }
    return std::min<size_t>(std::max<uint32_t>(1, n_tiles), static_cast<size_t>(std::max<int64_t>(1, n_work))) *
           per_tile;
}

bool spacemit_kernel_top_k_rows(spacemit_tile * tile, ggml_tensor * dst) {
    if (ggml_get_op_params_i32(dst, GGML_INTERNAL_OP_PARAMS + 1) > 1) {
        return kernel_top_k_rows_grouped(tile, dst);
    }

    const ggml_tensor * top_k  = dst->src[0];
    const ggml_tensor * score  = dst->src[1];
    const ggml_tensor * blocks = dst->src[2];
    const ggml_tensor * extra  = dst->src[3];

    const int64_t n_kv    = ggml_get_op_params_i32(dst, GGML_INTERNAL_OP_PARAMS + 0);
    const int64_t n_res   = dst->ne[0];
    const int64_t ne1     = dst->ne[1];
    const int64_t ne2     = dst->ne[2];
    const int64_t n_rows  = ggml_nrows(dst);
    const int64_t n_top   = top_k->ne[0];
    const int64_t n_blk   = blocks != nullptr ? blocks->ne[0] : 1;
    const int64_t n_pick  = blocks != nullptr ? blocks->ne[1] : (score != nullptr ? score->ne[0] : n_kv);
    const int64_t n_extra = extra != nullptr ? extra->ne[0] : 0;

    int64_t ir_begin = 0;
    int64_t ir_end   = 0;
    tile_range(n_rows, *tile, ir_begin, ir_end);
    if (static_cast<int64_t>(tile->ith) >= n_rows || ir_begin >= ir_end) {
        return true;
    }

    const size_t per_tile = GGML_PAD(static_cast<size_t>(std::max<int64_t>(0, n_top)) * sizeof(int32_t), 64);
    const bool   tcm_ok   = tile->tcm != nullptr && reinterpret_cast<uintptr_t>(tile->tcm) % 64 == 0;
#if defined(GGML_FLAGOS_SPACEMIT_RVV)
    const bool use_rvv = use_rvv_vlen1024();
#endif
    const size_t elem_size = ggml_type_size(dst->type);
    const bool   tk_contig = top_k->nb[0] == sizeof(int32_t);
    const bool   sc_contig = score == nullptr || score->nb[0] == sizeof(float);
    const bool   blk_contig_4 =
        blocks != nullptr && n_blk == 4 && blocks->nb[0] == sizeof(int32_t) && n_kv <= INT32_MAX;
    const uint32_t n_kv_u32 = n_kv <= INT32_MAX ? static_cast<uint32_t>(n_kv) : 0u;

    // Bit-exact counting sort for n_group == 1 when n_top and n_pick fit in uint16_t counts,
    // replacing branchy scalar std::sort on the single A100 core during decode.
    alignas(64) uint16_t stack_cnt[2048];
    uint16_t *           cnt           = nullptr;
    size_t               cnt_bytes_tcm = 0;
    if (n_top > 32 && n_top <= 65535 && n_pick > 0 && n_pick <= 65536) {
        const size_t need = GGML_PAD(static_cast<size_t>(n_pick) * sizeof(uint16_t), 64);
        if (tcm_ok && tile->tcm_size >= need) {
            cnt           = static_cast<uint16_t *>(tile->tcm);
            cnt_bytes_tcm = need;
        } else if (n_pick <= 2048) {
            cnt = stack_cnt;
        }
    }

    char * stage_out = nullptr;
    if (cnt != nullptr && tcm_ok && n_res > 0) {
        const size_t out_bytes = GGML_PAD(static_cast<size_t>(n_res) * elem_size, 64);
        if (tile->tcm_size >= cnt_bytes_tcm + out_bytes) {
            stage_out = static_cast<char *>(tile->tcm) + cnt_bytes_tcm;
        }
    }

    int32_t * picks = nullptr;
    if (cnt == nullptr && per_tile > 0) {
        if (tcm_ok && tile->tcm_size >= per_tile) {
            picks = static_cast<int32_t *>(tile->tcm);
        } else {
            if (tile->workspace == nullptr) {
                return false;
            }
            picks = reinterpret_cast<int32_t *>(static_cast<char *>(tile->workspace) +
                                                static_cast<size_t>(tile->ith) * per_tile);
        }
    }

    for (int64_t ir = ir_begin; ir < ir_end; ++ir) {
        const int64_t i1 = ir % ne1;
        const int64_t i2 = (ir / ne1) % ne2;
        const int64_t i3 = ir / (ne1 * ne2);

        char * dst_row = static_cast<char *>(dst->data) +
                         i1 * static_cast<int64_t>(dst->nb[1]) +
                         i2 * static_cast<int64_t>(dst->nb[2]) +
                         i3 * static_cast<int64_t>(dst->nb[3]);

        const char * top_k_row = static_cast<const char *>(top_k->data) +
                                 i1 * static_cast<int64_t>(top_k->nb[1]) +
                                 i2 * static_cast<int64_t>(top_k->nb[2]) +
                                 i3 * static_cast<int64_t>(top_k->nb[3]);

        const char * score_row = score != nullptr
                                     ? static_cast<const char *>(score->data) +
                                           i1 * static_cast<int64_t>(score->nb[1]) +
                                           i2 * static_cast<int64_t>(score->nb[2]) +
                                           i3 * static_cast<int64_t>(score->nb[3])
                                     : nullptr;

        char *  out_row = stage_out != nullptr ? stage_out : dst_row;
        int64_t e       = 0;

        if (cnt != nullptr) {
#if defined(GGML_FLAGOS_SPACEMIT_RVV)
            if (use_rvv) {
                rvv_zero_bytes(cnt, static_cast<size_t>(n_pick) * sizeof(uint16_t));
            } else {
                std::memset(cnt, 0, static_cast<size_t>(n_pick) * sizeof(uint16_t));
            }
#else
            std::memset(cnt, 0, static_cast<size_t>(n_pick) * sizeof(uint16_t));
#endif
            int64_t n_neg = 0;
            int64_t n_hi  = 0;
            if (tk_contig) {
                const auto * tk_ptr = reinterpret_cast<const int32_t *>(top_k_row);
                for (int64_t k = 0; k < n_top; ++k) {
                    const int32_t p = tk_ptr[k];
                    if (p < 0) {
                        ++n_neg;
                    } else if (p >= n_pick) {
                        ++n_hi;
                    } else {
                        ++cnt[p];
                    }
                }
            } else {
                for (int64_t k = 0; k < n_top; ++k) {
                    int32_t p = 0;
                    std::memcpy(&p, top_k_row + k * static_cast<int64_t>(top_k->nb[0]), sizeof(int32_t));
                    if (p < 0) {
                        ++n_neg;
                    } else if (p >= n_pick) {
                        ++n_hi;
                    } else {
                        ++cnt[p];
                    }
                }
            }

            auto emit_dead = [&](int64_t dead) {
                if (dead <= 0) {
                    return;
                }
                if (dead <= 16) {
                    for (int64_t i = 0; i < dead; ++i) {
                        store_top_k_elem(out_row, dst->type, e++, -1, false);
                    }
                } else {
                    fill_top_k_tail(out_row, dst->type, e, dead);
                    e += dead;
                }
            };

            auto emit_sorted_pick = [&](int64_t p, uint32_t mult) {
                bool live = true;
                if (score_row != nullptr) {
                    float s = 0.0f;
                    if (sc_contig) {
                        s = reinterpret_cast<const float *>(score_row)[p];
                    } else {
                        std::memcpy(&s, score_row + p * static_cast<int64_t>(score->nb[0]), sizeof(float));
                    }
                    live = s > -INFINITY;
                }
                if (!live) {
                    emit_dead(static_cast<int64_t>(mult) * n_blk);
                    return;
                }
                if (blk_contig_4) {
                    const char * blk_row =
                        static_cast<const char *>(blocks->data) + p * static_cast<int64_t>(blocks->nb[1]);
                    int32_t c[4];
                    std::memcpy(c, blk_row, sizeof(c));
                    const bool v0 = static_cast<uint32_t>(c[0]) < n_kv_u32;
                    const bool v1 = static_cast<uint32_t>(c[1]) < n_kv_u32;
                    const bool v2 = static_cast<uint32_t>(c[2]) < n_kv_u32;
                    const bool v3 = static_cast<uint32_t>(c[3]) < n_kv_u32;
                    if (dst->type == GGML_TYPE_I32) {
                        if (!v0) {
                            c[0] = -1;
                        }
                        if (!v1) {
                            c[1] = -1;
                        }
                        if (!v2) {
                            c[2] = -1;
                        }
                        if (!v3) {
                            c[3] = -1;
                        }
                        for (uint32_t m = 0; m < mult; ++m) {
                            std::memcpy(out_row + static_cast<size_t>(e) * sizeof(int32_t), c, sizeof(c));
                            e += 4;
                        }
                    } else if (dst->type == GGML_TYPE_F16) {
                        uint16_t h[4] = { v0 ? k_f16_zero : k_f16_neg_inf, v1 ? k_f16_zero : k_f16_neg_inf,
                                          v2 ? k_f16_zero : k_f16_neg_inf, v3 ? k_f16_zero : k_f16_neg_inf };
                        for (uint32_t m = 0; m < mult; ++m) {
                            std::memcpy(out_row + static_cast<size_t>(e) * sizeof(uint16_t), h, sizeof(h));
                            e += 4;
                        }
                    } else {
                        float f[4] = { v0 ? 0.0f : -INFINITY, v1 ? 0.0f : -INFINITY, v2 ? 0.0f : -INFINITY,
                                       v3 ? 0.0f : -INFINITY };
                        for (uint32_t m = 0; m < mult; ++m) {
                            std::memcpy(out_row + static_cast<size_t>(e) * sizeof(float), f, sizeof(f));
                            e += 4;
                        }
                    }
                    return;
                }
                if (blocks != nullptr) {
                    const char * blk_row =
                        static_cast<const char *>(blocks->data) + p * static_cast<int64_t>(blocks->nb[1]);
                    for (uint32_t m = 0; m < mult; ++m) {
                        for (int64_t i = 0; i < n_blk; ++i) {
                            int32_t c = -1;
                            std::memcpy(&c, blk_row + i * static_cast<int64_t>(blocks->nb[0]), sizeof(int32_t));
                            if (c < 0 || c >= n_kv) {
                                c = -1;
                            }
                            store_top_k_elem(out_row, dst->type, e++, c, c >= 0);
                        }
                    }
                } else {
                    const int32_t c = (p >= 0 && p < n_kv) ? static_cast<int32_t>(p) : -1;
                    for (uint32_t m = 0; m < mult; ++m) {
                        store_top_k_elem(out_row, dst->type, e++, c, c >= 0);
                    }
                }
            };

            emit_dead(n_neg * n_blk);
#if defined(GGML_FLAGOS_SPACEMIT_RVV)
            if (use_rvv) {
                int64_t p = 0;
                while (p < n_pick) {
                    const size_t      vl = __riscv_vsetvl_e16m4(static_cast<size_t>(n_pick - p));
                    const vuint16m4_t v  = __riscv_vle16_v_u16m4(cnt + p, vl);
                    const vbool4_t    nz = __riscv_vmsne_vx_u16m4_b4(v, 0u, vl);
                    if (__riscv_vfirst_m_b4(nz, vl) >= 0) {
                        // VLMAX(e16m4) == 256 at VLEN 1024, so nz fits in four uint64_t words (32 bytes).
                        uint64_t words[4] = { 0, 0, 0, 0 };
                        __riscv_vsm_v_b4(reinterpret_cast<uint8_t *>(words), nz, vl);
                        const size_t n_words = (vl + 63) / 64;
                        for (size_t wi = 0; wi < n_words; ++wi) {
                            uint64_t     w        = words[wi];
                            const size_t rem_bits = vl - wi * 64;
                            if (rem_bits < 64) {
                                w &= (uint64_t(1) << rem_bits) - 1;
                            }
                            while (w != 0) {
                                const int     b   = __builtin_ctzll(w);
                                w &= w - 1;
                                const int64_t idx = p + static_cast<int64_t>(wi * 64 + static_cast<size_t>(b));
                                emit_sorted_pick(idx, cnt[idx]);
                            }
                        }
                    }
                    p += static_cast<int64_t>(vl);
                }
            } else
#endif
            {
                for (int64_t p = 0; p < n_pick; ++p) {
                    if (cnt[p] != 0u) {
                        emit_sorted_pick(p, cnt[p]);
                    }
                }
            }
            emit_dead(n_hi * n_blk);
        } else {
            if (n_top > 0) {
                if (tk_contig) {
                    std::memcpy(picks, top_k_row, static_cast<size_t>(n_top) * sizeof(int32_t));
                } else {
                    for (int64_t k = 0; k < n_top; ++k) {
                        std::memcpy(&picks[k], top_k_row + k * static_cast<int64_t>(top_k->nb[0]), sizeof(int32_t));
                    }
                }
                if (n_top > 1) {
                    std::sort(picks, picks + n_top);
                }
            }

            for (int64_t k = 0; k < n_top; ++k) {
                const int32_t p    = picks[k];
                bool          live = p >= 0 && p < n_pick;
                if (live && score_row != nullptr) {
                    float s = 0.0f;
                    std::memcpy(&s, score_row + static_cast<int64_t>(p) * static_cast<int64_t>(score->nb[0]),
                                sizeof(float));
                    live = s > -INFINITY;
                }
                if (!live) {
                    int64_t k_end = k + 1;
                    while (k_end < n_top) {
                        const int32_t p2 = picks[k_end];
                        bool          l2 = p2 >= 0 && p2 < n_pick;
                        if (l2 && score_row != nullptr) {
                            float s2 = 0.0f;
                            std::memcpy(&s2, score_row + static_cast<int64_t>(p2) * static_cast<int64_t>(score->nb[0]),
                                        sizeof(float));
                            l2 = s2 > -INFINITY;
                        }
                        if (l2) {
                            break;
                        }
                        ++k_end;
                    }
                    const int64_t dead = (k_end - k) * n_blk;
                    if (dead <= 16) {
                        for (int64_t i = 0; i < dead; ++i) {
                            store_top_k_elem(out_row, dst->type, e++, -1, false);
                        }
                    } else {
                        fill_top_k_tail(out_row, dst->type, e, dead);
                        e += dead;
                    }
                    k = k_end - 1;
                } else if (blocks != nullptr) {
                    const char * blk_row = static_cast<const char *>(blocks->data) +
                                           static_cast<int64_t>(p) * static_cast<int64_t>(blocks->nb[1]);
                    for (int64_t i = 0; i < n_blk; ++i) {
                        int32_t c = -1;
                        std::memcpy(&c, blk_row + i * static_cast<int64_t>(blocks->nb[0]), sizeof(int32_t));
                        if (c < 0 || c >= n_kv) {
                            c = -1;
                        }
                        store_top_k_elem(out_row, dst->type, e++, c, c >= 0);
                    }
                } else {
                    const int32_t c = (p >= 0 && p < n_kv) ? p : -1;
                    store_top_k_elem(out_row, dst->type, e++, c, c >= 0);
                }
            }
        }

        if (n_extra > 0) {
            const char * extra_row = static_cast<const char *>(extra->data) +
                                     i1 * static_cast<int64_t>(extra->nb[1]) +
                                     i2 * static_cast<int64_t>(extra->nb[2]) +
                                     i3 * static_cast<int64_t>(extra->nb[3]);
            for (int64_t i = 0; i < n_extra; ++i) {
                int32_t c = -1;
                if (extra_row != nullptr) {
                    std::memcpy(&c, extra_row + i * static_cast<int64_t>(extra->nb[0]), sizeof(int32_t));
                }
                if (c < 0 || c >= n_kv) {
                    c = -1;
                }
                store_top_k_elem(out_row, dst->type, e++, c, c >= 0);
            }
        }

        if (e < n_res) {
            fill_top_k_tail(out_row, dst->type, e, n_res - e);
        }
        if (stage_out != nullptr) {
            fast_copy_bytes(dst_row, stage_out, static_cast<size_t>(n_res) * elem_size);
        }
    }
    return true;
}
