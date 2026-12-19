#include "flagos-iluvatar-weights.h"
#include "ggml-impl.h"

#include <cstdlib>
#include <cstring>
#include <string>

namespace {

constexpr size_t   ILUVATAR_SCALE_ALIGNMENT = 256;
constexpr int64_t  ILUVATAR_QUANT_GROUP     = 32;
constexpr size_t   GGML_Q4_0_BLOCK_BYTES    = 18;  // 2B fp16 d + 16B qs
constexpr size_t   GGML_Q8_0_BLOCK_BYTES    = 34;  // 2B fp16 d + 32B qs

size_t align_up_sz(size_t value, size_t align) {
    return align <= 1 ? value : ((value + align - 1) / align) * align;
}

bool repack_disabled_by_env() {
    const char * v = std::getenv("FLAGOS_ILUVATAR_REPACK");
    if (v == nullptr || v[0] == '\0' || std::strcmp(v, "1") == 0 || std::strcmp(v, "on") == 0 ||
        std::strcmp(v, "ON") == 0 || std::strcmp(v, "true") == 0) {
        return false;
    }
    if (std::strcmp(v, "0") == 0 || std::strcmp(v, "off") == 0 || std::strcmp(v, "OFF") == 0 ||
        std::strcmp(v, "false") == 0) {
        return true;
    }
    static std::string last_warned;
    if (last_warned != v) {
        last_warned = v;
        GGML_LOG_WARN("FlagOS Iluvatar: FLAGOS_ILUVATAR_REPACK=%s is not 0/off/false or 1/on/true; keeping repack enabled\n",
                      v);
    }
    return false;
}

bool is_plain_only_name(const char * name) {
    if (name == nullptr || name[0] == '\0') {
        return false;
    }
    // Keep KV/recurrent caches in plain GGML layout so GPU state updates never observe custom-repacked storage.
    // Note: tied LM heads are allocated on GPU via TENSOR_DUPLICATED still named "token_embd.weight";
    // repacking them keeps the vocab projection on GPU while CPU tok_embd stays in CPU buffers (and
    // get_tensor losslessly unpacks back to plain GGML bytes if a GPU tensor is ever read by CPU GET_ROWS).
    static constexpr const char * k_cache_prefixes[] = { "cache_k_", "cache_v_", "cache_r_", "cache_s_" };
    for (const char * prefix : k_cache_prefixes) {
        if (std::strncmp(name, prefix, std::strlen(prefix)) == 0) {
            return true;
        }
    }
    return false;
}

const ggml_tensor * resolve_storage_const(const ggml_tensor * t) {
    if (t == nullptr) {
        return nullptr;
    }
    const ggml_tensor * cur = t;
    while (cur->view_src != nullptr) {
        cur = cur->view_src;
    }
    return cur;
}

}  // namespace

iluvatar_weight_layout iluvatar_tensor_layout(const ggml_tensor * t) {
    const ggml_tensor * base = resolve_storage_const(t);
    if (base == nullptr || repack_disabled_by_env()) {
        return iluvatar_weight_layout::plain;
    }
    if (base->type != GGML_TYPE_Q4_0 && base->type != GGML_TYPE_Q8_0) {
        return iluvatar_weight_layout::plain;
    }
    if (!ggml_is_contiguous(base) || base->ne[3] != 1 || base->ne[0] < ILUVATAR_QUANT_GROUP ||
        (base->ne[0] % ILUVATAR_QUANT_GROUP) != 0 || base->ne[1] <= 0 || base->ne[2] <= 0) {
        return iluvatar_weight_layout::plain;
    }
    if (is_plain_only_name(base->name)) {
        return iluvatar_weight_layout::plain;
    }
    return base->type == GGML_TYPE_Q4_0 ? iluvatar_weight_layout::q4_0_w4a16_g32
                                        : iluvatar_weight_layout::q8_0_w8a16_g32;
}

bool iluvatar_tensor_weight_geometry(const ggml_tensor * t, iluvatar_weight_geometry * out) {
    if (out == nullptr) {
        return false;
    }
    *out = {};
    const ggml_tensor *          base   = resolve_storage_const(t);
    const iluvatar_weight_layout layout = iluvatar_tensor_layout(base);
    if (base == nullptr || layout == iluvatar_weight_layout::plain) {
        return false;
    }

    const int64_t k        = base->ne[0];
    const int64_t n        = base->ne[1];
    const int64_t e        = base->ne[2];
    const int64_t k_pack   = layout == iluvatar_weight_layout::q4_0_w4a16_g32 ? (k / 2) : k;
    const int64_t k_groups = k / ILUVATAR_QUANT_GROUP;

    const size_t w_bytes       = static_cast<size_t>(e) * static_cast<size_t>(k_pack) * static_cast<size_t>(n);
    const size_t scales_offset = align_up_sz(w_bytes, ILUVATAR_SCALE_ALIGNMENT);
    const size_t s_bytes       = static_cast<size_t>(e) * static_cast<size_t>(k_groups) * static_cast<size_t>(n) * 2u;

    out->layout        = layout;
    out->k             = k;
    out->n             = n;
    out->e             = e;
    out->k_pack        = k_pack;
    out->k_groups      = k_groups;
    out->w_bytes       = w_bytes;
    out->scales_offset = scales_offset;
    out->s_bytes       = s_bytes;
    out->alloc_bytes   = scales_offset + s_bytes;
    return true;
}

size_t iluvatar_tensor_alloc_size(const ggml_tensor * t) {
    if (t == nullptr) {
        return 0;
    }
    iluvatar_weight_geometry geom;
    if (t->view_src == nullptr && iluvatar_tensor_weight_geometry(t, &geom)) {
        return geom.alloc_bytes;
    }
    return ggml_nbytes(t);
}

bool iluvatar_weight_pack(const iluvatar_weight_geometry & geom, const void * ggml_src, void * packed_dst) {
    if (ggml_src == nullptr || packed_dst == nullptr || geom.layout == iluvatar_weight_layout::plain) {
        return false;
    }

    const auto * src_bytes = static_cast<const uint8_t *>(ggml_src);
    auto *       dst_bytes = static_cast<uint8_t *>(packed_dst);
    uint8_t *    w_dst     = dst_bytes;
    uint16_t *   s_dst     = reinterpret_cast<uint16_t *>(dst_bytes + geom.scales_offset);

    if (geom.scales_offset > geom.w_bytes) {
        std::memset(dst_bytes + geom.w_bytes, 0, geom.scales_offset - geom.w_bytes);
    }

    const size_t E = static_cast<size_t>(geom.e);
    const size_t N = static_cast<size_t>(geom.n);
    const size_t G = static_cast<size_t>(geom.k_groups);

    if (geom.layout == iluvatar_weight_layout::q4_0_w4a16_g32) {
        const size_t KP = static_cast<size_t>(geom.k_pack);  // K / 2 = G * 16
        for (size_t e = 0; e < E; ++e) {
            uint8_t *  w_e = w_dst + e * N * KP;
            uint16_t * s_e = s_dst + e * N * G;
            for (size_t n = 0; n < N; ++n) {
                const uint8_t * row_blk = src_bytes + (e * N + n) * G * GGML_Q4_0_BLOCK_BYTES;
                for (size_t g = 0; g < G; ++g) {
                    const uint8_t * blk = row_blk + g * GGML_Q4_0_BLOCK_BYTES;
                    uint16_t        d   = 0;
                    std::memcpy(&d, blk, sizeof(d));
                    // K-contiguous scales [E, N, K/32]
                    s_e[n * G + g] = d;

                    const uint8_t * qs     = blk + 2;
                    const size_t    k_base = g * 16u;
                    // GGML block_q4_0 splits each 32-weight block into lo nibbles [0..15] and hi nibbles [16..31].
                    // Repack K-contiguous [E, N, K/2] with adjacent even/odd pairs [2m, 2m+1]:
                    // viewed as little-endian int32[E, N, K/8] for w4a16_words_kernel and as
                    // uint8[E, N, K/2] (stride_bn = K/2, stride_bk = 1) for fused_moe_kernel_gptq_awq.
                    for (size_t r = 0; r < 8u; ++r) {
                        const uint8_t q0  = static_cast<uint8_t>(qs[2u * r] & 0x0Fu);
                        const uint8_t q1  = static_cast<uint8_t>(qs[2u * r + 1u] & 0x0Fu);
                        const uint8_t q16 = static_cast<uint8_t>((qs[2u * r] >> 4) & 0x0Fu);
                        const uint8_t q17 = static_cast<uint8_t>((qs[2u * r + 1u] >> 4) & 0x0Fu);
                        w_e[n * KP + k_base + r]      = static_cast<uint8_t>(q0 | (q1 << 4));
                        w_e[n * KP + k_base + 8u + r] = static_cast<uint8_t>(q16 | (q17 << 4));
                    }
                }
            }
        }
        return true;
    }

    if (geom.layout == iluvatar_weight_layout::q8_0_w8a16_g32) {
        const size_t K = static_cast<size_t>(geom.k);
        for (size_t e = 0; e < E; ++e) {
            uint8_t *  w_e = w_dst + e * K * N;
            uint16_t * s_e = s_dst + e * G * N;
            for (size_t n = 0; n < N; ++n) {
                const uint8_t * row_blk = src_bytes + (e * N + n) * G * GGML_Q8_0_BLOCK_BYTES;
                for (size_t g = 0; g < G; ++g) {
                    const uint8_t * blk = row_blk + g * GGML_Q8_0_BLOCK_BYTES;
                    uint16_t        d   = 0;
                    std::memcpy(&d, blk, sizeof(d));
                    s_e[g * N + n] = d;

                    const uint8_t * qs     = blk + 2;
                    const size_t    k_base = g * 32u;
                    // Bijective int8 [-128, 127] -> uint8 [0, 255] via XOR 0x80 (matches b_zp_num = 128).
                    for (size_t i = 0; i < 32u; ++i) {
                        w_e[(k_base + i) * N + n] = static_cast<uint8_t>(qs[i] ^ 0x80u);
                    }
                }
            }
        }
        return true;
    }

    return false;
}

bool iluvatar_weight_unpack(const iluvatar_weight_geometry & geom, const void * packed_src, void * ggml_dst) {
    if (packed_src == nullptr || ggml_dst == nullptr || geom.layout == iluvatar_weight_layout::plain) {
        return false;
    }

    const auto *     src_bytes = static_cast<const uint8_t *>(packed_src);
    auto *           dst_bytes = static_cast<uint8_t *>(ggml_dst);
    const uint8_t *  w_src     = src_bytes;
    const uint16_t * s_src     = reinterpret_cast<const uint16_t *>(src_bytes + geom.scales_offset);

    const size_t E = static_cast<size_t>(geom.e);
    const size_t N = static_cast<size_t>(geom.n);
    const size_t G = static_cast<size_t>(geom.k_groups);

    if (geom.layout == iluvatar_weight_layout::q4_0_w4a16_g32) {
        const size_t KP = static_cast<size_t>(geom.k_pack);
        for (size_t e = 0; e < E; ++e) {
            const uint8_t *  w_e = w_src + e * N * KP;
            const uint16_t * s_e = s_src + e * N * G;
            for (size_t n = 0; n < N; ++n) {
                uint8_t * row_blk = dst_bytes + (e * N + n) * G * GGML_Q4_0_BLOCK_BYTES;
                for (size_t g = 0; g < G; ++g) {
                    uint8_t *      blk = row_blk + g * GGML_Q4_0_BLOCK_BYTES;
                    const uint16_t d   = s_e[n * G + g];
                    std::memcpy(blk, &d, sizeof(d));

                    uint8_t *    qs     = blk + 2;
                    const size_t k_base = g * 16u;
                    for (size_t r = 0; r < 8u; ++r) {
                        const uint8_t lo = w_e[n * KP + k_base + r];
                        const uint8_t hi = w_e[n * KP + k_base + 8u + r];
                        qs[2u * r]      = static_cast<uint8_t>((lo & 0x0Fu) | ((hi & 0x0Fu) << 4));
                        qs[2u * r + 1u] = static_cast<uint8_t>(((lo >> 4) & 0x0Fu) | (hi & 0xF0u));
                    }
                }
            }
        }
        return true;
    }

    if (geom.layout == iluvatar_weight_layout::q8_0_w8a16_g32) {
        const size_t K = static_cast<size_t>(geom.k);
        for (size_t e = 0; e < E; ++e) {
            const uint8_t *  w_e = w_src + e * K * N;
            const uint16_t * s_e = s_src + e * G * N;
            for (size_t n = 0; n < N; ++n) {
                uint8_t * row_blk = dst_bytes + (e * N + n) * G * GGML_Q8_0_BLOCK_BYTES;
                for (size_t g = 0; g < G; ++g) {
                    uint8_t *      blk = row_blk + g * GGML_Q8_0_BLOCK_BYTES;
                    const uint16_t d   = s_e[g * N + n];
                    std::memcpy(blk, &d, sizeof(d));

                    uint8_t *    qs     = blk + 2;
                    const size_t k_base = g * 32u;
                    for (size_t i = 0; i < 32u; ++i) {
                        qs[i] = static_cast<uint8_t>(w_e[(k_base + i) * N + n] ^ 0x80u);
                    }
                }
            }
        }
        return true;
    }

    return false;
}
