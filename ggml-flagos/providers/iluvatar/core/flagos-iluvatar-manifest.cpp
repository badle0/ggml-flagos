#include "flagos-iluvatar-manifest.h"

#include <algorithm>
#include <cctype>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <sys/stat.h>

namespace {

//
// Self-contained FIPS 180-4 SHA-256
//

constexpr uint32_t k_sha256_k[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
};

inline uint32_t rotr32(uint32_t x, uint32_t n) {
    return (x >> n) | (x << (32u - n));
}

void sha256_transform(uint32_t state[8], const uint8_t block[64]) {
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
        w[i] = (static_cast<uint32_t>(block[i * 4 + 0]) << 24) | (static_cast<uint32_t>(block[i * 4 + 1]) << 16) |
               (static_cast<uint32_t>(block[i * 4 + 2]) << 8) | (static_cast<uint32_t>(block[i * 4 + 3]));
    }
    for (int i = 16; i < 64; ++i) {
        const uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
        const uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i]              = w[i - 16] + s0 + w[i - 7] + s1;
    }

    uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
    uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
    for (int i = 0; i < 64; ++i) {
        const uint32_t S1    = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        const uint32_t ch    = (e & f) ^ ((~e) & g);
        const uint32_t temp1 = h + S1 + ch + k_sha256_k[i] + w[i];
        const uint32_t S0    = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        const uint32_t maj   = (a & b) ^ (a & c) ^ (b & c);
        const uint32_t temp2 = S0 + maj;

        h = g;
        g = f;
        f = e;
        e = d + temp1;
        d = c;
        c = b;
        b = a;
        a = temp1 + temp2;
    }

    state[0] += a;
    state[1] += b;
    state[2] += c;
    state[3] += d;
    state[4] += e;
    state[5] += f;
    state[6] += g;
    state[7] += h;
}

//
// Minimal zero-dependency JSON parser (objects, arrays, strings, int64, bool, null)
//

struct json_value {
    enum class kind_t { null_v, bool_v, int_v, string_v, array_v, object_v };
    kind_t                            kind   = kind_t::null_v;
    bool                              bval   = false;
    int64_t                           ival   = 0;
    std::string                       sval;
    std::vector<json_value>           aval;
    std::map<std::string, json_value> oval;

    const json_value * get(const char * key) const {
        if (kind != kind_t::object_v) {
            return nullptr;
        }
        auto it = oval.find(key);
        return it != oval.end() ? &it->second : nullptr;
    }
};

struct json_parser {
    const std::string & text;
    size_t              pos = 0;
    std::string         err;

    void skip_ws() {
        while (pos < text.size() &&
               (text[pos] == ' ' || text[pos] == '\t' || text[pos] == '\n' || text[pos] == '\r')) {
            ++pos;
        }
    }

    bool fail(const std::string & msg) {
        if (err.empty()) {
            err = "JSON parse error at offset " + std::to_string(pos) + ": " + msg;
        }
        return false;
    }

    bool parse_string(std::string * out) {
        if (pos >= text.size() || text[pos] != '"') {
            return fail("expected '\"'");
        }
        ++pos;
        out->clear();
        while (pos < text.size()) {
            char c = text[pos++];
            if (c == '"') {
                return true;
            }
            if (c == '\\') {
                if (pos >= text.size()) {
                    return fail("unterminated string escape");
                }
                char esc = text[pos++];
                switch (esc) {
                    case '"':  out->push_back('"'); break;
                    case '\\': out->push_back('\\'); break;
                    case '/':  out->push_back('/'); break;
                    case 'b':  out->push_back('\b'); break;
                    case 'f':  out->push_back('\f'); break;
                    case 'n':  out->push_back('\n'); break;
                    case 'r':  out->push_back('\r'); break;
                    case 't':  out->push_back('\t'); break;
                    default:   return fail("unsupported escape sequence");
                }
            } else if (static_cast<unsigned char>(c) < 0x20u) {
                return fail("unescaped control character in string");
            } else {
                out->push_back(c);
            }
        }
        return fail("unterminated string");
    }

    bool parse_int(int64_t * out) {
        const size_t start = pos;
        if (pos < text.size() && text[pos] == '-') {
            ++pos;
        }
        if (pos >= text.size() || !std::isdigit(static_cast<unsigned char>(text[pos]))) {
            return fail("expected digit");
        }
        while (pos < text.size() && std::isdigit(static_cast<unsigned char>(text[pos]))) {
            ++pos;
        }
        if (pos < text.size() && (text[pos] == '.' || text[pos] == 'e' || text[pos] == 'E')) {
            return fail("floating-point numbers are not supported in manifest v2");
        }
        const std::string tok = text.substr(start, pos - start);
        char *            end = nullptr;
        errno                 = 0;
        const long long v     = std::strtoll(tok.c_str(), &end, 10);
        if (errno != 0 || end != tok.c_str() + tok.size()) {
            return fail("integer out of range: " + tok);
        }
        *out = static_cast<int64_t>(v);
        return true;
    }

    bool parse_value(json_value * out, int depth) {
        if (depth > 32) {
            return fail("nesting depth exceeded");
        }
        skip_ws();
        if (pos >= text.size()) {
            return fail("unexpected end of input");
        }
        char c = text[pos];
        if (c == '{') {
            ++pos;
            out->kind = json_value::kind_t::object_v;
            out->oval.clear();
            skip_ws();
            if (pos < text.size() && text[pos] == '}') {
                ++pos;
                return true;
            }
            for (;;) {
                skip_ws();
                std::string key;
                if (!parse_string(&key)) {
                    return false;
                }
                skip_ws();
                if (pos >= text.size() || text[pos] != ':') {
                    return fail("expected ':'");
                }
                ++pos;
                json_value val;
                if (!parse_value(&val, depth + 1)) {
                    return false;
                }
                out->oval[key] = std::move(val);
                skip_ws();
                if (pos >= text.size()) {
                    return fail("unterminated object");
                }
                if (text[pos] == ',') {
                    ++pos;
                    continue;
                }
                if (text[pos] == '}') {
                    ++pos;
                    return true;
                }
                return fail("expected ',' or '}'");
            }
        }
        if (c == '[') {
            ++pos;
            out->kind = json_value::kind_t::array_v;
            out->aval.clear();
            skip_ws();
            if (pos < text.size() && text[pos] == ']') {
                ++pos;
                return true;
            }
            for (;;) {
                json_value elem;
                if (!parse_value(&elem, depth + 1)) {
                    return false;
                }
                out->aval.push_back(std::move(elem));
                skip_ws();
                if (pos >= text.size()) {
                    return fail("unterminated array");
                }
                if (text[pos] == ',') {
                    ++pos;
                    continue;
                }
                if (text[pos] == ']') {
                    ++pos;
                    return true;
                }
                return fail("expected ',' or ']'");
            }
        }
        if (c == '"') {
            out->kind = json_value::kind_t::string_v;
            return parse_string(&out->sval);
        }
        if (c == 't' && text.compare(pos, 4, "true") == 0) {
            pos += 4;
            out->kind = json_value::kind_t::bool_v;
            out->bval = true;
            return true;
        }
        if (c == 'f' && text.compare(pos, 5, "false") == 0) {
            pos += 5;
            out->kind = json_value::kind_t::bool_v;
            out->bval = false;
            return true;
        }
        if (c == 'n' && text.compare(pos, 4, "null") == 0) {
            pos += 4;
            out->kind = json_value::kind_t::null_v;
            return true;
        }
        if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) {
            out->kind = json_value::kind_t::int_v;
            return parse_int(&out->ival);
        }
        return fail("unexpected character");
    }
};

bool file_exists(const std::string & path) {
    struct stat st = {};
    return ::stat(path.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}

bool set_error(std::string * detail, const std::string & msg) {
    if (detail != nullptr) {
        *detail = msg;
    }
    return false;
}

bool read_req_string(const json_value & obj, const char * key, std::string * out, std::string * detail) {
    const json_value * v = obj.get(key);
    if (v == nullptr || v->kind != json_value::kind_t::string_v) {
        return set_error(detail, std::string("missing or non-string field '") + key + "'");
    }
    *out = v->sval;
    return true;
}

bool read_req_u32(const json_value & obj, const char * key, uint32_t * out, std::string * detail) {
    const json_value * v = obj.get(key);
    if (v == nullptr || v->kind != json_value::kind_t::int_v || v->ival < 0 || v->ival > UINT32_MAX) {
        return set_error(detail, std::string("missing or invalid uint32 field '") + key + "'");
    }
    *out = static_cast<uint32_t>(v->ival);
    return true;
}

bool read_opt_u32(const json_value & obj, const char * key, uint32_t default_val, uint32_t * out,
                  std::string * detail) {
    const json_value * v = obj.get(key);
    if (v == nullptr) {
        *out = default_val;
        return true;
    }
    if (v->kind != json_value::kind_t::int_v || v->ival < 0 || v->ival > UINT32_MAX) {
        return set_error(detail, std::string("invalid uint32 field '") + key + "'");
    }
    *out = static_cast<uint32_t>(v->ival);
    return true;
}

bool read_opt_size(const json_value & obj, const char * key, size_t default_val, size_t * out, std::string * detail) {
    const json_value * v = obj.get(key);
    if (v == nullptr) {
        *out = default_val;
        return true;
    }
    if (v->kind != json_value::kind_t::int_v || v->ival < 0) {
        return set_error(detail, std::string("invalid size field '") + key + "'");
    }
    *out = static_cast<size_t>(v->ival);
    return true;
}

bool read_opt_i64(const json_value & obj, const char * key, int64_t default_val, int64_t * out,
                  std::string * detail) {
    const json_value * v = obj.get(key);
    if (v == nullptr) {
        *out = default_val;
        return true;
    }
    if (v->kind != json_value::kind_t::int_v) {
        return set_error(detail, std::string("invalid int64 field '") + key + "'");
    }
    *out = v->ival;
    return true;
}

bool read_opt_tristate(const json_value & obj, const char * key, int32_t * out, std::string * detail) {
    const json_value * v = obj.get(key);
    if (v == nullptr) {
        *out = -1;
        return true;
    }
    if (v->kind == json_value::kind_t::bool_v) {
        *out = v->bval ? 1 : 0;
        return true;
    }
    if (v->kind == json_value::kind_t::int_v && (v->ival == -1 || v->ival == 0 || v->ival == 1)) {
        *out = static_cast<int32_t>(v->ival);
        return true;
    }
    return set_error(detail, std::string("invalid boolean/tristate field '") + key + "'");
}

bool read_opt_bool(const json_value & obj, const char * key, bool default_val, bool * out, std::string * detail) {
    const json_value * v = obj.get(key);
    if (v == nullptr) {
        *out = default_val;
        return true;
    }
    if (v->kind != json_value::kind_t::bool_v) {
        return set_error(detail, std::string("invalid bool field '") + key + "'");
    }
    *out = v->bval;
    return true;
}

bool parse_dtype(const std::string & s, enum ggml_type * out) {
    if (s == "f32") {
        *out = GGML_TYPE_F32;
        return true;
    }
    if (s == "f16") {
        *out = GGML_TYPE_F16;
        return true;
    }
    if (s == "bf16") {
        *out = GGML_TYPE_BF16;
        return true;
    }
    if (s == "i32") {
        *out = GGML_TYPE_I32;
        return true;
    }
    if (s == "i64") {
        *out = GGML_TYPE_I64;
        return true;
    }
    if (s == "q4_0") {
        *out = GGML_TYPE_Q4_0;
        return true;
    }
    if (s == "q8_0") {
        *out = GGML_TYPE_Q8_0;
        return true;
    }
    return false;
}

bool parse_op(const std::string & s, enum ggml_op * out) {
    if (s == "ADD")             { *out = GGML_OP_ADD;             return true; }
    if (s == "MUL")             { *out = GGML_OP_MUL;             return true; }
    if (s == "DIV")             { *out = GGML_OP_DIV;             return true; }
    if (s == "CLAMP")           { *out = GGML_OP_CLAMP;           return true; }
    if (s == "RMS_NORM")        { *out = GGML_OP_RMS_NORM;        return true; }
    if (s == "L2_NORM")         { *out = GGML_OP_L2_NORM;         return true; }
    if (s == "NORM")            { *out = GGML_OP_NORM;            return true; }
    if (s == "GLU")             { *out = GGML_OP_GLU;             return true; }
    if (s == "SCALE")           { *out = GGML_OP_SCALE;           return true; }
    if (s == "FILL")            { *out = GGML_OP_FILL;            return true; }
    if (s == "CPY")             { *out = GGML_OP_CPY;             return true; }
    if (s == "CONT")            { *out = GGML_OP_CONT;            return true; }
    if (s == "DUP")             { *out = GGML_OP_DUP;             return true; }
    if (s == "GET_ROWS")        { *out = GGML_OP_GET_ROWS;        return true; }
    if (s == "SET_ROWS")        { *out = GGML_OP_SET_ROWS;        return true; }
    if (s == "ROPE")            { *out = GGML_OP_ROPE;            return true; }
    if (s == "SOFT_MAX")        { *out = GGML_OP_SOFT_MAX;        return true; }
    if (s == "SUM_ROWS")        { *out = GGML_OP_SUM_ROWS;        return true; }
    if (s == "ARGSORT")         { *out = GGML_OP_ARGSORT;         return true; }
    if (s == "MUL_MAT")         { *out = GGML_OP_MUL_MAT;         return true; }
    if (s == "MUL_MAT_ID")      { *out = GGML_OP_MUL_MAT_ID;      return true; }
    if (s == "FLASH_ATTN_EXT")  { *out = GGML_OP_FLASH_ATTN_EXT;  return true; }
    if (s == "UNARY")           { *out = GGML_OP_UNARY;           return true; }
    if (s == "CONCAT")          { *out = GGML_OP_CONCAT;          return true; }
    if (s == "SSM_CONV")        { *out = GGML_OP_SSM_CONV;        return true; }
    if (s == "GATED_DELTA_NET") { *out = GGML_OP_GATED_DELTA_NET; return true; }
    return false;
}

bool parse_grid_mode(const std::string & s, iluvatar_grid_mode * out) {
    if (s == "flat_1d")              { *out = iluvatar_grid_mode::flat_1d;              return true; }
    if (s == "tiles_1d")             { *out = iluvatar_grid_mode::tiles_1d;             return true; }
    if (s == "rows_1d")              { *out = iluvatar_grid_mode::rows_1d;              return true; }
    if (s == "swiglu_2d")            { *out = iluvatar_grid_mode::swiglu_2d;            return true; }
    if (s == "linear_2d")            { *out = iluvatar_grid_mode::linear_2d;            return true; }
    if (s == "mv_1d")                { *out = iluvatar_grid_mode::mv_1d;                return true; }
    if (s == "bmm_3d")               { *out = iluvatar_grid_mode::bmm_3d;               return true; }
    if (s == "attn_prefill_2d")      { *out = iluvatar_grid_mode::attn_prefill_2d;      return true; }
    if (s == "attn_fwd_2d")          { *out = iluvatar_grid_mode::attn_fwd_2d;          return true; }
    if (s == "attn_decode_2d")       { *out = iluvatar_grid_mode::attn_decode_2d;       return true; }
    if (s == "attn_reduce_1d")       { *out = iluvatar_grid_mode::attn_reduce_1d;       return true; }
    if (s == "attn_masked_decode_2d")     { *out = iluvatar_grid_mode::attn_masked_decode_2d;     return true; }
    if (s == "attn_masked_decode_gqa_2d") { *out = iluvatar_grid_mode::attn_masked_decode_gqa_2d; return true; }
    if (s == "attn_masked_reduce_1d")     { *out = iluvatar_grid_mode::attn_masked_reduce_1d;     return true; }
    if (s == "attn_mask_classify_2d")     { *out = iluvatar_grid_mode::attn_mask_classify_2d;     return true; }
    if (s == "attn_mask_schedule_1d")     { *out = iluvatar_grid_mode::attn_mask_schedule_1d;     return true; }
    if (s == "index_2d")             { *out = iluvatar_grid_mode::index_2d;             return true; }
    if (s == "index_copy_3d")        { *out = iluvatar_grid_mode::index_copy_3d;        return true; }
    if (s == "cat_copy_1d")          { *out = iluvatar_grid_mode::cat_copy_1d;          return true; }
    if (s == "cat_general_1d")       { *out = iluvatar_grid_mode::cat_general_1d;       return true; }
    if (s == "rope_1d")              { *out = iluvatar_grid_mode::rope_1d;              return true; }
    if (s == "moe_gemm_1d")          { *out = iluvatar_grid_mode::moe_gemm_1d;          return true; }
    if (s == "moe_words_2d")         { *out = iluvatar_grid_mode::moe_words_2d;         return true; }
    if (s == "dequant_q4_2d")        { *out = iluvatar_grid_mode::dequant_q4_2d;        return true; }
    if (s == "moe_align_experts_1d") { *out = iluvatar_grid_mode::moe_align_experts_1d; return true; }
    if (s == "moe_align_routes_1d")  { *out = iluvatar_grid_mode::moe_align_routes_1d;  return true; }
    if (s == "single_cta_1d")        { *out = iluvatar_grid_mode::single_cta_1d;        return true; }
    if (s == "gdn_recurrent_1d")     { *out = iluvatar_grid_mode::gdn_recurrent_1d;     return true; }
    if (s == "ssm_conv_2d")          { *out = iluvatar_grid_mode::ssm_conv_2d;          return true; }
    if (s == "mrope_2d")             { *out = iluvatar_grid_mode::mrope_2d;             return true; }
    if (s == "l2_norm_1d")           { *out = iluvatar_grid_mode::l2_norm_1d;           return true; }
    return false;
}

bool parse_glu_op(const std::string & s, int32_t * out) {
    if (s == "SWIGLU") {
        *out = static_cast<int32_t>(GGML_GLU_OP_SWIGLU);
        return true;
    }
    return false;
}

bool parse_unary_op(const std::string & s, int32_t * out) {
    if (s == "SILU") {
        *out = static_cast<int32_t>(GGML_UNARY_OP_SILU);
        return true;
    }
    if (s == "SIGMOID") {
        *out = static_cast<int32_t>(GGML_UNARY_OP_SIGMOID);
        return true;
    }
    if (s == "SOFTPLUS") {
        *out = static_cast<int32_t>(GGML_UNARY_OP_SOFTPLUS);
        return true;
    }
    if (s == "GELU") {
        *out = static_cast<int32_t>(GGML_UNARY_OP_GELU);
        return true;
    }
    if (s == "GELU_ERF") {
        *out = static_cast<int32_t>(GGML_UNARY_OP_GELU_ERF);
        return true;
    }
    if (s == "RELU") {
        *out = static_cast<int32_t>(GGML_UNARY_OP_RELU);
        return true;
    }
    return false;
}

bool parse_arg_role(const std::string & s, iluvatar_arg_role * out) {
    struct role_entry {
        const char *      name;
        iluvatar_arg_role role;
    };
    static constexpr role_entry k_roles[] = {
        // Device pointers
        { "src0",                 iluvatar_arg_role::src0                 },
        { "src1",                 iluvatar_arg_role::src1                 },
        { "src2",                 iluvatar_arg_role::src2                 },
        { "src3",                 iluvatar_arg_role::src3                 },
        { "dst",                  iluvatar_arg_role::dst                  },
        { "ws_ptr",               iluvatar_arg_role::ws_ptr               },
        { "zero_ptr",             iluvatar_arg_role::zero_ptr             },
        { "inv_rms_ptr",          iluvatar_arg_role::inv_rms_ptr          },
        { "ln_mean_ptr",          iluvatar_arg_role::ln_mean_ptr          },
        { "ln_rstd_ptr",          iluvatar_arg_role::ln_rstd_ptr          },
        { "rope_cos_ptr",         iluvatar_arg_role::rope_cos_ptr         },
        { "rope_sin_ptr",         iluvatar_arg_role::rope_sin_ptr         },
        { "attn_m_ptr",           iluvatar_arg_role::attn_m_ptr           },
        { "attn_partial_out_ptr", iluvatar_arg_role::attn_partial_out_ptr },
        { "attn_partial_l_ptr",   iluvatar_arg_role::attn_partial_l_ptr   },
        { "attn_partial_m_ptr",   iluvatar_arg_role::attn_partial_m_ptr   },
        { "attn_tile_type",       iluvatar_arg_role::attn_tile_type       },
        { "attn_zero_range",      iluvatar_arg_role::attn_zero_range      },
        { "attn_partial_idx",     iluvatar_arg_role::attn_partial_idx     },
        { "global_scratch",       iluvatar_arg_role::global_scratch       },
        { "profile_scratch",      iluvatar_arg_role::profile_scratch      },

        // Generic dimensions & counts
        { "nelements",            iluvatar_arg_role::nelements            },
        { "nrows",                iluvatar_arg_role::nrows                },
        { "tiles_per_cta",        iluvatar_arg_role::tiles_per_cta        },
        { "ne0",                  iluvatar_arg_role::ne0                  },
        { "ne1",                  iluvatar_arg_role::ne1                  },
        { "ne2",                  iluvatar_arg_role::ne2                  },
        { "ne3",                  iluvatar_arg_role::ne3                  },
        { "src0_ne0",             iluvatar_arg_role::src0_ne0             },
        { "src0_ne1",             iluvatar_arg_role::src0_ne1             },
        { "src0_ne2",             iluvatar_arg_role::src0_ne2             },
        { "src0_ne3",             iluvatar_arg_role::src0_ne3             },
        { "src1_ne0",             iluvatar_arg_role::src1_ne0             },
        { "src1_ne1",             iluvatar_arg_role::src1_ne1             },
        { "src1_ne2",             iluvatar_arg_role::src1_ne2             },
        { "src1_ne3",             iluvatar_arg_role::src1_ne3             },

        // Element strides
        { "dst_s0",               iluvatar_arg_role::dst_s0               },
        { "dst_s1",               iluvatar_arg_role::dst_s1               },
        { "dst_s2",               iluvatar_arg_role::dst_s2               },
        { "dst_s3",               iluvatar_arg_role::dst_s3               },
        { "src0_s0",              iluvatar_arg_role::src0_s0              },
        { "src0_s1",              iluvatar_arg_role::src0_s1              },
        { "src0_s2",              iluvatar_arg_role::src0_s2              },
        { "src0_s3",              iluvatar_arg_role::src0_s3              },
        { "src1_s0",              iluvatar_arg_role::src1_s0              },
        { "src1_s1",              iluvatar_arg_role::src1_s1              },
        { "src1_s2",              iluvatar_arg_role::src1_s2              },
        { "src1_s3",              iluvatar_arg_role::src1_s3              },
        { "src2_s0",              iluvatar_arg_role::src2_s0              },
        { "src2_s1",              iluvatar_arg_role::src2_s1              },
        { "src2_s2",              iluvatar_arg_role::src2_s2              },
        { "src2_s3",              iluvatar_arg_role::src2_s3              },
        { "src3_s0",              iluvatar_arg_role::src3_s0              },
        { "src3_s1",              iluvatar_arg_role::src3_s1              },
        { "src3_s2",              iluvatar_arg_role::src3_s2              },
        { "src3_s3",              iluvatar_arg_role::src3_s3              },

        // Constants & ggml op_params
        { "const_i32_0",          iluvatar_arg_role::const_i32_0          },
        { "const_i32_1",          iluvatar_arg_role::const_i32_1          },
        { "const_i64_0",          iluvatar_arg_role::const_i64_0          },
        { "const_i64_1",          iluvatar_arg_role::const_i64_1          },
        { "const_f32_0",          iluvatar_arg_role::const_f32_0          },
        { "const_f32_1",          iluvatar_arg_role::const_f32_1          },
        { "const_f32_20",         iluvatar_arg_role::const_f32_20         },
        { "op_param_f32_0",       iluvatar_arg_role::op_param_f32_0       },
        { "op_param_f32_1",       iluvatar_arg_role::op_param_f32_1       },
        { "op_param_i32_0",       iluvatar_arg_role::op_param_i32_0       },
        { "op_param_i32_1",       iluvatar_arg_role::op_param_i32_1       },

        // Matrix ops
        { "mm_m",                 iluvatar_arg_role::mm_m                 },
        { "mm_n",                 iluvatar_arg_role::mm_n                 },
        { "mm_k",                 iluvatar_arg_role::mm_k                 },

        // Flash attention
        { "attn_z",               iluvatar_arg_role::attn_z               },
        { "attn_q_heads",         iluvatar_arg_role::attn_q_heads         },
        { "attn_kv_heads",        iluvatar_arg_role::attn_kv_heads        },
        { "attn_q_ctx",           iluvatar_arg_role::attn_q_ctx           },
        { "attn_kv_ctx",          iluvatar_arg_role::attn_kv_ctx          },
        { "attn_sm_scale",        iluvatar_arg_role::attn_sm_scale        },
        { "attn_op_sb",           iluvatar_arg_role::attn_op_sb           },
        { "attn_op_sh",           iluvatar_arg_role::attn_op_sh           },
        { "attn_op_ss",           iluvatar_arg_role::attn_op_ss           },
        { "attn_op_sd",           iluvatar_arg_role::attn_op_sd           },
        { "attn_n_kv_blocks",     iluvatar_arg_role::attn_n_kv_blocks     },

        // Rotary embedding
        { "rope_seq_len",         iluvatar_arg_role::rope_seq_len         },
        { "rope_cos_stride_s",    iluvatar_arg_role::rope_cos_stride_s    },
        { "rope_sin_stride_s",    iluvatar_arg_role::rope_sin_stride_s    },
        { "rope_pos_stride_s",    iluvatar_arg_role::rope_pos_stride_s    },

        // Index / index_copy_
        { "idx_dim_size",         iluvatar_arg_role::idx_dim_size         },
        { "idx_len",              iluvatar_arg_role::idx_len              },
        { "idx_inner",            iluvatar_arg_role::idx_inner            },
        { "idx_outer",            iluvatar_arg_role::idx_outer            },

        // Concatenate
        { "cat_L",                iluvatar_arg_role::cat_L                },
        { "cat_out_base",         iluvatar_arg_role::cat_out_base         },
        { "cat_out_row_stride",   iluvatar_arg_role::cat_out_row_stride   },
        { "cat_outer",            iluvatar_arg_role::cat_outer            },
        { "cat_s0",               iluvatar_arg_role::cat_s0               },
        { "cat_s1",               iluvatar_arg_role::cat_s1               },
        { "cat_s2",               iluvatar_arg_role::cat_s2               },
        { "cat_s3",               iluvatar_arg_role::cat_s3               },
        { "cat_s4",               iluvatar_arg_role::cat_s4               },
        { "cat_s5",               iluvatar_arg_role::cat_s5               },
        { "cat_s6",               iluvatar_arg_role::cat_s6               },
        { "cat_s7",               iluvatar_arg_role::cat_s7               },
        { "cat_k0",               iluvatar_arg_role::cat_k0               },
        { "cat_k1",               iluvatar_arg_role::cat_k1               },
        { "cat_k2",               iluvatar_arg_role::cat_k2               },
        { "cat_k3",               iluvatar_arg_role::cat_k3               },
        { "cat_k4",               iluvatar_arg_role::cat_k4               },
        { "cat_k5",               iluvatar_arg_role::cat_k5               },
        { "cat_k6",               iluvatar_arg_role::cat_k6               },
        { "cat_k7",               iluvatar_arg_role::cat_k7               },

        // Phase 1: MoE & W4A16/W8A16
        { "moe_b_scale_ptr",      iluvatar_arg_role::moe_b_scale_ptr      },
        { "moe_sorted_ids_ptr",   iluvatar_arg_role::moe_sorted_ids_ptr   },
        { "moe_expert_ids_ptr",   iluvatar_arg_role::moe_expert_ids_ptr   },
        { "moe_num_padded_ptr",   iluvatar_arg_role::moe_num_padded_ptr   },
        { "moe_tokens_cnts_ptr",  iluvatar_arg_role::moe_tokens_cnts_ptr  },
        { "moe_cumsum_ptr",       iluvatar_arg_role::moe_cumsum_ptr       },
        { "moe_em",               iluvatar_arg_role::moe_em               },
        { "moe_num_valid_tokens", iluvatar_arg_role::moe_num_valid_tokens },
        { "moe_num_experts",      iluvatar_arg_role::moe_num_experts      },
        { "moe_numel_sorted",     iluvatar_arg_role::moe_numel_sorted     },
        { "moe_numel_experts",    iluvatar_arg_role::moe_numel_experts    },
        { "moe_b_scale_se",       iluvatar_arg_role::moe_b_scale_se       },
        { "moe_b_scale_sk",       iluvatar_arg_role::moe_b_scale_sk       },
        { "moe_b_scale_sn",       iluvatar_arg_role::moe_b_scale_sn       },

        // Phase 2: Gated Delta Net
        { "gdn_beta_ptr",         iluvatar_arg_role::gdn_beta_ptr         },
        { "gdn_state_ptr",        iluvatar_arg_role::gdn_state_ptr        },
        { "gdn_final_state_ptr",  iluvatar_arg_role::gdn_final_state_ptr  },
        { "gdn_scale",            iluvatar_arg_role::gdn_scale            },
        { "gdn_t",                iluvatar_arg_role::gdn_t                },
        { "gdn_h",                iluvatar_arg_role::gdn_h                },
        { "gdn_hv",               iluvatar_arg_role::gdn_hv               },
        { "gdn_k",                iluvatar_arg_role::gdn_k                },
        { "gdn_v",                iluvatar_arg_role::gdn_v                },
        { "gdn_pool",             iluvatar_arg_role::gdn_pool             },
        { "gdn_bs0",              iluvatar_arg_role::gdn_bs0              },
        { "gdn_bs1",              iluvatar_arg_role::gdn_bs1              },
        { "gdn_bs2",              iluvatar_arg_role::gdn_bs2              },
        { "gdn_bs3",              iluvatar_arg_role::gdn_bs3              },
        { "gdn_ss0",              iluvatar_arg_role::gdn_ss0              },
        { "gdn_ss1",              iluvatar_arg_role::gdn_ss1              },
        { "gdn_ss2",              iluvatar_arg_role::gdn_ss2              },
        { "gdn_ss3",              iluvatar_arg_role::gdn_ss3              },

        // Phase 2: SSM_CONV
        { "conv_n",               iluvatar_arg_role::conv_n               },
        { "conv_in_w",            iluvatar_arg_role::conv_in_w            },
        { "conv_c",               iluvatar_arg_role::conv_c               },
        { "conv_out_w",           iluvatar_arg_role::conv_out_w           },

        // Phase 2: M-RoPE / IMRoPE
        { "mrope_n_heads",        iluvatar_arg_role::mrope_n_heads        },
        { "mrope_head_size",      iluvatar_arg_role::mrope_head_size      },
        { "mrope_st",             iluvatar_arg_role::mrope_st             },
        { "mrope_sh",             iluvatar_arg_role::mrope_sh             },
        { "mrope_sw",             iluvatar_arg_role::mrope_sw             },
    };
    for (const role_entry & e : k_roles) {
        if (s == e.name) {
            *out = e.role;
            return true;
        }
    }
    return false;
}

bool parse_arg_kind(const std::string & s, enum iluvatar_arg_kind * out, uint32_t * expected_bytes) {
    if (s == "ptr") {
        *out            = ILUVATAR_ARG_PTR_DEVICE;
        *expected_bytes = 8;
        return true;
    }
    if (s == "i32") {
        *out            = ILUVATAR_ARG_I32;
        *expected_bytes = 4;
        return true;
    }
    if (s == "i64") {
        *out            = ILUVATAR_ARG_I64;
        *expected_bytes = 8;
        return true;
    }
    if (s == "f32") {
        *out            = ILUVATAR_ARG_F32;
        *expected_bytes = 4;
        return true;
    }
    if (s == "f64") {
        *out            = ILUVATAR_ARG_F64;
        *expected_bytes = 8;
        return true;
    }
    if (s == "i16") {
        *out            = ILUVATAR_ARG_I16;
        *expected_bytes = 2;
        return true;
    }
    if (s == "i8") {
        *out            = ILUVATAR_ARG_I8;
        *expected_bytes = 1;
        return true;
    }
    return false;
}

bool is_safe_relative_filename(const std::string & name) {
    if (name.empty() || name[0] == '/' || name.find('\\') != std::string::npos) {
        return false;
    }
    if (name == ".." || name.find("../") != std::string::npos || name.find("/..") != std::string::npos) {
        return false;
    }
    return true;
}

std::string to_lower_ascii(std::string s) {
    for (char & c : s) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return s;
}

}  // namespace

std::string iluvatar_sha256_hex(const uint8_t * data, size_t size) {
    uint32_t state[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
    };

    size_t offset = 0;
    while (offset + 64 <= size) {
        sha256_transform(state, data + offset);
        offset += 64;
    }

    uint8_t      tail[128] = {};
    const size_t rem       = size - offset;
    if (rem > 0 && data != nullptr) {
        std::memcpy(tail, data + offset, rem);
    }
    tail[rem]              = 0x80u;
    const size_t total_len = rem < 56 ? 64 : 128;
    const uint64_t bit_len = static_cast<uint64_t>(size) * 8ULL;
    for (int i = 0; i < 8; ++i) {
        tail[total_len - 1 - static_cast<size_t>(i)] = static_cast<uint8_t>((bit_len >> (i * 8)) & 0xffu);
    }
    sha256_transform(state, tail);
    if (total_len == 128) {
        sha256_transform(state, tail + 64);
    }

    char hex[65];
    for (int i = 0; i < 8; ++i) {
        std::snprintf(hex + i * 8, 9, "%08x", state[i]);
    }
    hex[64] = '\0';
    return std::string(hex);
}

std::string iluvatar_resolve_manifest_path(const char * plugin_path, const char * arch) {
    const std::string arch_str = (arch != nullptr && *arch != '\0') ? std::string(arch) : std::string("ivcore11");
    const std::string rel_sub  = std::string("iluvatar/") + arch_str + "/manifest.json";

    const char * from_env = std::getenv("GGML_FLAGOS_KERNEL_DIR");
    if (from_env != nullptr && *from_env != '\0') {
        std::string root(from_env);
        while (root.size() > 1 && root.back() == '/') {
            root.pop_back();
        }
        const std::string direct = root + "/manifest.json";
        if (file_exists(direct)) {
            return direct;
        }
        const std::string nested = root + "/" + rel_sub;
        if (file_exists(nested)) {
            return nested;
        }
        return direct;
    }

    std::string lib_dir = ".";
    if (plugin_path != nullptr && *plugin_path != '\0') {
        const std::string p(plugin_path);
        const size_t      cut = p.find_last_of('/');
        if (cut != std::string::npos) {
            lib_dir = cut == 0 ? std::string("/") : p.substr(0, cut);
        }
    }

    const std::string installed = lib_dir + "/../share/ggml/flagos/" + rel_sub;
    if (file_exists(installed)) {
        return installed;
    }
    const std::string sibling = lib_dir + "/share/ggml/flagos/" + rel_sub;
    if (file_exists(sibling)) {
        return sibling;
    }
    return installed;
}

bool iluvatar_manifest_load(const std::string & manifest_path, const char * expected_arch,
                            uint32_t expected_warp_size, iluvatar_manifest * out, std::string * detail) {
    if (out == nullptr) {
        return set_error(detail, "null manifest output");
    }
    *out = {};
    if (detail != nullptr) {
        detail->clear();
    }

    std::ifstream ifs(manifest_path, std::ios::binary);
    if (!ifs) {
        return set_error(detail, "cannot open manifest: " + manifest_path);
    }
    const std::string text((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    if (text.empty()) {
        return set_error(detail, "manifest is empty: " + manifest_path);
    }
    out->manifest_sha256 = iluvatar_sha256_hex(reinterpret_cast<const uint8_t *>(text.data()), text.size());

    json_parser parser{ text, 0, "" };
    json_value  root;
    if (!parser.parse_value(&root, 0)) {
        return set_error(detail, parser.err);
    }
    parser.skip_ws();
    if (parser.pos != text.size()) {
        return set_error(detail, "trailing data in manifest JSON");
    }
    if (root.kind != json_value::kind_t::object_v) {
        return set_error(detail, "manifest root must be a JSON object");
    }

    if (!read_req_u32(root, "schema_version", &out->schema_version, detail)) {
        return false;
    }
    if (out->schema_version != 2u) {
        return set_error(detail, "unsupported manifest schema_version " + std::to_string(out->schema_version) +
                                     ", expected 2 (recompile AOT bundle with FlagGems compile_kernels.py)");
    }

    const json_value * target = root.get("target");
    if (target == nullptr || target->kind != json_value::kind_t::object_v) {
        return set_error(detail, "missing 'target' object in manifest");
    }
    if (!read_req_string(*target, "backend", &out->target_backend, detail) ||
        !read_req_string(*target, "arch", &out->target_arch, detail) ||
        !read_opt_u32(*target, "cc_major", 0, &out->target_cc_major, detail) ||
        !read_opt_u32(*target, "cc_minor", 0, &out->target_cc_minor, detail) ||
        !read_req_u32(*target, "warp_size", &out->target_warp_size, detail)) {
        return false;
    }
    if (out->target_backend != "corex") {
        return set_error(detail, "manifest target.backend is '" + out->target_backend + "', expected 'corex'");
    }
    if (expected_arch != nullptr && *expected_arch != '\0' && out->target_arch != expected_arch) {
        return set_error(detail, "manifest target.arch is '" + out->target_arch + "', device is '" +
                                     std::string(expected_arch) + "'");
    }
    if (expected_warp_size != 0 && out->target_warp_size != expected_warp_size) {
        return set_error(detail, "manifest target.warp_size is " + std::to_string(out->target_warp_size) +
                                     ", device is " + std::to_string(expected_warp_size));
    }

    if (const json_value * comp = root.get("compiler"); comp != nullptr && comp->kind == json_value::kind_t::object_v) {
        if (const json_value * n = comp->get("name"); n != nullptr && n->kind == json_value::kind_t::string_v) {
            out->compiler_name = n->sval;
        }
        if (const json_value * v = comp->get("version"); v != nullptr && v->kind == json_value::kind_t::string_v) {
            out->compiler_version = v->sval;
        }
        if (const json_value * a = comp->get("api"); a != nullptr && a->kind == json_value::kind_t::string_v) {
            out->compiler_api = a->sval;
        }
    }
    if (const json_value * fg = root.get("flaggems"); fg != nullptr && fg->kind == json_value::kind_t::object_v) {
        if (const json_value * b = fg->get("backend"); b != nullptr && b->kind == json_value::kind_t::string_v) {
            out->flaggems_backend = b->sval;
        }
        if (const json_value * c = fg->get("commit"); c != nullptr && c->kind == json_value::kind_t::string_v) {
            out->flaggems_commit = c->sval;
        }
        if (const json_value * ec = fg->get("ext_commit"); ec != nullptr && ec->kind == json_value::kind_t::string_v) {
            out->flaggems_ext_commit = ec->sval;
        }
        if (const json_value * rs = fg->get("runtime_dim_shim"); rs != nullptr && rs->kind == json_value::kind_t::string_v) {
            out->runtime_dim_shim = rs->sval;
        }
        if (const json_value * m = fg->get("autotune_mode"); m != nullptr && m->kind == json_value::kind_t::string_v) {
            out->autotune_mode = m->sval;
        }
    }

    const json_value * kernels = root.get("kernels");
    if (kernels == nullptr || kernels->kind != json_value::kind_t::array_v) {
        return set_error(detail, "missing 'kernels' array in manifest");
    }

    const size_t      cut          = manifest_path.find_last_of('/');
    const std::string manifest_dir = cut != std::string::npos ? manifest_path.substr(0, cut + 1) : std::string("./");

    for (size_t idx = 0; idx < kernels->aval.size(); ++idx) {
        const json_value & kobj = kernels->aval[idx];
        if (kobj.kind != json_value::kind_t::object_v) {
            return set_error(detail, "kernel entry " + std::to_string(idx) + " is not an object");
        }

        iluvatar_manifest_kernel k;
        std::string              op_name;
        if (!read_req_string(kobj, "id", &k.id, detail) || !read_req_string(kobj, "op", &op_name, detail) ||
            !read_req_string(kobj, "artifact", &k.artifact, detail) ||
            !read_req_string(kobj, "format", &k.format, detail) ||
            !read_req_string(kobj, "symbol", &k.symbol, detail)) {
            return false;
        }
        if (k.id.empty() || k.symbol.empty()) {
            return set_error(detail, "kernel entry has empty id or symbol");
        }
        if (!parse_op(op_name, &k.op)) {
            return set_error(detail, "kernel '" + k.id + "' has unsupported op '" + op_name + "'");
        }
        if (k.format != "cubin") {
            return set_error(detail, "kernel '" + k.id + "' has unsupported format '" + k.format + "'");
        }
        if (!is_safe_relative_filename(k.artifact)) {
            return set_error(detail, "kernel '" + k.id + "' has unsafe artifact path '" + k.artifact + "'");
        }
        if (const json_value * sh = kobj.get("sha256"); sh != nullptr) {
            if (sh->kind != json_value::kind_t::string_v) {
                return set_error(detail, "kernel '" + k.id + "' has non-string sha256");
            }
            k.sha256 = to_lower_ascii(sh->sval);
        }
        if (const json_value * ks = kobj.get("kernel_source"); ks != nullptr) {
            if (ks->kind != json_value::kind_t::string_v) {
                return set_error(detail, "kernel '" + k.id + "' has non-string kernel_source");
            }
            k.kernel_source = ks->sval;
        }

        // Contract
        const json_value * cobj = kobj.get("contract");
        if (cobj == nullptr || cobj->kind != json_value::kind_t::object_v) {
            return set_error(detail, "kernel '" + k.id + "' missing 'contract' object");
        }
        std::string dst_dt;
        if (!read_req_string(*cobj, "dtype_dst", &dst_dt, detail) || !parse_dtype(dst_dt, &k.contract.dtype_dst)) {
            return set_error(detail, "kernel '" + k.id + "' has invalid contract.dtype_dst");
        }
        const json_value * dsrc = cobj->get("dtype_src");
        if (dsrc == nullptr || dsrc->kind != json_value::kind_t::array_v) {
            return set_error(detail, "kernel '" + k.id + "' missing contract.dtype_src array");
        }
        for (const json_value & dt : dsrc->aval) {
            enum ggml_type parsed = GGML_TYPE_F32;
            if (dt.kind != json_value::kind_t::string_v || !parse_dtype(dt.sval, &parsed)) {
                return set_error(detail, "kernel '" + k.id + "' has invalid dtype in contract.dtype_src");
            }
            k.contract.dtype_src.push_back(parsed);
        }
        if (!read_opt_bool(*cobj, "contiguous", true, &k.contract.contiguous, detail) ||
            !read_opt_bool(*cobj, "same_shape", true, &k.contract.same_shape, detail) ||
            !read_opt_bool(*cobj, "require_zero_bias", false, &k.contract.require_zero_bias, detail)) {
            return false;
        }
        if (const json_value * mn = cobj->get("max_ne"); mn != nullptr) {
            if (mn->kind != json_value::kind_t::int_v || mn->ival <= 0) {
                return set_error(detail, "kernel '" + k.id + "' has invalid contract.max_ne");
            }
            k.contract.max_ne = mn->ival;
        }
        if (const json_value * go = cobj->get("glu_op"); go != nullptr) {
            if (go->kind != json_value::kind_t::string_v || !parse_glu_op(go->sval, &k.contract.glu_op)) {
                return set_error(detail, "kernel '" + k.id + "' has invalid contract.glu_op");
            }
        }
        if (const json_value * uo = cobj->get("unary_op"); uo != nullptr) {
            if (uo->kind != json_value::kind_t::string_v || !parse_unary_op(uo->sval, &k.contract.unary_op)) {
                return set_error(detail, "kernel '" + k.id + "' has invalid contract.unary_op");
            }
        }
        if (const json_value * hd = cobj->get("head_dim"); hd != nullptr) {
            if (hd->kind != json_value::kind_t::int_v || hd->ival <= 0 || hd->ival > INT32_MAX) {
                return set_error(detail, "kernel '" + k.id + "' has invalid contract.head_dim");
            }
            k.contract.head_dim = static_cast<int32_t>(hd->ival);
        }
        if (const json_value * gh = cobj->get("group_head"); gh != nullptr) {
            if (gh->kind != json_value::kind_t::int_v || gh->ival <= 0 || gh->ival > INT32_MAX) {
                return set_error(detail, "kernel '" + k.id + "' has invalid contract.group_head");
            }
            k.contract.group_head = static_cast<int32_t>(gh->ival);
        }
        if (const json_value * sk = cobj->get("split_k"); sk != nullptr) {
            if (sk->kind != json_value::kind_t::int_v || sk->ival <= 0 || sk->ival > INT32_MAX) {
                return set_error(detail, "kernel '" + k.id + "' has invalid contract.split_k");
            }
            k.contract.split_k = static_cast<int32_t>(sk->ival);
        }
        if (const json_value * nh = cobj->get("n_heads"); nh != nullptr) {
            if (nh->kind != json_value::kind_t::int_v || nh->ival <= 0 || nh->ival > INT32_MAX) {
                return set_error(detail, "kernel '" + k.id + "' has invalid contract.n_heads");
            }
            k.contract.n_heads = static_cast<int32_t>(nh->ival);
        }
        if (!read_opt_tristate(*cobj, "rotary_interleaved", &k.contract.rotary_interleaved, detail) ||
            !read_opt_tristate(*cobj, "has_mask", &k.contract.has_mask, detail) ||
            !read_opt_tristate(*cobj, "even_k", &k.contract.even_k, detail) ||
            !read_opt_tristate(*cobj, "descending", &k.contract.descending, detail) ||
            !read_opt_tristate(*cobj, "mrope_interleaved", &k.contract.mrope_interleaved, detail)) {
            return false;
        }
        if (const json_value * tk = cobj->get("top_k"); tk != nullptr) {
            if (tk->kind != json_value::kind_t::int_v || tk->ival <= 0 || tk->ival > INT32_MAX) {
                return set_error(detail, "kernel '" + k.id + "' has invalid contract.top_k");
            }
            k.contract.top_k = static_cast<int32_t>(tk->ival);
        }
        if (const json_value * qb = cobj->get("quant_bits"); qb != nullptr) {
            if (qb->kind != json_value::kind_t::int_v || qb->ival < 0 || qb->ival > INT32_MAX) {
                return set_error(detail, "kernel '" + k.id + "' has invalid contract.quant_bits");
            }
            k.contract.quant_bits = static_cast<int32_t>(qb->ival);
        }
        if (const json_value * gs = cobj->get("group_size"); gs != nullptr) {
            if (gs->kind != json_value::kind_t::int_v || gs->ival < 0 || gs->ival > INT32_MAX) {
                return set_error(detail, "kernel '" + k.id + "' has invalid contract.group_size");
            }
            k.contract.group_size = static_cast<int32_t>(gs->ival);
        }
        if (const json_value * cw = cobj->get("conv_width"); cw != nullptr) {
            if (cw->kind != json_value::kind_t::int_v || cw->ival <= 0 || cw->ival > INT32_MAX) {
                return set_error(detail, "kernel '" + k.id + "' has invalid contract.conv_width");
            }
            k.contract.conv_width = static_cast<int32_t>(cw->ival);
        }
        if (const json_value * vr = cobj->get("variant"); vr != nullptr) {
            if (vr->kind != json_value::kind_t::string_v) {
                return set_error(detail, "kernel '" + k.id + "' has non-string contract.variant");
            }
            k.contract.variant = vr->sval;
        }
        if (const json_value * sb = cobj->get("shape_bucket"); sb != nullptr) {
            if (sb->kind != json_value::kind_t::object_v) {
                return set_error(detail, "kernel '" + k.id + "' has non-object contract.shape_bucket");
            }
            if (!read_opt_i64(*sb, "min_m", 0, &k.contract.shape_bucket.min_m, detail) ||
                !read_opt_i64(*sb, "max_m", INT64_MAX, &k.contract.shape_bucket.max_m, detail) ||
                !read_opt_i64(*sb, "min_n", 0, &k.contract.shape_bucket.min_n, detail) ||
                !read_opt_i64(*sb, "max_n", INT64_MAX, &k.contract.shape_bucket.max_n, detail) ||
                !read_opt_i64(*sb, "min_k", 0, &k.contract.shape_bucket.min_k, detail) ||
                !read_opt_i64(*sb, "max_k", INT64_MAX, &k.contract.shape_bucket.max_k, detail) ||
                !read_opt_i64(*sb, "min_ne", 0, &k.contract.shape_bucket.min_ne, detail) ||
                !read_opt_i64(*sb, "max_ne", INT64_MAX, &k.contract.shape_bucket.max_ne, detail)) {
                return false;
            }
        }

        // Autotune metadata (optional)
        if (const json_value * tobj = kobj.get("tune"); tobj != nullptr) {
            if (tobj->kind != json_value::kind_t::object_v) {
                return set_error(detail, "kernel '" + k.id + "' has non-object 'tune'");
            }
            if (const json_value * g = tobj->get("group"); g != nullptr) {
                if (g->kind != json_value::kind_t::string_v) {
                    return set_error(detail, "kernel '" + k.id + "' has non-string tune.group");
                }
                k.tune.group = g->sval;
            }
            if (const json_value * cid = tobj->get("config_id"); cid != nullptr) {
                if (cid->kind != json_value::kind_t::string_v) {
                    return set_error(detail, "kernel '" + k.id + "' has non-string tune.config_id");
                }
                k.tune.config_id = cid->sval;
            }
            if (!read_opt_u32(*tobj, "num_stages", 1, &k.tune.num_stages, detail) ||
                !read_opt_i64(*tobj, "bench_ns", -1, &k.tune.bench_ns, detail) ||
                !read_opt_bool(*tobj, "is_default", true, &k.tune.is_default, detail)) {
                return false;
            }
        }

        // Launch geometry
        const json_value * lobj = kobj.get("launch");
        if (lobj == nullptr || lobj->kind != json_value::kind_t::object_v) {
            return set_error(detail, "kernel '" + k.id + "' missing 'launch' object");
        }
        if (const json_value * gm = lobj->get("grid_mode"); gm != nullptr) {
            if (gm->kind != json_value::kind_t::string_v || !parse_grid_mode(gm->sval, &k.launch.grid_mode)) {
                return set_error(detail, "kernel '" + k.id + "' has invalid launch.grid_mode");
            }
        }
        if (!read_req_u32(*lobj, "block_x", &k.launch.block_x, detail) ||
            !read_opt_u32(*lobj, "block_y", 1, &k.launch.block_y, detail) ||
            !read_opt_u32(*lobj, "block_z", 1, &k.launch.block_z, detail) ||
            !read_opt_u32(*lobj, "num_warps", 4, &k.launch.num_warps, detail) ||
            !read_opt_u32(*lobj, "num_ctas", 1, &k.launch.num_ctas, detail) ||
            !read_req_u32(*lobj, "block_elems", &k.launch.block_elems, detail) ||
            !read_opt_u32(*lobj, "tile_m", 1, &k.launch.tile_m, detail) ||
            !read_opt_u32(*lobj, "tile_n", 1, &k.launch.tile_n, detail) ||
            !read_opt_u32(*lobj, "tile_k", 1, &k.launch.tile_k, detail) ||
            !read_opt_u32(*lobj, "shared_mem_bytes", 0, &k.launch.shared_mem_bytes, detail) ||
            !read_opt_size(*lobj, "global_scratch_bytes", 0, &k.launch.global_scratch_bytes, detail) ||
            !read_opt_size(*lobj, "global_scratch_align", 1, &k.launch.global_scratch_align, detail) ||
            !read_opt_size(*lobj, "profile_scratch_bytes", 0, &k.launch.profile_scratch_bytes, detail) ||
            !read_opt_size(*lobj, "profile_scratch_align", 1, &k.launch.profile_scratch_align, detail)) {
            return false;
        }
        if (k.launch.block_x == 0 || k.launch.block_y == 0 || k.launch.block_z == 0 || k.launch.block_elems == 0 ||
            k.launch.tile_m == 0 || k.launch.tile_n == 0 || k.launch.tile_k == 0 || k.launch.num_ctas == 0) {
            return set_error(detail, "kernel '" + k.id + "' has zero block/tile/cta dimension");
        }

        // Ordered ABI arguments
        const json_value * aarr = kobj.get("args");
        if (aarr == nullptr || aarr->kind != json_value::kind_t::array_v || aarr->aval.empty()) {
            return set_error(detail, "kernel '" + k.id + "' missing 'args' array");
        }
        for (const json_value & aobj : aarr->aval) {
            if (aobj.kind != json_value::kind_t::object_v) {
                return set_error(detail, "kernel '" + k.id + "' arg entry is not an object");
            }
            std::string           role_s, kind_s;
            iluvatar_manifest_arg a;
            uint32_t              expected_bytes = 0;
            if (!read_req_string(aobj, "role", &role_s, detail) || !read_req_string(aobj, "kind", &kind_s, detail) ||
                !read_req_u32(aobj, "bytes", &a.bytes, detail)) {
                return false;
            }
            if (!parse_arg_role(role_s, &a.role)) {
                return set_error(detail, "kernel '" + k.id + "' has unsupported arg role '" + role_s + "'");
            }
            if (!parse_arg_kind(kind_s, &a.kind, &expected_bytes) || a.bytes != expected_bytes) {
                return set_error(detail, "kernel '" + k.id + "' has invalid arg kind/bytes for role '" + role_s + "'");
            }
            k.args.push_back(a);
        }

        // Load artifact bytes and verify SHA-256
        const std::string art_path = manifest_dir + k.artifact;
        std::ifstream     aifs(art_path, std::ios::binary | std::ios::ate);
        if (!aifs) {
            return set_error(detail, "kernel '" + k.id + "' artifact not found: " + art_path);
        }
        const std::streamsize art_sz = aifs.tellg();
        if (art_sz <= 0) {
            return set_error(detail, "kernel '" + k.id + "' artifact is empty: " + art_path);
        }
        aifs.seekg(0, std::ios::beg);
        k.artifact_bytes.resize(static_cast<size_t>(art_sz));
        if (!aifs.read(reinterpret_cast<char *>(k.artifact_bytes.data()), art_sz)) {
            return set_error(detail, "kernel '" + k.id + "' failed reading artifact: " + art_path);
        }
        if (!k.sha256.empty()) {
            const std::string actual = iluvatar_sha256_hex(k.artifact_bytes.data(), k.artifact_bytes.size());
            if (actual != k.sha256) {
                return set_error(detail, "kernel '" + k.id + "' sha256 mismatch: expected " + k.sha256 + ", got " +
                                             actual);
            }
        }

        out->kernels.push_back(std::move(k));
    }

    return true;
}
