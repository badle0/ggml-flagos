#include "flagos-spacemit-aot.h"

#include "flagos-spacemit-kernels.h"

#include "ggml-impl.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <sys/stat.h>
#include <vector>

namespace {

// ---------------------------------------------------------------------------
// Self-contained FIPS 180-4 SHA-256 (zero external crypto dependencies)
// ---------------------------------------------------------------------------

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

std::string sha256_hex(const uint8_t * data, size_t size) {
    uint32_t state[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
    };

    size_t offset = 0;
    while (size - offset >= 64) {
        sha256_transform(state, data + offset);
        offset += 64;
    }

    uint8_t tail[128] = {};
    const size_t rem  = size - offset;
    if (rem > 0) {
        std::memcpy(tail, data + offset, rem);
    }
    tail[rem] = 0x80u;

    const size_t padded = (rem + 1 + 8 <= 64) ? 64 : 128;
    const uint64_t bits = static_cast<uint64_t>(size) * 8ULL;
    for (int i = 0; i < 8; ++i) {
        tail[padded - 8 + i] = static_cast<uint8_t>((bits >> (56 - 8 * i)) & 0xffu);
    }
    sha256_transform(state, tail);
    if (padded == 128) {
        sha256_transform(state, tail + 64);
    }

    static const char k_hex[] = "0123456789abcdef";
    std::string       out(64, '0');
    for (int i = 0; i < 8; ++i) {
        for (int j = 0; j < 8; ++j) {
            out[i * 8 + j] = k_hex[(state[i] >> (28 - 4 * j)) & 0xfu];
        }
    }
    return out;
}

// ---------------------------------------------------------------------------
// Minimal zero-dependency JSON parser (objects, arrays, strings, int64, bool, null)
// ---------------------------------------------------------------------------

struct json_value {
    enum class kind_t { null_v, bool_v, int_v, string_v, array_v, object_v };
    kind_t                            kind = kind_t::null_v;
    bool                              bval = false;
    int64_t                           ival = 0;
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
            const char c = text[pos++];
            if (c == '"') {
                return true;
            }
            if (c == '\\') {
                if (pos >= text.size()) {
                    return fail("unterminated string escape");
                }
                const char esc = text[pos++];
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
                return fail("control character in string");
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
            return fail("expected integer");
        }
        while (pos < text.size() && std::isdigit(static_cast<unsigned char>(text[pos]))) {
            ++pos;
        }
        if (pos < text.size() && (text[pos] == '.' || text[pos] == 'e' || text[pos] == 'E')) {
            return fail("floating-point numbers are not supported in manifest");
        }
        const std::string s = text.substr(start, pos - start);
        char *            end = nullptr;
        errno                 = 0;
        const long long v     = std::strtoll(s.c_str(), &end, 10);
        if (errno != 0 || end != s.c_str() + s.size()) {
            return fail("integer overflow");
        }
        *out = static_cast<int64_t>(v);
        return true;
    }

    bool parse_value(json_value * out, int depth) {
        if (depth > 32) {
            return fail("nesting too deep");
        }
        skip_ws();
        if (pos >= text.size()) {
            return fail("unexpected end of input");
        }
        const char c = text[pos];
        if (c == '"') {
            out->kind = json_value::kind_t::string_v;
            return parse_string(&out->sval);
        }
        if (c == '{') {
            out->kind = json_value::kind_t::object_v;
            out->oval.clear();
            ++pos;
            skip_ws();
            if (pos < text.size() && text[pos] == '}') {
                ++pos;
                return true;
            }
            while (true) {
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
                out->oval[std::move(key)] = std::move(val);
                skip_ws();
                if (pos < text.size() && text[pos] == ',') {
                    ++pos;
                    continue;
                }
                if (pos < text.size() && text[pos] == '}') {
                    ++pos;
                    return true;
                }
                return fail("expected ',' or '}'");
            }
        }
        if (c == '[') {
            out->kind = json_value::kind_t::array_v;
            out->aval.clear();
            ++pos;
            skip_ws();
            if (pos < text.size() && text[pos] == ']') {
                ++pos;
                return true;
            }
            while (true) {
                json_value elem;
                if (!parse_value(&elem, depth + 1)) {
                    return false;
                }
                out->aval.push_back(std::move(elem));
                skip_ws();
                if (pos < text.size() && text[pos] == ',') {
                    ++pos;
                    continue;
                }
                if (pos < text.size() && text[pos] == ']') {
                    ++pos;
                    return true;
                }
                return fail("expected ',' or ']'");
            }
        }
        if (text.compare(pos, 4, "true") == 0) {
            pos += 4;
            out->kind = json_value::kind_t::bool_v;
            out->bval = true;
            return true;
        }
        if (text.compare(pos, 5, "false") == 0) {
            pos += 5;
            out->kind = json_value::kind_t::bool_v;
            out->bval = false;
            return true;
        }
        if (text.compare(pos, 4, "null") == 0) {
            pos += 4;
            out->kind = json_value::kind_t::null_v;
            return true;
        }
        if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) {
            out->kind = json_value::kind_t::int_v;
            return parse_int(&out->ival);
        }
        return fail("unexpected token");
    }
};

bool parse_json(const std::string & text, json_value * out, std::string * err) {
    json_parser p{ text, 0, "" };
    if (!p.parse_value(out, 0)) {
        if (err != nullptr) {
            *err = p.err;
        }
        return false;
    }
    p.skip_ws();
    if (p.pos != text.size()) {
        if (err != nullptr) {
            *err = "trailing characters after JSON document";
        }
        return false;
    }
    return true;
}

bool req_string(const json_value & obj, const char * key, std::string * out, std::string * err) {
    const json_value * v = obj.get(key);
    if (v == nullptr || v->kind != json_value::kind_t::string_v) {
        *err = std::string("missing or non-string field '") + key + "'";
        return false;
    }
    *out = v->sval;
    return true;
}

bool req_int(const json_value & obj, const char * key, int64_t * out, std::string * err) {
    const json_value * v = obj.get(key);
    if (v == nullptr || v->kind != json_value::kind_t::int_v) {
        *err = std::string("missing or non-integer field '") + key + "'";
        return false;
    }
    *out = v->ival;
    return true;
}

bool req_bool(const json_value & obj, const char * key, bool * out, std::string * err) {
    const json_value * v = obj.get(key);
    if (v == nullptr || v->kind != json_value::kind_t::bool_v) {
        *err = std::string("missing or non-boolean field '") + key + "'";
        return false;
    }
    *out = v->bval;
    return true;
}

bool file_exists(const std::string & path) {
    struct stat st = {};
    return ::stat(path.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}

bool read_file_bytes(const std::string & path, size_t max_bytes, std::vector<uint8_t> * out, std::string * err) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        *err = "cannot open file: " + path;
        return false;
    }
    const std::streamoff sz = f.tellg();
    if (sz <= 0 || static_cast<size_t>(sz) > max_bytes) {
        *err = "invalid file size (" + std::to_string(sz) + " bytes): " + path;
        return false;
    }
    f.seekg(0, std::ios::beg);
    out->resize(static_cast<size_t>(sz));
    if (!f.read(reinterpret_cast<char *>(out->data()), sz)) {
        *err = "failed to read file: " + path;
        return false;
    }
    return true;
}

std::string dirname_of(const std::string & path) {
    const size_t slash = path.find_last_of('/');
    return slash == std::string::npos ? std::string(".") : path.substr(0, slash);
}

bool is_safe_relative_artifact(const std::string & rel) {
    if (rel.empty() || rel[0] == '/' || rel[0] == '\\') {
        return false;
    }
    if (rel.find('\\') != std::string::npos || rel.find("..") != std::string::npos) {
        return false;
    }
    return true;
}

bool is_valid_c_ident(const std::string & s) {
    if (s.empty()) {
        return false;
    }
    const unsigned char c0 = static_cast<unsigned char>(s[0]);
    if (!std::isalpha(c0) && c0 != '_') {
        return false;
    }
    for (size_t i = 1; i < s.size(); ++i) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        if (!std::isalnum(c) && c != '_') {
            return false;
        }
    }
    return true;
}

bool is_sha256_hex_string(const std::string & s) {
    if (s.size() != 64) {
        return false;
    }
    for (char c : s) {
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) {
            return false;
        }
    }
    return true;
}

bool verify_elf64_riscv(const std::vector<uint8_t> & bytes, std::string * err) {
    if (bytes.size() < 64) {
        *err = "artifact smaller than ELF64 header";
        return false;
    }
    if (bytes[0] != 0x7fu || bytes[1] != 'E' || bytes[2] != 'L' || bytes[3] != 'F') {
        *err = "artifact is not an ELF binary";
        return false;
    }
    if (bytes[4] != 2u || bytes[5] != 1u) {
        *err = "artifact is not little-endian ELF64";
        return false;
    }
    const uint16_t e_type    = static_cast<uint16_t>(bytes[16]) | (static_cast<uint16_t>(bytes[17]) << 8);
    const uint16_t e_machine = static_cast<uint16_t>(bytes[18]) | (static_cast<uint16_t>(bytes[19]) << 8);
    if (e_type != 3u) {
        *err = "ELF e_type is not ET_DYN (" + std::to_string(e_type) + ")";
        return false;
    }
    if (e_machine != 243u) {  // EM_RISCV
        *err = "ELF e_machine is not EM_RISCV (got " + std::to_string(e_machine) + ")";
        return false;
    }
    return true;
}

bool verify_host_mock_binary(const std::vector<uint8_t> & bytes, std::string * err) {
    if (bytes.size() < 16) {
        *err = "host mock artifact too small";
        return false;
    }
    const bool is_elf = bytes[0] == 0x7fu && bytes[1] == 'E' && bytes[2] == 'L' && bytes[3] == 'F';
    const uint32_t m0 = static_cast<uint32_t>(bytes[0]) | (static_cast<uint32_t>(bytes[1]) << 8) |
                        (static_cast<uint32_t>(bytes[2]) << 16) | (static_cast<uint32_t>(bytes[3]) << 24);
    const bool is_macho = m0 == 0xfeedfacfu || m0 == 0xcffaedfeu || m0 == 0xcafebabeu || m0 == 0xbebafecau;
    if (!is_elf && !is_macho) {
        *err = "host mock artifact is neither ELF nor Mach-O";
        return false;
    }
    return true;
}

// ---------------------------------------------------------------------------
// Exact spine-triton In-Launch C ABI types (verified in Phase 1A/1B on K3)
// ---------------------------------------------------------------------------

struct MemRef0D {
    void *  allocated;
    void *  aligned;
    int64_t offset;
};

using fn_add_tt_t = void (*)(void *, int64_t, void *, int64_t, void *, int64_t, void *, float, int32_t, int32_t,
                             int32_t, int32_t);
using fn_bin_tt_t = void (*)(void *, int64_t, void *, int64_t, void *, int64_t, void *, int32_t, int32_t, int32_t,
                             int32_t);
using fn_scale_t  = void (*)(void *, int64_t, void *, int64_t, void *, float, int32_t, int32_t, int32_t, int32_t);
using fn_clamp_t  = void (*)(void *, int64_t, void *, int64_t, void *, float, float, int32_t, int32_t, int32_t,
                             int32_t);
using fn_unary_t  = void (*)(void *, int64_t, void *, int64_t, void *, int32_t, int32_t, int32_t, int32_t);

// ---------------------------------------------------------------------------
// Kernel slot definitions, switch bitmask, and strict ABI schema matching
// ---------------------------------------------------------------------------

enum aot_slot_id : size_t {
    AOT_SLOT_ADD     = 0,
    AOT_SLOT_MUL     = 1,
    AOT_SLOT_SCALE   = 2,
    AOT_SLOT_CLAMP   = 3,
    AOT_SLOT_SILU    = 4,
    AOT_SLOT_SIGMOID = 5,
    AOT_SLOT_COUNT   = 6,
};

constexpr uint32_t AOT_BIT_ADD         = 1u << AOT_SLOT_ADD;
constexpr uint32_t AOT_BIT_MUL         = 1u << AOT_SLOT_MUL;
constexpr uint32_t AOT_BIT_SCALE       = 1u << AOT_SLOT_SCALE;
constexpr uint32_t AOT_BIT_CLAMP       = 1u << AOT_SLOT_CLAMP;
constexpr uint32_t AOT_BIT_SILU        = 1u << AOT_SLOT_SILU;
constexpr uint32_t AOT_BIT_SIGMOID     = 1u << AOT_SLOT_SIGMOID;
constexpr uint32_t AOT_BIT_SILU_ALL    = 1u << 6;
constexpr uint32_t AOT_BIT_SIGMOID_ALL = 1u << 7;
constexpr uint32_t AOT_ALL_MASK =
    AOT_BIT_ADD | AOT_BIT_MUL | AOT_BIT_SCALE | AOT_BIT_CLAMP | AOT_BIT_SILU | AOT_BIT_SIGMOID;

struct arg_spec {
    const char * role;
    const char * kind;
};

bool is_known_arg_role(const std::string & role) {
    return role == "src0" || role == "src1" || role == "dst" || role == "nelements" || role == "const_f32_one" ||
           role == "op_param_f32_0" || role == "op_param_f32_1";
}

bool is_known_arg_kind(const std::string & kind) {
    return kind == "memref0d" || kind == "f32" || kind == "i32";
}

bool match_expected_args(aot_slot_id slot, const std::vector<std::pair<std::string, std::string>> & got,
                         std::string * err) {
    static const arg_spec k_add_args[] = {
        { "src0", "memref0d" },
        { "src1", "memref0d" },
        { "dst", "memref0d" },
        { "const_f32_one", "f32" },
        { "nelements", "i32" },
    };
    static const arg_spec k_mul_args[] = {
        { "src0", "memref0d" },
        { "src1", "memref0d" },
        { "dst", "memref0d" },
        { "nelements", "i32" },
    };
    static const arg_spec k_scale_args[] = {
        { "src0", "memref0d" },
        { "dst", "memref0d" },
        { "op_param_f32_0", "f32" },
        { "nelements", "i32" },
    };
    static const arg_spec k_clamp_args[] = {
        { "src0", "memref0d" },
        { "dst", "memref0d" },
        { "op_param_f32_0", "f32" },
        { "op_param_f32_1", "f32" },
        { "nelements", "i32" },
    };
    static const arg_spec k_unary_args[] = {
        { "src0", "memref0d" },
        { "dst", "memref0d" },
        { "nelements", "i32" },
    };

    const arg_spec * want = nullptr;
    size_t           n    = 0;
    switch (slot) {
        case AOT_SLOT_ADD:
            want = k_add_args;
            n    = sizeof(k_add_args) / sizeof(k_add_args[0]);
            break;
        case AOT_SLOT_MUL:
            want = k_mul_args;
            n    = sizeof(k_mul_args) / sizeof(k_mul_args[0]);
            break;
        case AOT_SLOT_SCALE:
            want = k_scale_args;
            n    = sizeof(k_scale_args) / sizeof(k_scale_args[0]);
            break;
        case AOT_SLOT_CLAMP:
            want = k_clamp_args;
            n    = sizeof(k_clamp_args) / sizeof(k_clamp_args[0]);
            break;
        case AOT_SLOT_SILU:
        case AOT_SLOT_SIGMOID:
            want = k_unary_args;
            n    = sizeof(k_unary_args) / sizeof(k_unary_args[0]);
            break;
        default:
            *err = "invalid AOT kernel slot";
            return false;
    }

    if (got.size() != n) {
        *err = "arg count mismatch (expected " + std::to_string(n) + ", got " + std::to_string(got.size()) + ")";
        return false;
    }
    for (size_t i = 0; i < n; ++i) {
        if (got[i].first != want[i].role || got[i].second != want[i].kind) {
            *err = "arg[" + std::to_string(i) + "] mismatch (expected " + want[i].role + ":" + want[i].kind +
                   ", got " + got[i].first + ":" + got[i].second + ")";
            return false;
        }
    }
    return true;
}

struct aot_loaded_kernel {
    bool     present           = false;
    void *   dl_handle         = nullptr;
    void *   fn_ptr            = nullptr;
    uint32_t num_ctas          = 8;
    int64_t  max_ne            = INT32_MAX;
    int64_t  max_nrows         = 0;  // 0 = unrestricted
    bool     require_zero_bias = false;
};

struct aot_bundle {
    aot_loaded_kernel slots[AOT_SLOT_COUNT];

    void close_handles() {
        std::set<void *> unique_handles;
        for (size_t i = 0; i < AOT_SLOT_COUNT; ++i) {
            if (slots[i].dl_handle != nullptr) {
                unique_handles.insert(slots[i].dl_handle);
            }
            slots[i] = {};
        }
        for (void * h : unique_handles) {
            dlclose(h);
        }
    }
};

struct aot_parsed_entry {
    aot_slot_id slot;
    std::string id;
    std::string art_path;
    std::string format;
    std::string symbol;
    uint32_t    num_ctas          = 8;
    int64_t     max_ne            = INT32_MAX;
    int64_t     max_nrows         = 0;
    bool        require_zero_bias = false;
};

void promote_libspert_global_once() {
#if defined(GGML_FLAGOS_SPACEMIT_SPERT)
    static std::once_flag once;
    std::call_once(once, [] {
        if (dlopen("libspert.so.1", RTLD_NOW | RTLD_GLOBAL | RTLD_NOLOAD) == nullptr) {
            (void) dlopen("libspert.so", RTLD_NOW | RTLD_GLOBAL | RTLD_NOLOAD);
        }
    });
#endif
}

bool parse_and_verify_manifest(const std::string & manifest_path, bool allow_host_mock,
                               std::vector<aot_parsed_entry> * out_entries, std::string * err) {
    out_entries->clear();
    std::vector<uint8_t> raw;
    if (!read_file_bytes(manifest_path, 4 * 1024 * 1024, &raw, err)) {
        return false;
    }
    const std::string text(reinterpret_cast<const char *>(raw.data()), raw.size());
    json_value        root;
    if (!parse_json(text, &root, err)) {
        return false;
    }
    if (root.kind != json_value::kind_t::object_v) {
        *err = "manifest root must be a JSON object";
        return false;
    }

    int64_t schema_ver = 0;
    if (!req_int(root, "schema_version", &schema_ver, err) || schema_ver != 1) {
        if (err->empty()) {
            *err = "unsupported schema_version " + std::to_string(schema_ver) + " (expected 1)";
        }
        return false;
    }

    const json_value * target = root.get("target");
    if (target == nullptr || target->kind != json_value::kind_t::object_v) {
        *err = "missing or invalid 'target' object";
        return false;
    }
    std::string backend, arch, arch_id;
    int64_t     vbits = 0, ncores = 0;
    if (!req_string(*target, "backend", &backend, err) || !req_string(*target, "arch", &arch, err) ||
        !req_string(*target, "arch_id", &arch_id, err) || !req_int(*target, "vector_bits", &vbits, err) ||
        !req_int(*target, "n_ai_cores", &ncores, err)) {
        return false;
    }
    if (backend != "spacemit" || arch != "a100" || arch_id != "0xA064" || vbits != 1024 || ncores != 8) {
        *err = "manifest target mismatch (got " + backend + "/" + arch + "/" + arch_id + ")";
        return false;
    }

    const json_value * kernels = root.get("kernels");
    if (kernels == nullptr || kernels->kind != json_value::kind_t::array_v || kernels->aval.empty()) {
        *err = "manifest 'kernels' must be a non-empty array";
        return false;
    }

    const std::string     bundle_dir = dirname_of(manifest_path);
    std::set<std::string> seen_ids;
    std::set<aot_slot_id> seen_slots;

    for (size_t idx = 0; idx < kernels->aval.size(); ++idx) {
        const json_value & k = kernels->aval[idx];
        if (k.kind != json_value::kind_t::object_v) {
            *err = "kernels[" + std::to_string(idx) + "] must be an object";
            return false;
        }
        std::string id, op_str, artifact, format, sha_expected, symbol, launch_mode;
        int64_t     num_ctas = 0;
        if (!req_string(k, "id", &id, err) || !req_string(k, "op", &op_str, err) ||
            !req_string(k, "artifact", &artifact, err) || !req_string(k, "format", &format, err) ||
            !req_string(k, "sha256", &sha_expected, err) || !req_string(k, "symbol", &symbol, err) ||
            !req_string(k, "launch_mode", &launch_mode, err) || !req_int(k, "num_ctas", &num_ctas, err)) {
            *err = "kernels[" + std::to_string(idx) + "]: " + *err;
            return false;
        }
        if (id.empty() || !seen_ids.insert(id).second) {
            *err = "invalid or duplicate kernel id '" + id + "'";
            return false;
        }
        if (!is_safe_relative_artifact(artifact)) {
            *err = id + ": unsafe artifact path '" + artifact + "'";
            return false;
        }
        if (!is_valid_c_ident(symbol)) {
            *err = id + ": invalid C symbol name '" + symbol + "'";
            return false;
        }
        if (!is_sha256_hex_string(sha_expected)) {
            *err = id + ": invalid sha256 digest format";
            return false;
        }
        if (launch_mode != "in_launch") {
            *err = id + ": unsupported launch_mode '" + launch_mode + "' (expected 'in_launch')";
            return false;
        }
        if (num_ctas < 1 || num_ctas > 8) {
            *err = id + ": num_ctas out of range (" + std::to_string(num_ctas) + ")";
            return false;
        }

        const bool is_riscv_fmt = format == "elf64-riscv";
        const bool is_mock_fmt  = format == "host-test-so";
        if (!is_riscv_fmt && !(allow_host_mock && is_mock_fmt)) {
            *err = id + ": unsupported artifact format '" + format + "'";
            return false;
        }

        // Validate contract and map (op, unary_op) -> slot.
        const json_value * contract = k.get("contract");
        if (contract == nullptr || contract->kind != json_value::kind_t::object_v) {
            *err = id + ": missing or invalid 'contract' object";
            return false;
        }
        std::string dtype_dst;
        bool        contiguous = false, same_shape = false;
        int64_t     max_ne = 0;
        if (!req_string(*contract, "dtype_dst", &dtype_dst, err) ||
            !req_bool(*contract, "contiguous", &contiguous, err) ||
            !req_bool(*contract, "same_shape", &same_shape, err) ||
            !req_int(*contract, "max_ne", &max_ne, err)) {
            *err = id + ": contract: " + *err;
            return false;
        }
        if (dtype_dst != "f32" || !contiguous || !same_shape || max_ne <= 0 || max_ne > INT32_MAX) {
            *err = id + ": unsupported contract constraints";
            return false;
        }
        const json_value * dtype_src = contract->get("dtype_src");
        if (dtype_src == nullptr || dtype_src->kind != json_value::kind_t::array_v) {
            *err = id + ": missing contract.dtype_src array";
            return false;
        }

        aot_slot_id slot              = AOT_SLOT_COUNT;
        size_t      expected_srcs     = 0;
        bool        require_zero_bias = false;
        int64_t     max_nrows         = 0;
        if (op_str == "ADD") {
            slot          = AOT_SLOT_ADD;
            expected_srcs = 2;
        } else if (op_str == "MUL") {
            slot          = AOT_SLOT_MUL;
            expected_srcs = 2;
        } else if (op_str == "SCALE") {
            slot          = AOT_SLOT_SCALE;
            expected_srcs = 1;
            if (!req_bool(*contract, "require_zero_bias", &require_zero_bias, err) || !require_zero_bias) {
                *err = id + ": SCALE contract must set require_zero_bias=true";
                return false;
            }
        } else if (op_str == "CLAMP") {
            slot          = AOT_SLOT_CLAMP;
            expected_srcs = 1;
        } else if (op_str == "UNARY") {
            expected_srcs = 1;
            std::string uop;
            if (!req_string(*contract, "unary_op", &uop, err)) {
                *err = id + ": UNARY contract missing unary_op";
                return false;
            }
            if (uop == "silu") {
                slot = AOT_SLOT_SILU;
            } else if (uop == "sigmoid") {
                slot = AOT_SLOT_SIGMOID;
            } else {
                *err = id + ": unsupported unary_op '" + uop + "'";
                return false;
            }
        } else {
            *err = id + ": unsupported op '" + op_str + "'";
            return false;
        }

        if (const json_value * mr = contract->get("max_nrows")) {
            if (mr->kind != json_value::kind_t::int_v || mr->ival < 0) {
                *err = id + ": invalid contract.max_nrows";
                return false;
            }
            max_nrows = mr->ival;
        }

        if (dtype_src->aval.size() != expected_srcs) {
            *err = id + ": contract.dtype_src length mismatch";
            return false;
        }
        for (const json_value & dt : dtype_src->aval) {
            if (dt.kind != json_value::kind_t::string_v || dt.sval != "f32") {
                *err = id + ": only f32 source dtype is supported";
                return false;
            }
        }
        if (!seen_slots.insert(slot).second) {
            *err = id + ": duplicate kernel for op slot";
            return false;
        }

        // Strict ABI args validation.
        const json_value * args_v = k.get("args");
        if (args_v == nullptr || args_v->kind != json_value::kind_t::array_v || args_v->aval.empty()) {
            *err = id + ": missing or empty 'args' array";
            return false;
        }
        std::vector<std::pair<std::string, std::string>> got_args;
        got_args.reserve(args_v->aval.size());
        for (const json_value & a : args_v->aval) {
            if (a.kind != json_value::kind_t::object_v) {
                *err = id + ": arg entry must be an object";
                return false;
            }
            std::string role, kind;
            if (!req_string(a, "role", &role, err) || !req_string(a, "kind", &kind, err)) {
                *err = id + ": arg: " + *err;
                return false;
            }
            if (!is_known_arg_role(role)) {
                *err = id + ": unknown arg role '" + role + "'";
                return false;
            }
            if (!is_known_arg_kind(kind)) {
                *err = id + ": unknown arg kind '" + kind + "'";
                return false;
            }
            got_args.emplace_back(std::move(role), std::move(kind));
        }
        if (!match_expected_args(slot, got_args, err)) {
            *err = id + ": " + *err;
            return false;
        }

        // Read artifact, verify SHA-256 and binary format header.
        const std::string    art_path = bundle_dir + "/" + artifact;
        std::vector<uint8_t> art_bytes;
        if (!read_file_bytes(art_path, 64 * 1024 * 1024, &art_bytes, err)) {
            *err = id + ": " + *err;
            return false;
        }
        const std::string got_sha = sha256_hex(art_bytes.data(), art_bytes.size());
        if (got_sha != sha_expected) {
            *err = id + ": SHA-256 mismatch (expected " + sha_expected + ", got " + got_sha + ")";
            return false;
        }
        if (is_riscv_fmt) {
            if (!verify_elf64_riscv(art_bytes, err)) {
                *err = id + ": " + *err;
                return false;
            }
        } else {
            if (!verify_host_mock_binary(art_bytes, err)) {
                *err = id + ": " + *err;
                return false;
            }
        }

        aot_parsed_entry e;
        e.slot              = slot;
        e.id                = id;
        e.art_path          = art_path;
        e.format            = format;
        e.symbol            = symbol;
        e.num_ctas          = static_cast<uint32_t>(num_ctas);
        e.max_ne            = max_ne;
        e.max_nrows         = max_nrows;
        e.require_zero_bias = require_zero_bias;
        out_entries->push_back(std::move(e));
    }
    return true;
}

bool open_bundle_symbols(const std::vector<aot_parsed_entry> & entries, aot_bundle * out, std::string * err) {
    out->close_handles();
    promote_libspert_global_once();

    std::map<std::string, void *> opened_by_path;
    for (const aot_parsed_entry & e : entries) {
        void * handle = nullptr;
        auto   it     = opened_by_path.find(e.art_path);
        if (it != opened_by_path.end()) {
            handle = it->second;
        } else {
            handle = dlopen(e.art_path.c_str(), RTLD_NOW | RTLD_LOCAL);
            if (handle == nullptr) {
                const char * dl_err = dlerror();
                *err = e.id + ": dlopen failed: " + (dl_err != nullptr ? std::string(dl_err) : std::string("unknown"));
                out->close_handles();
                return false;
            }
            opened_by_path[e.art_path] = handle;
        }
        dlerror();
        void * sym = dlsym(handle, e.symbol.c_str());
        if (sym == nullptr) {
            const char * dl_err = dlerror();
            *err = e.id + ": missing symbol '" + e.symbol + "' (" +
                   (dl_err != nullptr ? std::string(dl_err) : std::string("not found")) + ")";
            out->close_handles();
            return false;
        }
        aot_loaded_kernel & slot = out->slots[e.slot];
        slot.present             = true;
        slot.dl_handle           = handle;
        slot.fn_ptr              = sym;
        slot.num_ctas            = e.num_ctas;
        slot.max_ne              = e.max_ne;
        slot.max_nrows           = e.max_nrows;
        slot.require_zero_bias   = e.require_zero_bias;
    }
    return true;
}

// ---------------------------------------------------------------------------
// Global switch & loaded bundle state (reset cleanly via spacemit_switches_reset)
// ---------------------------------------------------------------------------

std::mutex            g_aot_mutex;
std::string           g_aot_host_dir;
std::string           g_aot_last_env_key;
bool                  g_aot_has_loaded_env = false;
aot_bundle            g_aot_bundle;
std::atomic<uint32_t> g_aot_seen_gen{ 0 };
std::atomic<uint32_t> g_aot_active_mask{ 0 };  // intersection of requested env bits and loaded bundle slots

std::atomic<uint64_t> g_aot_calls[AOT_SLOT_COUNT];

bool allow_host_mock_from_env() {
#if defined(GGML_FLAGOS_SPACEMIT_HOST_TEST_DEVICE)
    const char * v = std::getenv("FLAGOS_SPACEMIT_AOT_ALLOW_HOST_MOCK");
    return v != nullptr && std::strcmp(v, "0") != 0 && *v != '\0';
#else
    return false;
#endif
}

std::string resolve_manifest_path(const std::string & host_dir) {
    const char * sp_dir = std::getenv("GGML_FLAGOS_SPACEMIT_KERNEL_DIR");
    if (sp_dir != nullptr && *sp_dir != '\0') {
        const std::string base(sp_dir);
        const std::string direct = base + "/manifest.json";
        if (file_exists(direct)) {
            return direct;
        }
        return base + "/spacemit/a100/manifest.json";
    }
    const char * kdir = std::getenv("GGML_FLAGOS_KERNEL_DIR");
    if (kdir != nullptr && *kdir != '\0') {
        return std::string(kdir) + "/spacemit/a100/manifest.json";
    }
    if (!host_dir.empty()) {
        const std::string parent = host_dir + "/../share/ggml/flagos/spacemit/a100/manifest.json";
        if (file_exists(parent)) {
            return parent;
        }
        const std::string local = host_dir + "/share/ggml/flagos/spacemit/a100/manifest.json";
        if (file_exists(local)) {
            return local;
        }
    }
    return "";
}

uint32_t parse_aot_env_mask() {
    const char * raw = std::getenv("FLAGOS_SPACEMIT_AOT");
    if (raw == nullptr || *raw == '\0') {
        return 0;
    }
    std::string s(raw);
    std::transform(s.begin(), s.end(), s.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (s == "off" || s == "0" || s == "none") {
        return 0;
    }

    uint32_t mask = 0;
    size_t   pos  = 0;
    while (pos < s.size()) {
        const size_t comma = s.find(',', pos);
        std::string  tok   = s.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
        while (!tok.empty() && std::isspace(static_cast<unsigned char>(tok.front()))) {
            tok.erase(tok.begin());
        }
        while (!tok.empty() && std::isspace(static_cast<unsigned char>(tok.back()))) {
            tok.pop_back();
        }
        if (tok == "all") {
            mask |= AOT_ALL_MASK;
        } else if (tok == "add") {
            mask |= AOT_BIT_ADD;
        } else if (tok == "mul") {
            mask |= AOT_BIT_MUL;
        } else if (tok == "scale") {
            mask |= AOT_BIT_SCALE;
        } else if (tok == "clamp") {
            mask |= AOT_BIT_CLAMP;
        } else if (tok == "silu") {
            mask |= AOT_BIT_SILU;
        } else if (tok == "sigmoid") {
            mask |= AOT_BIT_SIGMOID;
        } else if (tok == "silu_all") {
            mask |= AOT_BIT_SILU | AOT_BIT_SILU_ALL;
        } else if (tok == "sigmoid_all") {
            mask |= AOT_BIT_SIGMOID | AOT_BIT_SIGMOID_ALL;
        } else if (tok == "off" || tok == "none" || tok == "0") {
            mask = 0;
        } else if (!tok.empty()) {
            GGML_LOG_WARN("FlagOS SpacemiT AOT: ignoring unknown FLAGOS_SPACEMIT_AOT token '%s'\n", tok.c_str());
        }
        if (comma == std::string::npos) {
            break;
        }
        pos = comma + 1;
    }
    return mask;
}

std::string current_aot_env_key() {
    auto env_str = [](const char * name) -> std::string {
        const char * v = std::getenv(name);
        return v != nullptr ? std::string(v) : std::string();
    };
    return env_str("FLAGOS_SPACEMIT_AOT") + "\x1f" + env_str("GGML_FLAGOS_SPACEMIT_KERNEL_DIR") + "\x1f" +
           env_str("GGML_FLAGOS_KERNEL_DIR") + "\x1f" + (allow_host_mock_from_env() ? "1" : "0");
}

void reload_if_needed() {
    const uint32_t gen = spacemit_switches_generation();
    if (g_aot_seen_gen.load(std::memory_order_acquire) == gen) {
        return;
    }

    std::lock_guard<std::mutex> lock(g_aot_mutex);
    if (g_aot_seen_gen.load(std::memory_order_relaxed) == gen) {
        return;
    }

    const std::string env_key = current_aot_env_key();
    if (g_aot_has_loaded_env && env_key == g_aot_last_env_key) {
        g_aot_seen_gen.store(gen, std::memory_order_release);
        return;
    }
    g_aot_last_env_key   = env_key;
    g_aot_has_loaded_env = true;

    g_aot_bundle.close_handles();
    g_aot_active_mask.store(0, std::memory_order_relaxed);

    const uint32_t req_mask = parse_aot_env_mask();
    if (req_mask == 0) {
        g_aot_seen_gen.store(gen, std::memory_order_release);
        return;
    }

    const std::string manifest_path = resolve_manifest_path(g_aot_host_dir);
    if (manifest_path.empty() || !file_exists(manifest_path)) {
        GGML_LOG_WARN("FlagOS SpacemiT AOT: requested by FLAGOS_SPACEMIT_AOT but manifest not found (%s); staying native\n",
                      manifest_path.empty() ? "no kernel dir configured" : manifest_path.c_str());
        g_aot_seen_gen.store(gen, std::memory_order_release);
        return;
    }

    const bool                    allow_mock = allow_host_mock_from_env();
    std::vector<aot_parsed_entry> entries;
    std::string                   err;
    if (!parse_and_verify_manifest(manifest_path, allow_mock, &entries, &err)) {
        GGML_LOG_WARN("FlagOS SpacemiT AOT: rejected manifest %s: %s\n", manifest_path.c_str(), err.c_str());
        g_aot_seen_gen.store(gen, std::memory_order_release);
        return;
    }

    // On non-riscv64 hosts, elf64-riscv .so artifacts cannot be dlopened natively.
#if !defined(__riscv)
    const bool has_riscv_elf = std::any_of(
        entries.begin(), entries.end(), [](const aot_parsed_entry & e) { return e.format == "elf64-riscv"; });
    if (has_riscv_elf) {
        GGML_LOG_WARN("FlagOS SpacemiT AOT: elf64-riscv bundle %s cannot be dlopened on non-riscv64 host; staying native\n",
                      manifest_path.c_str());
        g_aot_seen_gen.store(gen, std::memory_order_release);
        return;
    }
#endif

    if (!open_bundle_symbols(entries, &g_aot_bundle, &err)) {
        GGML_LOG_WARN("FlagOS SpacemiT AOT: failed to load bundle %s: %s\n", manifest_path.c_str(), err.c_str());
        g_aot_seen_gen.store(gen, std::memory_order_release);
        return;
    }

    uint32_t loaded_mask = 0;
    for (size_t i = 0; i < AOT_SLOT_COUNT; ++i) {
        if (g_aot_bundle.slots[i].present) {
            loaded_mask |= (1u << i);
        }
    }
    uint32_t active = req_mask & loaded_mask;
    if ((active & AOT_BIT_SILU) != 0 && (req_mask & AOT_BIT_SILU_ALL) != 0) {
        active |= AOT_BIT_SILU_ALL;
    }
    if ((active & AOT_BIT_SIGMOID) != 0 && (req_mask & AOT_BIT_SIGMOID_ALL) != 0) {
        active |= AOT_BIT_SIGMOID_ALL;
    }

    g_aot_active_mask.store(active, std::memory_order_relaxed);
    g_aot_seen_gen.store(gen, std::memory_order_release);
    GGML_LOG_INFO("FlagOS SpacemiT AOT: loaded %zu kernel(s) from %s (active_mask=0x%x)\n", entries.size(),
                  manifest_path.c_str(), active);
}

inline uint32_t active_mask_fast() {
    reload_if_needed();
    return g_aot_active_mask.load(std::memory_order_relaxed);
}

bool contiguous_f32_ne_ok(const ggml_tensor * t, int64_t max_ne) {
    const int64_t ne = ggml_nelements(t);
    return t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) && ne > 0 && ne <= max_ne;
}

bool binary_aot_supported(const ggml_tensor * op, aot_slot_id slot) {
    if ((active_mask_fast() & (1u << slot)) == 0) {
        return false;
    }
    const aot_loaded_kernel & k = g_aot_bundle.slots[slot];
    if (!k.present || k.fn_ptr == nullptr) {
        return false;
    }
    const ggml_tensor * a = op->src[0];
    const ggml_tensor * b = op->src[1];
    if (a == nullptr || b == nullptr) {
        return false;
    }
    if (!ggml_are_same_shape(a, b) || !ggml_are_same_shape(a, op)) {
        return false;
    }
    if (!contiguous_f32_ne_ok(op, k.max_ne) || !ggml_is_contiguous(a) || !ggml_is_contiguous(b) ||
        a->type != GGML_TYPE_F32 || b->type != GGML_TYPE_F32) {
        return false;
    }
    if (k.max_nrows > 0 && ggml_nrows(op) > k.max_nrows) {
        return false;
    }
    return true;
}

bool unary_aot_supported(const ggml_tensor * op, aot_slot_id slot, uint32_t all_rows_bit) {
    const uint32_t mask = active_mask_fast();
    if ((mask & (1u << slot)) == 0) {
        return false;
    }
    const aot_loaded_kernel & k = g_aot_bundle.slots[slot];
    if (!k.present || k.fn_ptr == nullptr) {
        return false;
    }
    const ggml_tensor * a = op->src[0];
    if (a == nullptr || !ggml_are_same_shape(a, op) || a->type != GGML_TYPE_F32 || !ggml_is_contiguous(a) ||
        !contiguous_f32_ne_ok(op, k.max_ne)) {
        return false;
    }
    if (k.max_nrows > 0 && (mask & all_rows_bit) == 0 && ggml_nrows(op) > k.max_nrows) {
        return false;
    }
    return true;
}

}  // namespace

void spacemit_aot_set_host_dir(const char * dir) {
    std::lock_guard<std::mutex> lock(g_aot_mutex);
    g_aot_host_dir = dir != nullptr ? std::string(dir) : std::string();
}

void spacemit_aot_read_switch() {
    reload_if_needed();
}

bool spacemit_aot_is_active() {
    return (active_mask_fast() & AOT_ALL_MASK) != 0;
}

void spacemit_aot_paths_take(uint64_t * add, uint64_t * mul, uint64_t * scale, uint64_t * clamp, uint64_t * silu,
                             uint64_t * sigmoid) {
    if (add != nullptr)     *add     = g_aot_calls[AOT_SLOT_ADD].exchange(0);
    if (mul != nullptr)     *mul     = g_aot_calls[AOT_SLOT_MUL].exchange(0);
    if (scale != nullptr)   *scale   = g_aot_calls[AOT_SLOT_SCALE].exchange(0);
    if (clamp != nullptr)   *clamp   = g_aot_calls[AOT_SLOT_CLAMP].exchange(0);
    if (silu != nullptr)    *silu    = g_aot_calls[AOT_SLOT_SILU].exchange(0);
    if (sigmoid != nullptr) *sigmoid = g_aot_calls[AOT_SLOT_SIGMOID].exchange(0);
}

bool spacemit_aot_validate_manifest_file(const char * manifest_path, bool allow_host_mock, char * err_buf,
                                         size_t err_buf_size) {
    if (err_buf != nullptr && err_buf_size > 0) {
        err_buf[0] = '\0';
    }
    if (manifest_path == nullptr || *manifest_path == '\0') {
        if (err_buf != nullptr && err_buf_size > 0) {
            std::snprintf(err_buf, err_buf_size, "empty manifest path");
        }
        return false;
    }
    std::vector<aot_parsed_entry> entries;
    std::string                   err;
    if (!parse_and_verify_manifest(manifest_path, allow_host_mock, &entries, &err)) {
        if (err_buf != nullptr && err_buf_size > 0) {
            std::snprintf(err_buf, err_buf_size, "%s", err.c_str());
        }
        return false;
    }

    const bool can_dlopen = allow_host_mock
#if defined(__riscv)
                            || true
#endif
        ;
    if (can_dlopen) {
        const bool all_dlopenable = std::all_of(entries.begin(), entries.end(), [&](const aot_parsed_entry & e) {
#if defined(__riscv)
            return e.format == "elf64-riscv" || (allow_host_mock && e.format == "host-test-so");
#else
            return e.format == "host-test-so";
#endif
        });
        if (all_dlopenable) {
            aot_bundle tmp;
            const bool ok = open_bundle_symbols(entries, &tmp, &err);
            tmp.close_handles();
            if (!ok) {
                if (err_buf != nullptr && err_buf_size > 0) {
                    std::snprintf(err_buf, err_buf_size, "%s", err.c_str());
                }
                return false;
            }
        }
    }
    return true;
}

bool spacemit_aot_add_f32_supported(const ggml_tensor * op) {
    return binary_aot_supported(op, AOT_SLOT_ADD);
}

bool spacemit_aot_mul_f32_supported(const ggml_tensor * op) {
    return binary_aot_supported(op, AOT_SLOT_MUL);
}

bool spacemit_aot_scale_f32_supported(const ggml_tensor * op) {
    if (!unary_aot_supported(op, AOT_SLOT_SCALE, 0)) {
        return false;
    }
    float bias = 0.0f;
    std::memcpy(&bias, (const float *) op->op_params + 1, sizeof(float));
    return bias == 0.0f;
}

bool spacemit_aot_clamp_f32_supported(const ggml_tensor * op) {
    return unary_aot_supported(op, AOT_SLOT_CLAMP, 0);
}

bool spacemit_aot_silu_f32_supported(const ggml_tensor * op) {
    return ggml_get_unary_op(op) == GGML_UNARY_OP_SILU && unary_aot_supported(op, AOT_SLOT_SILU, AOT_BIT_SILU_ALL);
}

bool spacemit_aot_sigmoid_f32_supported(const ggml_tensor * op) {
    return ggml_get_unary_op(op) == GGML_UNARY_OP_SIGMOID &&
           unary_aot_supported(op, AOT_SLOT_SIGMOID, AOT_BIT_SIGMOID_ALL);
}

bool spacemit_kernel_add_f32_aot(const spacemit_tile * tile, ggml_tensor * dst) {
    const aot_loaded_kernel & k   = g_aot_bundle.slots[AOT_SLOT_ADD];
    void *                    ctx = spacemit_current_spert_ctx();
    if (!k.present || k.fn_ptr == nullptr || ctx == nullptr || tile->nth == 0 || tile->nth > k.num_ctas) {
        return false;
    }
    const int64_t ne = ggml_nelements(dst);
    if (ne <= 0 || ne > k.max_ne) {
        return false;
    }
    MemRef0D ma{ dst->src[0]->data, dst->src[0]->data, 0 };
    MemRef0D mb{ dst->src[1]->data, dst->src[1]->data, 0 };
    MemRef0D mo{ dst->data, dst->data, 0 };
    auto     fn = reinterpret_cast<fn_add_tt_t>(k.fn_ptr);
    fn(ctx, 0, &ma, 0, &mb, 0, &mo, 1.0f, static_cast<int32_t>(ne), static_cast<int32_t>(tile->nth), 1, 1);
    if (tile->ith == 0) {
        g_aot_calls[AOT_SLOT_ADD].fetch_add(1, std::memory_order_relaxed);
    }
    return true;
}

bool spacemit_kernel_mul_f32_aot(const spacemit_tile * tile, ggml_tensor * dst) {
    const aot_loaded_kernel & k   = g_aot_bundle.slots[AOT_SLOT_MUL];
    void *                    ctx = spacemit_current_spert_ctx();
    if (!k.present || k.fn_ptr == nullptr || ctx == nullptr || tile->nth == 0 || tile->nth > k.num_ctas) {
        return false;
    }
    const int64_t ne = ggml_nelements(dst);
    if (ne <= 0 || ne > k.max_ne) {
        return false;
    }
    MemRef0D ma{ dst->src[0]->data, dst->src[0]->data, 0 };
    MemRef0D mb{ dst->src[1]->data, dst->src[1]->data, 0 };
    MemRef0D mo{ dst->data, dst->data, 0 };
    auto     fn = reinterpret_cast<fn_bin_tt_t>(k.fn_ptr);
    fn(ctx, 0, &ma, 0, &mb, 0, &mo, static_cast<int32_t>(ne), static_cast<int32_t>(tile->nth), 1, 1);
    if (tile->ith == 0) {
        g_aot_calls[AOT_SLOT_MUL].fetch_add(1, std::memory_order_relaxed);
    }
    return true;
}

bool spacemit_kernel_scale_f32_aot(const spacemit_tile * tile, ggml_tensor * dst) {
    const aot_loaded_kernel & k   = g_aot_bundle.slots[AOT_SLOT_SCALE];
    void *                    ctx = spacemit_current_spert_ctx();
    if (!k.present || k.fn_ptr == nullptr || ctx == nullptr || tile->nth == 0 || tile->nth > k.num_ctas) {
        return false;
    }
    const int64_t ne = ggml_nelements(dst);
    if (ne <= 0 || ne > k.max_ne) {
        return false;
    }
    float scale = 0.0f;
    std::memcpy(&scale, dst->op_params, sizeof(float));
    MemRef0D ma{ dst->src[0]->data, dst->src[0]->data, 0 };
    MemRef0D mo{ dst->data, dst->data, 0 };
    auto     fn = reinterpret_cast<fn_scale_t>(k.fn_ptr);
    fn(ctx, 0, &ma, 0, &mo, scale, static_cast<int32_t>(ne), static_cast<int32_t>(tile->nth), 1, 1);
    if (tile->ith == 0) {
        g_aot_calls[AOT_SLOT_SCALE].fetch_add(1, std::memory_order_relaxed);
    }
    return true;
}

bool spacemit_kernel_clamp_f32_aot(const spacemit_tile * tile, ggml_tensor * dst) {
    const aot_loaded_kernel & k   = g_aot_bundle.slots[AOT_SLOT_CLAMP];
    void *                    ctx = spacemit_current_spert_ctx();
    if (!k.present || k.fn_ptr == nullptr || ctx == nullptr || tile->nth == 0 || tile->nth > k.num_ctas) {
        return false;
    }
    const int64_t ne = ggml_nelements(dst);
    if (ne <= 0 || ne > k.max_ne) {
        return false;
    }
    float mn = 0.0f, mx = 0.0f;
    std::memcpy(&mn, (const float *) dst->op_params + 0, sizeof(float));
    std::memcpy(&mx, (const float *) dst->op_params + 1, sizeof(float));
    MemRef0D ma{ dst->src[0]->data, dst->src[0]->data, 0 };
    MemRef0D mo{ dst->data, dst->data, 0 };
    auto     fn = reinterpret_cast<fn_clamp_t>(k.fn_ptr);
    fn(ctx, 0, &ma, 0, &mo, mn, mx, static_cast<int32_t>(ne), static_cast<int32_t>(tile->nth), 1, 1);
    if (tile->ith == 0) {
        g_aot_calls[AOT_SLOT_CLAMP].fetch_add(1, std::memory_order_relaxed);
    }
    return true;
}

bool spacemit_kernel_silu_f32_aot(const spacemit_tile * tile, ggml_tensor * dst) {
    const aot_loaded_kernel & k   = g_aot_bundle.slots[AOT_SLOT_SILU];
    void *                    ctx = spacemit_current_spert_ctx();
    if (!k.present || k.fn_ptr == nullptr || ctx == nullptr || tile->nth == 0 || tile->nth > k.num_ctas) {
        return false;
    }
    const int64_t ne = ggml_nelements(dst);
    if (ne <= 0 || ne > k.max_ne) {
        return false;
    }
    MemRef0D ma{ dst->src[0]->data, dst->src[0]->data, 0 };
    MemRef0D mo{ dst->data, dst->data, 0 };
    auto     fn = reinterpret_cast<fn_unary_t>(k.fn_ptr);
    fn(ctx, 0, &ma, 0, &mo, static_cast<int32_t>(ne), static_cast<int32_t>(tile->nth), 1, 1);
    if (tile->ith == 0) {
        g_aot_calls[AOT_SLOT_SILU].fetch_add(1, std::memory_order_relaxed);
    }
    return true;
}

bool spacemit_kernel_sigmoid_f32_aot(const spacemit_tile * tile, ggml_tensor * dst) {
    const aot_loaded_kernel & k   = g_aot_bundle.slots[AOT_SLOT_SIGMOID];
    void *                    ctx = spacemit_current_spert_ctx();
    if (!k.present || k.fn_ptr == nullptr || ctx == nullptr || tile->nth == 0 || tile->nth > k.num_ctas) {
        return false;
    }
    const int64_t ne = ggml_nelements(dst);
    if (ne <= 0 || ne > k.max_ne) {
        return false;
    }
    MemRef0D ma{ dst->src[0]->data, dst->src[0]->data, 0 };
    MemRef0D mo{ dst->data, dst->data, 0 };
    auto     fn = reinterpret_cast<fn_unary_t>(k.fn_ptr);
    fn(ctx, 0, &ma, 0, &mo, static_cast<int32_t>(ne), static_cast<int32_t>(tile->nth), 1, 1);
    if (tile->ith == 0) {
        g_aot_calls[AOT_SLOT_SIGMOID].fetch_add(1, std::memory_order_relaxed);
    }
    return true;
}
