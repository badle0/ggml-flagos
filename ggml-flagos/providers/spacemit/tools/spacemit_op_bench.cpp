// Portable cold-DRAM per-op micro-benchmark for head-to-head comparison between
// FlagOS:SpacemiT:0 and SPACEMIT0 (mtmd-backend) using public ggml C APIs only.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace {

using steady_clock = std::chrono::steady_clock;

struct bench_config {
    std::string           backend_name;
    int                   n_threads    = 8;
    std::set<std::string> suites       = { "mm", "mmid", "fa", "gdn", "elem", "repack" };
    int                   cold_mb      = 32;
    int                   warmup       = 5;
    int                   iters        = 25;
    int                   chain        = 1;
    bool                  verify       = false;
    bool                  quick        = false;
    bool                  list_devices = false;
    std::string           jsonl_path;
    std::string           filter;
};

struct case_result {
    std::string backend;
    std::string suite;
    std::string name;
    std::string op;
    std::string type;
    std::string shape;
    bool        supported   = false;
    int         cold_mb     = 0;
    int         n_ring      = 1;
    int         chain       = 1;
    int         iters       = 0;
    double      median_us   = 0.0;
    double      min_us      = 0.0;
    double      max_us      = 0.0;
    double      iqr_us      = 0.0;
    double      gflops      = 0.0;
    double      gbps        = 0.0;
    bool        has_verify  = false;
    double      nmse        = 0.0;
    double      max_abs_err = 0.0;
    std::string note;
};

static size_t align_up(size_t n, size_t align) {
    if (align <= 1) {
        return n;
    }
    return ((n + align - 1) / align) * align;
}

static bool is_view_or_empty_op(enum ggml_op op) {
    switch (op) {
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
            return true;
        default:
            return false;
    }
}

static bool all_nodes_supported(ggml_backend_dev_t dev, ggml_cgraph * gf) {
    const int n = ggml_graph_n_nodes(gf);
    for (int i = 0; i < n; ++i) {
        ggml_tensor * node = ggml_graph_node(gf, i);
        if (node == nullptr || is_view_or_empty_op(node->op)) {
            continue;
        }
        if (!ggml_backend_dev_supports_op(dev, node)) {
            return false;
        }
    }
    return true;
}

// Allocate all non-view tensors in `ctx` into a single backend buffer whose usage
// is set BEFORE ggml_backend_tensor_alloc() (and therefore before init_tensor()).
// This matches llama.cpp and prevents SPACEMIT0 from treating compute F32 leaves
// as repacked F32 weights while ensuring weight leaves are repacked properly.
static ggml_backend_buffer_t alloc_ctx_tensors_with_usage(
        ggml_context *               ctx,
        ggml_backend_buffer_type_t   buft,
        enum ggml_backend_buffer_usage usage) {
    const size_t align = std::max<size_t>(ggml_backend_buft_get_alignment(buft), 64);
    size_t       total = 0;
    int          count = 0;
    for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
        if (t->view_src != nullptr) {
            continue;
        }
        const size_t sz = ggml_backend_buft_get_alloc_size(buft, t);
        total           = align_up(total, align) + std::max<size_t>(sz, 1);
        ++count;
    }
    if (count == 0) {
        return nullptr;
    }
    total = align_up(std::max<size_t>(total, 64), align);

    ggml_backend_buffer_t buf = ggml_backend_buft_alloc_buffer(buft, total);
    if (buf == nullptr) {
        return nullptr;
    }
    ggml_backend_buffer_set_usage(buf, usage);

    uint8_t * base   = reinterpret_cast<uint8_t *>(ggml_backend_buffer_get_base(buf));
    size_t    offset = 0;
    for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
        if (t->view_src != nullptr) {
            continue;
        }
        offset          = align_up(offset, align);
        const size_t sz = ggml_backend_buft_get_alloc_size(buft, t);
        if (ggml_backend_tensor_alloc(buf, t, base + offset) != GGML_STATUS_SUCCESS) {
            ggml_backend_buffer_free(buf);
            return nullptr;
        }
        offset += std::max<size_t>(sz, 1);
    }
    return buf;
}

static ggml_context * make_meta_ctx(size_t n_tensors, size_t extra_bytes = 0) {
    const size_t mem_size = ggml_tensor_overhead() * std::max<size_t>(n_tensors, 64) +
                            ggml_graph_overhead_custom(4096, false) + extra_bytes + 65536;
    struct ggml_init_params params = {
        /* .mem_size   = */ mem_size,
        /* .mem_buffer = */ nullptr,
        /* .no_alloc   = */ true,
    };
    return ggml_init(params);
}

static std::vector<float> make_f32(size_t n, uint32_t seed, float lo = -1.0f, float hi = 1.0f) {
    std::mt19937                          rng(seed);
    std::uniform_real_distribution<float> dist(lo, hi);
    std::vector<float>                    out(n);
    for (size_t i = 0; i < n; ++i) {
        out[i] = dist(rng);
    }
    return out;
}

static std::vector<uint8_t> make_tensor_bytes(
        enum ggml_type type,
        int64_t        ne0,
        int64_t        nrows,
        uint32_t       seed,
        float          lo = -1.0f,
        float          hi = 1.0f) {
    const size_t             n_elem = static_cast<size_t>(ne0) * static_cast<size_t>(nrows);
    const std::vector<float> src    = make_f32(n_elem, seed, lo, hi);
    const size_t             row_sz = ggml_row_size(type, ne0);
    std::vector<uint8_t>     dst(row_sz * static_cast<size_t>(nrows), 0);

    if (type == GGML_TYPE_F32) {
        std::memcpy(dst.data(), src.data(), dst.size());
    } else if (type == GGML_TYPE_F16) {
        ggml_fp32_to_fp16_row(src.data(), reinterpret_cast<ggml_fp16_t *>(dst.data()), static_cast<int64_t>(n_elem));
    } else {
        ggml_quantize_chunk(type, src.data(), dst.data(), 0, nrows, ne0, nullptr);
    }
    return dst;
}

static std::vector<uint8_t> make_causal_mask_f16(int64_t n_kv, int64_t n_q) {
    const int64_t          n_past = n_kv - n_q;
    std::vector<ggml_fp16_t> mask(static_cast<size_t>(n_kv * n_q));
    const ggml_fp16_t      zero    = ggml_fp32_to_fp16(0.0f);
    const ggml_fp16_t      neg_inf = ggml_fp32_to_fp16(-std::numeric_limits<float>::infinity());
    for (int64_t i = 0; i < n_q; ++i) {
        const int64_t max_vis = n_past + i;
        for (int64_t j = 0; j < n_kv; ++j) {
            mask[static_cast<size_t>(i * n_kv + j)] = (j <= max_vis) ? zero : neg_inf;
        }
    }
    std::vector<uint8_t> bytes(mask.size() * sizeof(ggml_fp16_t));
    std::memcpy(bytes.data(), mask.data(), bytes.size());
    return bytes;
}

static void summarize_timings(std::vector<double> samples_us, case_result & res, double flops, double bytes) {
    if (samples_us.empty()) {
        return;
    }
    std::sort(samples_us.begin(), samples_us.end());
    const size_t n = samples_us.size();
    auto         pct = [&](double p) -> double {
        const double idx = p * static_cast<double>(n - 1);
        const size_t lo  = static_cast<size_t>(std::floor(idx));
        const size_t hi  = std::min(n - 1, lo + 1);
        const double f   = idx - static_cast<double>(lo);
        return samples_us[lo] * (1.0 - f) + samples_us[hi] * f;
    };
    res.min_us    = samples_us.front();
    res.max_us    = samples_us.back();
    res.median_us = pct(0.5);
    res.iqr_us    = pct(0.75) - pct(0.25);
    if (res.median_us > 0.0) {
        res.gflops = flops > 0.0 ? (flops / (res.median_us * 1e3)) : 0.0;
        res.gbps   = bytes > 0.0 ? (bytes / (res.median_us * 1e3)) : 0.0;
    }
}

static void tensor_to_f32(const ggml_tensor * t, const std::vector<uint8_t> & raw, std::vector<float> & out) {
    const int64_t ne0   = t->ne[0];
    const int64_t nrows = ggml_nrows(t);
    out.resize(static_cast<size_t>(ne0) * static_cast<size_t>(nrows));
    if (t->type == GGML_TYPE_F32) {
        std::memcpy(out.data(), raw.data(), out.size() * sizeof(float));
    } else if (t->type == GGML_TYPE_F16) {
        ggml_fp16_to_fp32_row(reinterpret_cast<const ggml_fp16_t *>(raw.data()), out.data(), ne0 * nrows);
    } else if (t->type == GGML_TYPE_I32) {
        const int32_t * p = reinterpret_cast<const int32_t *>(raw.data());
        for (size_t i = 0; i < out.size(); ++i) {
            out[i] = static_cast<float>(p[i]);
        }
    } else {
        const struct ggml_type_traits * traits = ggml_get_type_traits(t->type);
        const size_t                    row_sz = ggml_row_size(t->type, ne0);
        for (int64_t r = 0; r < nrows; ++r) {
            traits->to_float(raw.data() + static_cast<size_t>(r) * row_sz,
                             out.data() + static_cast<size_t>(r) * static_cast<size_t>(ne0), ne0);
        }
    }
}

static void compute_error_metrics(
        const ggml_tensor *          t_ref,
        const std::vector<uint8_t> & raw_target,
        const std::vector<uint8_t> & raw_ref,
        double &                     nmse_out,
        double &                     max_abs_out) {
    std::vector<float> a, b;
    tensor_to_f32(t_ref, raw_target, a);
    tensor_to_f32(t_ref, raw_ref, b);
    double num     = 0.0;
    double den     = 0.0;
    double max_abs = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
            nmse_out    = std::numeric_limits<double>::infinity();
            max_abs_out = std::numeric_limits<double>::infinity();
            return;
        }
        const double diff = static_cast<double>(a[i]) - static_cast<double>(b[i]);
        num += diff * diff;
        den += static_cast<double>(b[i]) * static_cast<double>(b[i]);
        max_abs = std::max(max_abs, std::abs(diff));
    }
    nmse_out    = den > 0.0 ? (num / den) : num;
    max_abs_out = max_abs;
}

static std::string json_escape(const std::string & s) {
    std::ostringstream oss;
    for (char c : s) {
        switch (c) {
            case '"':  oss << "\\\""; break;
            case '\\': oss << "\\\\"; break;
            case '\n': oss << "\\n"; break;
            case '\r': oss << "\\r"; break;
            case '\t': oss << "\\t"; break;
            default:   oss << c; break;
        }
    }
    return oss.str();
}

static std::string json_num(double v) {
    if (!std::isfinite(v)) {
        return "null";
    }
    std::ostringstream oss;
    oss << std::setprecision(8) << v;
    return oss.str();
}

static std::string format_jsonl(const case_result & r) {
    std::ostringstream oss;
    oss << "{"
        << "\"backend\":\"" << json_escape(r.backend) << "\","
        << "\"suite\":\"" << json_escape(r.suite) << "\","
        << "\"case\":\"" << json_escape(r.name) << "\","
        << "\"op\":\"" << json_escape(r.op) << "\","
        << "\"type\":\"" << json_escape(r.type) << "\","
        << "\"shape\":\"" << json_escape(r.shape) << "\","
        << "\"supported\":" << (r.supported ? "true" : "false") << ","
        << "\"cold_mb\":" << r.cold_mb << ","
        << "\"n_ring\":" << r.n_ring << ","
        << "\"chain\":" << r.chain << ","
        << "\"iters\":" << r.iters << ",";
    if (r.supported) {
        oss << "\"median_us\":" << json_num(r.median_us) << ","
            << "\"min_us\":" << json_num(r.min_us) << ","
            << "\"max_us\":" << json_num(r.max_us) << ","
            << "\"iqr_us\":" << json_num(r.iqr_us) << ","
            << "\"gflops\":" << json_num(r.gflops) << ","
            << "\"gbps\":" << json_num(r.gbps) << ",";
    } else {
        oss << "\"median_us\":null,\"min_us\":null,\"max_us\":null,\"iqr_us\":null,\"gflops\":null,\"gbps\":null,";
    }
    if (r.supported && r.has_verify) {
        oss << "\"nmse\":" << json_num(r.nmse) << ","
            << "\"max_abs_err\":" << json_num(r.max_abs_err);
    } else {
        oss << "\"nmse\":null,\"max_abs_err\":null";
    }
    if (!r.note.empty()) {
        oss << ",\"note\":\"" << json_escape(r.note) << "\"";
    }
    oss << "}";
    return oss.str();
}

static void print_row(const case_result & r) {
    if (!r.supported) {
        std::printf("%-44s %-16s %-8s  UNSUPPORTED%s%s\n",
                    r.name.c_str(), r.op.c_str(), r.type.c_str(),
                    r.note.empty() ? "" : "  ", r.note.c_str());
    } else if (r.has_verify) {
        std::printf("%-44s %-16s %-8s  %9.1f us (iqr %6.1f)  %7.2f GF/s  %6.2f GB/s  ring=%-2d  nmse=%.2e\n",
                    r.name.c_str(), r.op.c_str(), r.type.c_str(),
                    r.median_us, r.iqr_us, r.gflops, r.gbps, r.n_ring, r.nmse);
    } else {
        std::printf("%-44s %-16s %-8s  %9.1f us (iqr %6.1f)  %7.2f GF/s  %6.2f GB/s  ring=%-2d\n",
                    r.name.c_str(), r.op.c_str(), r.type.c_str(),
                    r.median_us, r.iqr_us, r.gflops, r.gbps, r.n_ring);
    }
    std::fflush(stdout);
}

struct bench_env {
    bench_config               cfg;
    ggml_backend_dev_t         target_dev     = nullptr;
    ggml_backend_t             target_backend = nullptr;
    ggml_backend_buffer_type_t target_buft    = nullptr;
    ggml_backend_dev_t         cpu_dev        = nullptr;
    ggml_backend_t             cpu_backend    = nullptr;
    ggml_backend_buffer_type_t cpu_buft       = nullptr;
    std::ofstream              jsonl_out;
    std::vector<case_result>   results;

    bool match_case(const std::string & name) const {
        return cfg.filter.empty() || name.find(cfg.filter) != std::string::npos;
    }

    void record(const case_result & r) {
        results.push_back(r);
        print_row(r);
        if (jsonl_out.is_open()) {
            jsonl_out << format_jsonl(r) << "\n";
            jsonl_out.flush();
        }
    }
};

// Generic helper to run a single-graph or weight-ring case on target_dev (+ optional CPU verify).
// For ring benchmarks (`mm`, `mmid`), `n_ring > 1` builds `n_ring` weight copies + graphs.
struct graph_case_spec {
    std::string suite;
    std::string name;
    std::string op;
    std::string type;
    std::string shape;
    double      flops     = 0.0;
    double      bytes     = 0.0;
    int         n_ring    = 1;
    int         chain     = 1;
    bool        use_sched = false;
};

// ============================================================================
// Suite 1: mm (Dense MUL_MAT)
// ============================================================================
static void run_mm_case(
        bench_env &    env,
        enum ggml_type w_type,
        int64_t        K,
        int64_t        N,
        int64_t        M,
        const char *   w_name,
        const char *   tag) {
    std::ostringstream cname;
    cname << "mm_" << ggml_type_name(w_type) << "_" << K << "x" << N << "_m" << M;
    if (tag != nullptr && *tag != '\0') {
        cname << "_" << tag;
    }
    if (!env.match_case(cname.str())) {
        return;
    }

    const size_t w_nbytes = ggml_row_size(w_type, K) * static_cast<size_t>(N);
    int          n_ring   = 1;
    if (env.cfg.cold_mb > 0 && w_nbytes > 0) {
        const size_t target_bytes = static_cast<size_t>(env.cfg.cold_mb) * 1024ULL * 1024ULL;
        n_ring                    = static_cast<int>((target_bytes + w_nbytes - 1) / w_nbytes);
        n_ring                    = std::max(1, std::min(n_ring, 64));
    }

    case_result res;
    res.backend = env.cfg.backend_name;
    res.suite   = "mm";
    res.name    = cname.str();
    res.op      = "MUL_MAT";
    res.type    = ggml_type_name(w_type);
    res.shape   = std::to_string(K) + "x" + std::to_string(N) + "x" + std::to_string(M);
    res.cold_mb = env.cfg.cold_mb;
    res.n_ring  = n_ring;
    res.chain   = 1;
    res.iters   = env.cfg.iters;

    // Generate deterministic weight & activation host data once.
    const std::vector<uint8_t> w_bytes = make_tensor_bytes(w_type, K, N, 101u + static_cast<uint32_t>(K + N));
    const std::vector<uint8_t> x_bytes = make_tensor_bytes(GGML_TYPE_F32, K, M, 202u + static_cast<uint32_t>(M));

    // Allocate weights (USAGE_WEIGHTS) and activation (USAGE_COMPUTE) on target device.
    ggml_context * w_ctx  = make_meta_ctx(static_cast<size_t>(n_ring) + 8);
    ggml_context * in_ctx = make_meta_ctx(16);
    ggml_context * g_ctx  = make_meta_ctx(static_cast<size_t>(n_ring) * 8 + 16,
                                          static_cast<size_t>(n_ring) * ggml_graph_overhead_custom(64, false));

    std::vector<ggml_tensor *> w_tensors(static_cast<size_t>(n_ring), nullptr);
    for (int r = 0; r < n_ring; ++r) {
        w_tensors[static_cast<size_t>(r)] = ggml_new_tensor_2d(w_ctx, w_type, K, N);
        if (w_name != nullptr && *w_name != '\0') {
            ggml_set_name(w_tensors[static_cast<size_t>(r)], w_name);
        }
    }
    ggml_tensor * x_t = ggml_new_tensor_2d(in_ctx, GGML_TYPE_F32, K, M);

    ggml_backend_buffer_t w_buf  = alloc_ctx_tensors_with_usage(w_ctx, env.target_buft, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    ggml_backend_buffer_t in_buf = alloc_ctx_tensors_with_usage(in_ctx, env.target_buft, GGML_BACKEND_BUFFER_USAGE_COMPUTE);
    if (w_buf == nullptr || in_buf == nullptr) {
        res.note = "alloc failed";
        if (w_buf) ggml_backend_buffer_free(w_buf);
        if (in_buf) ggml_backend_buffer_free(in_buf);
        ggml_free(g_ctx);
        ggml_free(in_ctx);
        ggml_free(w_ctx);
        env.record(res);
        return;
    }

    std::vector<ggml_cgraph *>   graphs(static_cast<size_t>(n_ring), nullptr);
    std::vector<ggml_tensor *>   outs(static_cast<size_t>(n_ring), nullptr);
    std::vector<ggml_gallocr_t>  allocs(static_cast<size_t>(n_ring), nullptr);

    for (int r = 0; r < n_ring; ++r) {
        graphs[static_cast<size_t>(r)] = ggml_new_graph_custom(g_ctx, 64, false);
        outs[static_cast<size_t>(r)]   = ggml_mul_mat(g_ctx, w_tensors[static_cast<size_t>(r)], x_t);
        ggml_build_forward_expand(graphs[static_cast<size_t>(r)], outs[static_cast<size_t>(r)]);
    }

    if (!all_nodes_supported(env.target_dev, graphs[0])) {
        ggml_backend_buffer_free(in_buf);
        ggml_backend_buffer_free(w_buf);
        ggml_free(g_ctx);
        ggml_free(in_ctx);
        ggml_free(w_ctx);
        env.record(res);
        return;
    }

    bool alloc_ok = true;
    for (int r = 0; r < n_ring; ++r) {
        allocs[static_cast<size_t>(r)] = ggml_gallocr_new(env.target_buft);
        if (!ggml_gallocr_alloc_graph(allocs[static_cast<size_t>(r)], graphs[static_cast<size_t>(r)])) {
            alloc_ok = false;
            break;
        }
    }
    if (!alloc_ok) {
        res.note = "graph alloc failed";
        for (auto a : allocs) {
            if (a) ggml_gallocr_free(a);
        }
        ggml_backend_buffer_free(in_buf);
        ggml_backend_buffer_free(w_buf);
        ggml_free(g_ctx);
        ggml_free(in_ctx);
        ggml_free(w_ctx);
        env.record(res);
        return;
    }

    for (int r = 0; r < n_ring; ++r) {
        ggml_backend_tensor_set(w_tensors[static_cast<size_t>(r)], w_bytes.data(), 0, w_bytes.size());
    }
    ggml_backend_tensor_set(x_t, x_bytes.data(), 0, x_bytes.size());

    // Warmup + timed iterations rotating through ring slots.
    bool ok = true;
    for (int i = 0; i < env.cfg.warmup; ++i) {
        if (ggml_backend_graph_compute(env.target_backend, graphs[static_cast<size_t>(i % n_ring)]) != GGML_STATUS_SUCCESS) {
            ok = false;
            break;
        }
    }
    ggml_backend_synchronize(env.target_backend);

    std::vector<double> samples;
    samples.reserve(static_cast<size_t>(env.cfg.iters));
    for (int i = 0; ok && i < env.cfg.iters; ++i) {
        const size_t slot = static_cast<size_t>((env.cfg.warmup + i) % n_ring);
        const auto   t0   = steady_clock::now();
        if (ggml_backend_graph_compute(env.target_backend, graphs[slot]) != GGML_STATUS_SUCCESS) {
            ok = false;
            break;
        }
        ggml_backend_synchronize(env.target_backend);
        const auto t1 = steady_clock::now();
        samples.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
    }

    if (ok) {
        res.supported      = true;
        const double flops = 2.0 * static_cast<double>(K) * static_cast<double>(N) * static_cast<double>(M);
        const double bytes = static_cast<double>(w_nbytes) +
                             static_cast<double>(K * M + N * M) * static_cast<double>(sizeof(float));
        summarize_timings(samples, res, flops, bytes);

        if (env.cfg.verify && env.cpu_backend != nullptr) {
            // Re-run slot 0 once cleanly and compare against CPU reference.
            ggml_backend_graph_compute(env.target_backend, graphs[0]);
            ggml_backend_synchronize(env.target_backend);
            std::vector<uint8_t> target_out(ggml_nbytes(outs[0]));
            ggml_backend_tensor_get(outs[0], target_out.data(), 0, target_out.size());

            ggml_context *        cw_ctx  = make_meta_ctx(16);
            ggml_context *        cin_ctx = make_meta_ctx(16);
            ggml_context *        cg_ctx  = make_meta_ctx(32);
            ggml_tensor *         cw      = ggml_new_tensor_2d(cw_ctx, w_type, K, N);
            ggml_tensor *         cx      = ggml_new_tensor_2d(cin_ctx, GGML_TYPE_F32, K, M);
            ggml_backend_buffer_t cw_buf  = alloc_ctx_tensors_with_usage(cw_ctx, env.cpu_buft, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            ggml_backend_buffer_t cin_buf = alloc_ctx_tensors_with_usage(cin_ctx, env.cpu_buft, GGML_BACKEND_BUFFER_USAGE_COMPUTE);
            ggml_cgraph *         cgf     = ggml_new_graph_custom(cg_ctx, 64, false);
            ggml_tensor *         cout_t  = ggml_mul_mat(cg_ctx, cw, cx);
            ggml_build_forward_expand(cgf, cout_t);
            ggml_gallocr_t calloc = ggml_gallocr_new(env.cpu_buft);
            if (cw_buf && cin_buf && ggml_gallocr_alloc_graph(calloc, cgf)) {
                ggml_backend_tensor_set(cw, w_bytes.data(), 0, w_bytes.size());
                ggml_backend_tensor_set(cx, x_bytes.data(), 0, x_bytes.size());
                if (ggml_backend_graph_compute(env.cpu_backend, cgf) == GGML_STATUS_SUCCESS) {
                    ggml_backend_synchronize(env.cpu_backend);
                    std::vector<uint8_t> ref_out(ggml_nbytes(cout_t));
                    ggml_backend_tensor_get(cout_t, ref_out.data(), 0, ref_out.size());
                    compute_error_metrics(cout_t, target_out, ref_out, res.nmse, res.max_abs_err);
                    res.has_verify = true;
                }
            }
            ggml_gallocr_free(calloc);
            if (cin_buf) ggml_backend_buffer_free(cin_buf);
            if (cw_buf) ggml_backend_buffer_free(cw_buf);
            ggml_free(cg_ctx);
            ggml_free(cin_ctx);
            ggml_free(cw_ctx);
        }
    } else {
        res.note = "compute failed";
    }

    for (auto a : allocs) {
        if (a) ggml_gallocr_free(a);
    }
    ggml_backend_buffer_free(in_buf);
    ggml_backend_buffer_free(w_buf);
    ggml_free(g_ctx);
    ggml_free(in_ctx);
    ggml_free(w_ctx);
    env.record(res);
}

static void run_suite_mm(bench_env & env) {
    const std::vector<int64_t> m_full_sweep = { 1, 2, 4, 8, 16, 31, 32, 64, 128, 512 };
    const std::vector<int64_t> m_std        = { 1, 4, 31, 32, 128, 512 };
    const std::vector<int64_t> m_quick_main = { 1, 4, 31, 32, 128 };
    const std::vector<int64_t> m_quick_aux  = { 1, 32 };
    const std::vector<int64_t> m_head       = { 1, 4 };

    if (env.cfg.quick) {
        for (int64_t M : m_quick_main) {
            run_mm_case(env, GGML_TYPE_Q4_0, 1024, 3072, M, nullptr, "");
            run_mm_case(env, GGML_TYPE_Q4_0, 2560, 9728, M, nullptr, "");
        }
        for (int64_t M : m_quick_aux) {
            run_mm_case(env, GGML_TYPE_Q4_1, 2560, 9728, M, nullptr, "");
            run_mm_case(env, GGML_TYPE_Q4_K, 1024, 3072, M, nullptr, "");
            run_mm_case(env, GGML_TYPE_Q4_K, 2560, 9728, M, nullptr, "");
            run_mm_case(env, GGML_TYPE_Q5_0, 2560, 9728, M, nullptr, "");
            run_mm_case(env, GGML_TYPE_Q6_K, 2560, 9728, M, nullptr, "");
            run_mm_case(env, GGML_TYPE_Q8_0, 2560, 9728, M, nullptr, "");
            run_mm_case(env, GGML_TYPE_F32, 2048, 256, M, "blk.0.ffn_gate_inp.weight", "router");
        }
        return;
    }

    for (int64_t M : m_full_sweep) {
        run_mm_case(env, GGML_TYPE_Q4_0, 2560, 9728, M, nullptr, "");
    }
    for (int64_t M : m_std) {
        run_mm_case(env, GGML_TYPE_Q4_0, 1024, 3072, M, nullptr, "");
        run_mm_case(env, GGML_TYPE_Q4_0, 2560, 2560, M, nullptr, "");
        run_mm_case(env, GGML_TYPE_Q4_0, 9728, 2560, M, nullptr, "");
        run_mm_case(env, GGML_TYPE_Q4_1, 2560, 9728, M, nullptr, "");
        run_mm_case(env, GGML_TYPE_Q4_K, 1024, 3072, M, nullptr, "");
        run_mm_case(env, GGML_TYPE_Q4_K, 2560, 9728, M, nullptr, "");
        run_mm_case(env, GGML_TYPE_Q5_0, 2560, 9728, M, nullptr, "");
        run_mm_case(env, GGML_TYPE_Q6_K, 2560, 9728, M, nullptr, "");
        run_mm_case(env, GGML_TYPE_Q8_0, 2560, 9728, M, nullptr, "");
        run_mm_case(env, GGML_TYPE_F32, 2048, 256, M, "blk.0.ffn_gate_inp.weight", "router");
    }
    for (int64_t M : m_head) {
        run_mm_case(env, GGML_TYPE_Q4_0, 2560, 151936, M, nullptr, "head");
        run_mm_case(env, GGML_TYPE_Q6_K, 2560, 151936, M, nullptr, "head");
    }
    run_mm_case(env, GGML_TYPE_Q6_K, 2048, 248320, 1, nullptr, "q36head");
}

// ============================================================================
// Suite 2: mmid (MoE MUL_MAT_ID)
// ============================================================================
enum class routing_mode { uniform, clustered, skewed };

static std::vector<int32_t> make_routing_ids(
        int64_t      n_used,
        int64_t      n_tokens,
        int64_t      n_expert,
        routing_mode mode,
        uint32_t     seed) {
    std::vector<int32_t> ids(static_cast<size_t>(n_used * n_tokens), 0);
    std::mt19937         rng(seed);
    for (int64_t t = 0; t < n_tokens; ++t) {
        std::vector<int32_t> chosen;
        chosen.reserve(static_cast<size_t>(n_used));
        if (mode == routing_mode::clustered) {
            const int32_t base = static_cast<int32_t>(((t / 16) * n_used) % n_expert);
            for (int64_t k = 0; k < n_used; ++k) {
                chosen.push_back(static_cast<int32_t>((base + k) % n_expert));
            }
        } else if (mode == routing_mode::skewed) {
            // Zipf-like concentration: half of slots hit hot experts 0..15, remainder spread.
            std::set<int32_t> used;
            while (static_cast<int64_t>(used.size()) < n_used) {
                const bool    hot = (rng() % 100) < 70;
                const int32_t e   = hot ? static_cast<int32_t>(rng() % std::min<int64_t>(16, n_expert)) :
                                          static_cast<int32_t>(rng() % n_expert);
                used.insert(e);
            }
            chosen.assign(used.begin(), used.end());
        } else {
            std::set<int32_t> used;
            while (static_cast<int64_t>(used.size()) < n_used) {
                used.insert(static_cast<int32_t>(rng() % n_expert));
            }
            chosen.assign(used.begin(), used.end());
        }
        for (int64_t k = 0; k < n_used; ++k) {
            ids[static_cast<size_t>(t * n_used + k)] = chosen[static_cast<size_t>(k)];
        }
    }
    return ids;
}

static void run_mmid_case(
        bench_env &    env,
        enum ggml_type w_type,
        int64_t        K,
        int64_t        N,
        int64_t        n_expert,
        int64_t        n_used,
        int64_t        ne11,
        int64_t        n_tokens,
        routing_mode   mode) {
    const char * mode_str = mode == routing_mode::clustered ? "clustered" :
                            mode == routing_mode::skewed    ? "skewed" :
                                                              "uniform";
    std::ostringstream cname;
    cname << "mmid_" << ggml_type_name(w_type) << "_" << K << "x" << N << "x" << n_expert
          << "_u" << n_used << "_t" << n_tokens << "_" << mode_str;
    if (!env.match_case(cname.str())) {
        return;
    }

    const size_t w_nbytes = ggml_row_size(w_type, K) * static_cast<size_t>(N * n_expert);
    int          n_ring   = 1;
    if (env.cfg.cold_mb > 0 && w_nbytes > 0) {
        const size_t target_bytes = static_cast<size_t>(env.cfg.cold_mb) * 1024ULL * 1024ULL;
        n_ring                    = static_cast<int>((target_bytes + w_nbytes - 1) / w_nbytes);
        n_ring                    = std::max(1, std::min(n_ring, 4));
    }

    case_result res;
    res.backend = env.cfg.backend_name;
    res.suite   = "mmid";
    res.name    = cname.str();
    res.op      = "MUL_MAT_ID";
    res.type    = ggml_type_name(w_type);
    res.shape   = std::to_string(K) + "x" + std::to_string(N) + "x" + std::to_string(n_expert) +
                  "x" + std::to_string(n_used) + "x" + std::to_string(n_tokens);
    res.cold_mb = env.cfg.cold_mb;
    res.n_ring  = n_ring;
    res.chain   = 1;
    res.iters   = env.cfg.iters;

    const std::vector<uint8_t> w_bytes =
        make_tensor_bytes(w_type, K, N * n_expert, 301u + static_cast<uint32_t>(K + N));
    const std::vector<uint8_t> x_bytes =
        make_tensor_bytes(GGML_TYPE_F32, K, ne11 * n_tokens, 401u + static_cast<uint32_t>(n_tokens));
    const std::vector<int32_t> ids = make_routing_ids(n_used, n_tokens, n_expert, mode, 501u + static_cast<uint32_t>(n_tokens));

    ggml_context * w_ctx  = make_meta_ctx(static_cast<size_t>(n_ring) + 8);
    ggml_context * in_ctx = make_meta_ctx(16);
    ggml_context * g_ctx  = make_meta_ctx(static_cast<size_t>(n_ring) * 8 + 16,
                                          static_cast<size_t>(n_ring) * ggml_graph_overhead_custom(64, false));

    std::vector<ggml_tensor *> w_tensors(static_cast<size_t>(n_ring), nullptr);
    for (int r = 0; r < n_ring; ++r) {
        w_tensors[static_cast<size_t>(r)] = ggml_new_tensor_3d(w_ctx, w_type, K, N, n_expert);
    }
    ggml_tensor * x_t   = ggml_new_tensor_3d(in_ctx, GGML_TYPE_F32, K, ne11, n_tokens);
    ggml_tensor * ids_t = ggml_new_tensor_2d(in_ctx, GGML_TYPE_I32, n_used, n_tokens);

    ggml_backend_buffer_t w_buf  = alloc_ctx_tensors_with_usage(w_ctx, env.target_buft, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    ggml_backend_buffer_t in_buf = alloc_ctx_tensors_with_usage(in_ctx, env.target_buft, GGML_BACKEND_BUFFER_USAGE_COMPUTE);
    if (w_buf == nullptr || in_buf == nullptr) {
        res.note = "alloc failed";
        if (in_buf) ggml_backend_buffer_free(in_buf);
        if (w_buf) ggml_backend_buffer_free(w_buf);
        ggml_free(g_ctx);
        ggml_free(in_ctx);
        ggml_free(w_ctx);
        env.record(res);
        return;
    }

    std::vector<ggml_cgraph *>  graphs(static_cast<size_t>(n_ring), nullptr);
    std::vector<ggml_tensor *>  outs(static_cast<size_t>(n_ring), nullptr);
    std::vector<ggml_gallocr_t> allocs(static_cast<size_t>(n_ring), nullptr);

    for (int r = 0; r < n_ring; ++r) {
        graphs[static_cast<size_t>(r)] = ggml_new_graph_custom(g_ctx, 64, false);
        outs[static_cast<size_t>(r)]   = ggml_mul_mat_id(g_ctx, w_tensors[static_cast<size_t>(r)], x_t, ids_t);
        ggml_build_forward_expand(graphs[static_cast<size_t>(r)], outs[static_cast<size_t>(r)]);
    }

    if (!all_nodes_supported(env.target_dev, graphs[0])) {
        ggml_backend_buffer_free(in_buf);
        ggml_backend_buffer_free(w_buf);
        ggml_free(g_ctx);
        ggml_free(in_ctx);
        ggml_free(w_ctx);
        env.record(res);
        return;
    }

    bool alloc_ok = true;
    for (int r = 0; r < n_ring; ++r) {
        allocs[static_cast<size_t>(r)] = ggml_gallocr_new(env.target_buft);
        if (!ggml_gallocr_alloc_graph(allocs[static_cast<size_t>(r)], graphs[static_cast<size_t>(r)])) {
            alloc_ok = false;
            break;
        }
    }
    if (!alloc_ok) {
        res.note = "graph alloc failed";
        for (auto a : allocs) {
            if (a) ggml_gallocr_free(a);
        }
        ggml_backend_buffer_free(in_buf);
        ggml_backend_buffer_free(w_buf);
        ggml_free(g_ctx);
        ggml_free(in_ctx);
        ggml_free(w_ctx);
        env.record(res);
        return;
    }

    for (int r = 0; r < n_ring; ++r) {
        ggml_backend_tensor_set(w_tensors[static_cast<size_t>(r)], w_bytes.data(), 0, w_bytes.size());
    }
    ggml_backend_tensor_set(x_t, x_bytes.data(), 0, x_bytes.size());
    ggml_backend_tensor_set(ids_t, ids.data(), 0, ids.size() * sizeof(int32_t));

    bool ok = true;
    for (int i = 0; i < env.cfg.warmup; ++i) {
        if (ggml_backend_graph_compute(env.target_backend, graphs[static_cast<size_t>(i % n_ring)]) != GGML_STATUS_SUCCESS) {
            ok = false;
            break;
        }
    }
    ggml_backend_synchronize(env.target_backend);

    std::vector<double> samples;
    samples.reserve(static_cast<size_t>(env.cfg.iters));
    for (int i = 0; ok && i < env.cfg.iters; ++i) {
        const size_t slot = static_cast<size_t>((env.cfg.warmup + i) % n_ring);
        const auto   t0   = steady_clock::now();
        if (ggml_backend_graph_compute(env.target_backend, graphs[slot]) != GGML_STATUS_SUCCESS) {
            ok = false;
            break;
        }
        ggml_backend_synchronize(env.target_backend);
        const auto t1 = steady_clock::now();
        samples.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
    }

    if (ok) {
        res.supported = true;
        std::set<int32_t> unique_experts(ids.begin(), ids.end());
        const size_t      expert_bytes = ggml_row_size(w_type, K) * static_cast<size_t>(N);
        const double      flops =
            2.0 * static_cast<double>(K) * static_cast<double>(N) * static_cast<double>(n_used * n_tokens);
        const double bytes = static_cast<double>(unique_experts.size() * expert_bytes) +
                             static_cast<double>(K * ne11 * n_tokens + N * n_used * n_tokens) * sizeof(float);
        summarize_timings(samples, res, flops, bytes);

        if (env.cfg.verify && env.cpu_backend != nullptr) {
            ggml_backend_graph_compute(env.target_backend, graphs[0]);
            ggml_backend_synchronize(env.target_backend);
            std::vector<uint8_t> target_out(ggml_nbytes(outs[0]));
            ggml_backend_tensor_get(outs[0], target_out.data(), 0, target_out.size());

            ggml_context *        cw_ctx  = make_meta_ctx(16);
            ggml_context *        cin_ctx = make_meta_ctx(16);
            ggml_context *        cg_ctx  = make_meta_ctx(32);
            ggml_tensor *         cw      = ggml_new_tensor_3d(cw_ctx, w_type, K, N, n_expert);
            ggml_tensor *         cx      = ggml_new_tensor_3d(cin_ctx, GGML_TYPE_F32, K, ne11, n_tokens);
            ggml_tensor *         cids    = ggml_new_tensor_2d(cin_ctx, GGML_TYPE_I32, n_used, n_tokens);
            ggml_backend_buffer_t cw_buf  = alloc_ctx_tensors_with_usage(cw_ctx, env.cpu_buft, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            ggml_backend_buffer_t cin_buf = alloc_ctx_tensors_with_usage(cin_ctx, env.cpu_buft, GGML_BACKEND_BUFFER_USAGE_COMPUTE);
            ggml_cgraph *         cgf     = ggml_new_graph_custom(cg_ctx, 64, false);
            ggml_tensor *         cout_t  = ggml_mul_mat_id(cg_ctx, cw, cx, cids);
            ggml_build_forward_expand(cgf, cout_t);
            ggml_gallocr_t calloc = ggml_gallocr_new(env.cpu_buft);
            if (cw_buf && cin_buf && ggml_gallocr_alloc_graph(calloc, cgf)) {
                ggml_backend_tensor_set(cw, w_bytes.data(), 0, w_bytes.size());
                ggml_backend_tensor_set(cx, x_bytes.data(), 0, x_bytes.size());
                ggml_backend_tensor_set(cids, ids.data(), 0, ids.size() * sizeof(int32_t));
                if (ggml_backend_graph_compute(env.cpu_backend, cgf) == GGML_STATUS_SUCCESS) {
                    ggml_backend_synchronize(env.cpu_backend);
                    std::vector<uint8_t> ref_out(ggml_nbytes(cout_t));
                    ggml_backend_tensor_get(cout_t, ref_out.data(), 0, ref_out.size());
                    compute_error_metrics(cout_t, target_out, ref_out, res.nmse, res.max_abs_err);
                    res.has_verify = true;
                }
            }
            ggml_gallocr_free(calloc);
            if (cin_buf) ggml_backend_buffer_free(cin_buf);
            if (cw_buf) ggml_backend_buffer_free(cw_buf);
            ggml_free(cg_ctx);
            ggml_free(cin_ctx);
            ggml_free(cw_ctx);
        }
    } else {
        res.note = "compute failed";
    }

    for (auto a : allocs) {
        if (a) ggml_gallocr_free(a);
    }
    ggml_backend_buffer_free(in_buf);
    ggml_backend_buffer_free(w_buf);
    ggml_free(g_ctx);
    ggml_free(in_ctx);
    ggml_free(w_ctx);
    env.record(res);
}

static void run_suite_mmid(bench_env & env) {
    if (env.cfg.quick) {
        run_mmid_case(env, GGML_TYPE_Q4_0, 2048, 512, 256, 8, 1, 1, routing_mode::uniform);
        run_mmid_case(env, GGML_TYPE_Q4_0, 2048, 512, 256, 8, 1, 32, routing_mode::skewed);
        run_mmid_case(env, GGML_TYPE_Q4_K, 2048, 512, 256, 8, 1, 1, routing_mode::uniform);
        run_mmid_case(env, GGML_TYPE_Q4_K, 2048, 512, 256, 8, 1, 32, routing_mode::skewed);
        run_mmid_case(env, GGML_TYPE_Q4_K, 2048, 512, 256, 8, 1, 128, routing_mode::uniform);
        run_mmid_case(env, GGML_TYPE_Q4_1, 2048, 512, 256, 8, 1, 1, routing_mode::uniform);
        run_mmid_case(env, GGML_TYPE_Q4_1, 2048, 512, 256, 8, 1, 32, routing_mode::uniform);
        return;
    }

    for (int64_t nt : { int64_t(1), int64_t(4), int64_t(32), int64_t(128) }) {
        run_mmid_case(env, GGML_TYPE_Q4_0, 2048, 512, 256, 8, 1, nt, routing_mode::uniform);
        run_mmid_case(env, GGML_TYPE_Q4_K, 2048, 512, 256, 8, 1, nt, routing_mode::uniform);
        if (nt >= 4) {
            run_mmid_case(env, GGML_TYPE_Q4_0, 2048, 512, 256, 8, 1, nt, routing_mode::clustered);
            run_mmid_case(env, GGML_TYPE_Q4_0, 2048, 512, 256, 8, 1, nt, routing_mode::skewed);
            run_mmid_case(env, GGML_TYPE_Q4_K, 2048, 512, 256, 8, 1, nt, routing_mode::clustered);
            run_mmid_case(env, GGML_TYPE_Q4_K, 2048, 512, 256, 8, 1, nt, routing_mode::skewed);
        }
        run_mmid_case(env, GGML_TYPE_Q4_0, 512, 2048, 256, 8, 8, nt, routing_mode::uniform);
        run_mmid_case(env, GGML_TYPE_Q4_K, 512, 2048, 256, 8, 8, nt, routing_mode::uniform);
        if (nt >= 4) {
            run_mmid_case(env, GGML_TYPE_Q4_0, 512, 2048, 256, 8, 8, nt, routing_mode::clustered);
            run_mmid_case(env, GGML_TYPE_Q4_0, 512, 2048, 256, 8, 8, nt, routing_mode::skewed);
            run_mmid_case(env, GGML_TYPE_Q4_K, 512, 2048, 256, 8, 8, nt, routing_mode::clustered);
            run_mmid_case(env, GGML_TYPE_Q4_K, 512, 2048, 256, 8, 8, nt, routing_mode::skewed);
        }
        run_mmid_case(env, GGML_TYPE_Q4_1, 2048, 512, 256, 8, 1, nt, routing_mode::uniform);
    }
    for (enum ggml_type tp : { GGML_TYPE_Q6_K, GGML_TYPE_Q8_0, GGML_TYPE_Q5_0 }) {
        for (int64_t nt : { int64_t(1), int64_t(32) }) {
            run_mmid_case(env, tp, 2048, 512, 256, 8, 1, nt, routing_mode::uniform);
        }
    }
}

// ============================================================================
// Suite 3: fa (FLASH_ATTN_EXT, F16 K/V in real llama.cpp KV-cell layout)
// ============================================================================
static void run_fa_case(
        bench_env & env,
        int64_t     D,
        int64_t     H_q,
        int64_t     H_kv,
        int64_t     n_q,
        int64_t     n_kv,
        bool        causal) {
    std::ostringstream cname;
    cname << "fa_f16_d" << D << "_hq" << H_q << "_hkv" << H_kv
          << "_q" << n_q << "_kv" << n_kv << (causal ? "_causal" : "_nomask");
    if (!env.match_case(cname.str())) {
        return;
    }

    case_result res;
    res.backend = env.cfg.backend_name;
    res.suite   = "fa";
    res.name    = cname.str();
    res.op      = "FLASH_ATTN_EXT";
    res.type    = "f16";
    res.shape   = "D=" + std::to_string(D) + ",Hq=" + std::to_string(H_q) + ",Hkv=" + std::to_string(H_kv) +
                  ",Q=" + std::to_string(n_q) + ",KV=" + std::to_string(n_kv);
    res.cold_mb = 0;
    res.n_ring  = 1;
    res.chain   = 1;
    res.iters   = env.cfg.iters;

    const float                scale = 1.0f / std::sqrt(static_cast<float>(D));
    const std::vector<uint8_t> q_bytes =
        make_tensor_bytes(GGML_TYPE_F32, D, n_q * H_q, 601u + static_cast<uint32_t>(n_q), -0.5f, 0.5f);
    // Store K and V in llama.cpp's real KV-cache cell layout: [D, H_kv, n_kv, 1] permuted to [D, n_kv, H_kv, 1]
    // so nb[2] == D*sizeof(f16) and nb[1] == H_kv*D*sizeof(f16) — activates FlagOS split-KV decode path.
    const std::vector<uint8_t> k_bytes =
        make_tensor_bytes(GGML_TYPE_F16, D, H_kv * n_kv, 602u + static_cast<uint32_t>(n_kv), -0.5f, 0.5f);
    const std::vector<uint8_t> v_bytes =
        make_tensor_bytes(GGML_TYPE_F16, D, H_kv * n_kv, 603u + static_cast<uint32_t>(n_kv), -0.5f, 0.5f);
    const std::vector<uint8_t> mask_bytes = causal ? make_causal_mask_f16(n_kv, n_q) : std::vector<uint8_t>{};

    auto build_and_run = [&](ggml_backend_dev_t dev, ggml_backend_t backend, ggml_backend_buffer_type_t buft,
                             bool do_time, std::vector<uint8_t> & out_bytes, ggml_tensor * out_desc) -> bool {
        ggml_context * in_ctx = make_meta_ctx(32);
        ggml_context * g_ctx  = make_meta_ctx(64);
        ggml_tensor *  q      = ggml_new_tensor_4d(in_ctx, GGML_TYPE_F32, D, n_q, H_q, 1);
        ggml_tensor *  k_raw  = ggml_new_tensor_4d(in_ctx, GGML_TYPE_F16, D, H_kv, n_kv, 1);
        ggml_tensor *  v_raw  = ggml_new_tensor_4d(in_ctx, GGML_TYPE_F16, D, H_kv, n_kv, 1);
        ggml_set_name(k_raw, "cache_k_0");
        ggml_set_name(v_raw, "cache_v_0");
        ggml_tensor * mask = causal ? ggml_new_tensor_4d(in_ctx, GGML_TYPE_F16, n_kv, n_q, 1, 1) : nullptr;

        ggml_backend_buffer_t in_buf = alloc_ctx_tensors_with_usage(in_ctx, buft, GGML_BACKEND_BUFFER_USAGE_COMPUTE);
        if (in_buf == nullptr) {
            ggml_free(g_ctx);
            ggml_free(in_ctx);
            return false;
        }

        ggml_cgraph * gf  = ggml_new_graph_custom(g_ctx, 64, false);
        ggml_tensor * k   = ggml_permute(g_ctx, k_raw, 0, 2, 1, 3);
        ggml_tensor * v   = ggml_permute(g_ctx, v_raw, 0, 2, 1, 3);
        ggml_tensor * out = ggml_flash_attn_ext(g_ctx, q, k, v, mask, scale, 0.0f, 0.0f);
        ggml_build_forward_expand(gf, out);

        if (!all_nodes_supported(dev, gf)) {
            ggml_backend_buffer_free(in_buf);
            ggml_free(g_ctx);
            ggml_free(in_ctx);
            return false;
        }

        ggml_gallocr_t galloc = ggml_gallocr_new(buft);
        if (!ggml_gallocr_alloc_graph(galloc, gf)) {
            ggml_gallocr_free(galloc);
            ggml_backend_buffer_free(in_buf);
            ggml_free(g_ctx);
            ggml_free(in_ctx);
            return false;
        }

        ggml_backend_tensor_set(q, q_bytes.data(), 0, q_bytes.size());
        ggml_backend_tensor_set(k_raw, k_bytes.data(), 0, k_bytes.size());
        ggml_backend_tensor_set(v_raw, v_bytes.data(), 0, v_bytes.size());
        if (mask != nullptr) {
            ggml_backend_tensor_set(mask, mask_bytes.data(), 0, mask_bytes.size());
        }

        bool ok = true;
        if (do_time) {
            for (int i = 0; i < env.cfg.warmup; ++i) {
                if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
                    ok = false;
                    break;
                }
            }
            ggml_backend_synchronize(backend);

            std::vector<double> samples;
            samples.reserve(static_cast<size_t>(env.cfg.iters));
            for (int i = 0; ok && i < env.cfg.iters; ++i) {
                const auto t0 = steady_clock::now();
                if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
                    ok = false;
                    break;
                }
                ggml_backend_synchronize(backend);
                const auto t1 = steady_clock::now();
                samples.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
            }

            if (ok) {
                res.supported = true;
                double active_pairs = 0.0;
                if (!causal) {
                    active_pairs = static_cast<double>(n_q) * static_cast<double>(n_kv);
                } else {
                    const int64_t n_past = n_kv - n_q;
                    active_pairs = static_cast<double>(n_q) * (static_cast<double>(n_past) + 0.5 * static_cast<double>(n_q + 1));
                }
                const double flops = 4.0 * static_cast<double>(H_q) * static_cast<double>(D) * active_pairs;
                const double bytes =
                    2.0 * static_cast<double>(H_kv * n_kv * D) * sizeof(ggml_fp16_t) +
                    2.0 * static_cast<double>(H_q * n_q * D) * sizeof(float);
                summarize_timings(samples, res, flops, bytes);
            }
        } else {
            ok = (ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);
            ggml_backend_synchronize(backend);
        }

        if (ok && (env.cfg.verify || !do_time)) {
            out_bytes.resize(ggml_nbytes(out));
            ggml_backend_tensor_get(out, out_bytes.data(), 0, out_bytes.size());
            if (out_desc != nullptr) {
                *out_desc = *out;
            }
        }

        ggml_gallocr_free(galloc);
        ggml_backend_buffer_free(in_buf);
        ggml_free(g_ctx);
        ggml_free(in_ctx);
        return ok;
    };

    std::vector<uint8_t> target_out;
    ggml_tensor          out_meta{};
    if (build_and_run(env.target_dev, env.target_backend, env.target_buft, true, target_out, &out_meta)) {
        if (env.cfg.verify && env.cpu_backend != nullptr) {
            std::vector<uint8_t> ref_out;
            if (build_and_run(env.cpu_dev, env.cpu_backend, env.cpu_buft, false, ref_out, nullptr)) {
                compute_error_metrics(&out_meta, target_out, ref_out, res.nmse, res.max_abs_err);
                res.has_verify = true;
            }
        }
    }
    env.record(res);
}

static void run_suite_fa(bench_env & env) {
    if (env.cfg.quick) {
        run_fa_case(env, 128, 32, 8, 1, 1024, true);
        run_fa_case(env, 128, 32, 8, 1, 4096, true);
        run_fa_case(env, 128, 32, 8, 4, 4096, true);
        run_fa_case(env, 128, 32, 8, 128, 128, true);
        run_fa_case(env, 128, 32, 8, 128, 4096, true);
        run_fa_case(env, 256, 16, 2, 1, 1024, true);
        run_fa_case(env, 256, 16, 2, 128, 128, true);
        return;
    }

    // Qwen3-4B (D=128, H_q=32, H_kv=8)
    for (int64_t kv : { int64_t(256), int64_t(1024), int64_t(4096), int64_t(8192) }) {
        run_fa_case(env, 128, 32, 8, 1, kv, true);
    }
    for (int64_t q : { int64_t(2), int64_t(4), int64_t(8) }) {
        run_fa_case(env, 128, 32, 8, q, 4096, true);
    }
    run_fa_case(env, 128, 32, 8, 128, 128, true);
    run_fa_case(env, 128, 32, 8, 128, 128, false);
    run_fa_case(env, 128, 32, 8, 128, 4096, true);
    run_fa_case(env, 128, 32, 8, 512, 512, true);
    run_fa_case(env, 128, 32, 8, 512, 512, false);
    run_fa_case(env, 128, 32, 8, 512, 4608, true);

    // Qwen3.5 / Qwen3.6 (D=256, H_q=16, H_kv=2)
    run_fa_case(env, 256, 16, 2, 1, 1024, true);
    run_fa_case(env, 256, 16, 2, 1, 4096, true);
    run_fa_case(env, 256, 16, 2, 4, 4096, true);
    run_fa_case(env, 256, 16, 2, 128, 128, true);
    run_fa_case(env, 256, 16, 2, 512, 512, true);
}

// ============================================================================
// Generic single-graph runner for `elem` and `gdn` suites
// ============================================================================
struct simple_graph_builder {
    struct leaf_init {
        ggml_tensor *        t = nullptr;
        std::vector<uint8_t> bytes;
    };

    virtual ~simple_graph_builder() = default;
    // Create leaf tensors in `in_ctx`, populate `leaves` with initial data,
    // and build the graph in `g_ctx` (expanding into `gf`). Return the output tensor to verify.
    virtual ggml_tensor * build(
            ggml_context *           in_ctx,
            ggml_context *           g_ctx,
            ggml_cgraph *            gf,
            std::vector<leaf_init> & leaves,
            int                      chain) const = 0;
};

static void run_simple_graph_case(
        bench_env &                  env,
        const graph_case_spec &      spec,
        const simple_graph_builder & builder) {
    if (!env.match_case(spec.name)) {
        return;
    }

    case_result res;
    res.backend = env.cfg.backend_name;
    res.suite   = spec.suite;
    res.name    = spec.name;
    res.op      = spec.op;
    res.type    = spec.type;
    res.shape   = spec.shape;
    res.cold_mb = 0;
    res.n_ring  = 1;
    res.chain   = spec.chain;
    res.iters   = env.cfg.iters;

    auto exec_on = [&](ggml_backend_dev_t dev, ggml_backend_t backend, ggml_backend_buffer_type_t buft,
                       bool do_time, std::vector<uint8_t> & out_bytes, ggml_tensor * out_meta) -> bool {
        const size_t   n_nodes = static_cast<size_t>(spec.chain) * 16 + 64;
        ggml_context * in_ctx  = make_meta_ctx(32);
        ggml_context * g_ctx   = make_meta_ctx(n_nodes, ggml_graph_overhead_custom(n_nodes, false));
        ggml_cgraph *  gf      = ggml_new_graph_custom(g_ctx, n_nodes, false);

        std::vector<simple_graph_builder::leaf_init> leaves;
        ggml_tensor *                                out = builder.build(in_ctx, g_ctx, gf, leaves, spec.chain);

        ggml_backend_buffer_t in_buf = alloc_ctx_tensors_with_usage(in_ctx, buft, GGML_BACKEND_BUFFER_USAGE_COMPUTE);
        if (in_buf == nullptr) {
            res.note = "alloc failed";
            ggml_free(g_ctx);
            ggml_free(in_ctx);
            return false;
        }

        if (!all_nodes_supported(dev, gf)) {
            ggml_backend_buffer_free(in_buf);
            ggml_free(g_ctx);
            ggml_free(in_ctx);
            return false;
        }

        // Optional scheduler execution (used for CONCAT->SSM_CONV so graph_optimize runs on both backends).
        const bool           use_sched = spec.use_sched && do_time && dev != env.cpu_dev && env.cpu_backend != nullptr;
        ggml_backend_sched_t sched     = nullptr;
        ggml_gallocr_t       galloc    = nullptr;

        bool alloc_ok = false;
        if (use_sched) {
            ggml_backend_t             backends[2] = { backend, env.cpu_backend };
            ggml_backend_buffer_type_t bufts[2]    = { buft, env.cpu_buft };
            sched                                  = ggml_backend_sched_new(backends, bufts, 2, n_nodes, false, true);
            alloc_ok = sched != nullptr && ggml_backend_sched_alloc_graph(sched, gf);
            if (alloc_ok && ggml_backend_sched_get_n_splits(sched) != 1) {
                alloc_ok = false;
                res.note = "unexpected sched split";
            }
        } else {
            galloc   = ggml_gallocr_new(buft);
            alloc_ok = galloc != nullptr && ggml_gallocr_alloc_graph(galloc, gf);
        }

        if (!alloc_ok) {
            if (sched) ggml_backend_sched_free(sched);
            if (galloc) ggml_gallocr_free(galloc);
            ggml_backend_buffer_free(in_buf);
            ggml_free(g_ctx);
            ggml_free(in_ctx);
            return false;
        }

        for (const auto & lf : leaves) {
            ggml_backend_tensor_set(lf.t, lf.bytes.data(), 0, lf.bytes.size());
        }

        auto run_once = [&]() -> bool {
            if (sched != nullptr) {
                return ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS;
            }
            const bool ok = ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS;
            ggml_backend_synchronize(backend);
            return ok;
        };

        bool ok = true;
        if (do_time) {
            for (int i = 0; i < env.cfg.warmup; ++i) {
                if (!run_once()) {
                    ok = false;
                    break;
                }
            }
            std::vector<double> samples;
            samples.reserve(static_cast<size_t>(env.cfg.iters));
            for (int i = 0; ok && i < env.cfg.iters; ++i) {
                const auto t0 = steady_clock::now();
                if (!run_once()) {
                    ok = false;
                    break;
                }
                const auto t1 = steady_clock::now();
                samples.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count() /
                                  static_cast<double>(spec.chain));
            }
            if (ok) {
                res.supported = true;
                summarize_timings(samples, res, spec.flops, spec.bytes);
            }
        } else {
            ok = run_once();
        }

        if (ok && out != nullptr && (env.cfg.verify || !do_time)) {
            if (do_time && env.cfg.verify) {
                // Re-initialize leaves so in-place/stateful ops (e.g. SET_ROWS) start identically to CPU ref.
                for (const auto & lf : leaves) {
                    ggml_backend_tensor_set(lf.t, lf.bytes.data(), 0, lf.bytes.size());
                }
                ok = run_once();
            }
            if (ok) {
                out_bytes.resize(ggml_nbytes(out));
                ggml_backend_tensor_get(out, out_bytes.data(), 0, out_bytes.size());
                if (out_meta != nullptr) {
                    *out_meta = *out;
                }
            }
        }

        if (sched) ggml_backend_sched_free(sched);
        if (galloc) ggml_gallocr_free(galloc);
        ggml_backend_buffer_free(in_buf);
        ggml_free(g_ctx);
        ggml_free(in_ctx);
        return ok;
    };

    std::vector<uint8_t> target_out;
    ggml_tensor          out_meta{};
    if (exec_on(env.target_dev, env.target_backend, env.target_buft, true, target_out, &out_meta)) {
        if (env.cfg.verify && env.cpu_backend != nullptr) {
            std::vector<uint8_t> ref_out;
            if (exec_on(env.cpu_dev, env.cpu_backend, env.cpu_buft, false, ref_out, nullptr)) {
                compute_error_metrics(&out_meta, target_out, ref_out, res.nmse, res.max_abs_err);
                res.has_verify = true;
            }
        }
    }
    env.record(res);
}

// ============================================================================
// Suite 4: gdn (Hybrid Gated DeltaNet / SSM)
// ============================================================================
static void run_suite_gdn(bench_env & env) {
    const int                  chain = std::max(1, env.cfg.chain);
    const std::vector<int64_t> gdn_m = env.cfg.quick ? std::vector<int64_t>{ 1, 16 } :
                                                       std::vector<int64_t>{ 1, 4, 16, 128 };
    const std::vector<int64_t> ssm_m = env.cfg.quick ? std::vector<int64_t>{ 1, 128 } :
                                                       std::vector<int64_t>{ 1, 16, 128 };
    const std::vector<int64_t> u_m   = env.cfg.quick ? std::vector<int64_t>{ 128 } :
                                                       std::vector<int64_t>{ 1, 128 };

    // 1. GATED_DELTA_NET: S_v=128, H=16, K=1
    for (int64_t nt : gdn_m) {
        struct gdn_builder : simple_graph_builder {
            int64_t S_v, H, nt;
            gdn_builder(int64_t s, int64_t h, int64_t n) : S_v(s), H(h), nt(n) {}
            ggml_tensor * build(ggml_context * in_ctx, ggml_context * g_ctx, ggml_cgraph * gf,
                                std::vector<leaf_init> & leaves, int) const override {
                const float   qscale = 1.0f / std::sqrt(static_cast<float>(S_v));
                ggml_tensor * q      = ggml_new_tensor_4d(in_ctx, GGML_TYPE_F32, S_v, H, nt, 1);
                ggml_tensor * k      = ggml_new_tensor_4d(in_ctx, GGML_TYPE_F32, S_v, H, nt, 1);
                ggml_tensor * v      = ggml_new_tensor_4d(in_ctx, GGML_TYPE_F32, S_v, H, nt, 1);
                ggml_tensor * g      = ggml_new_tensor_4d(in_ctx, GGML_TYPE_F32, 1, H, nt, 1);
                ggml_tensor * beta   = ggml_new_tensor_4d(in_ctx, GGML_TYPE_F32, 1, H, nt, 1);
                ggml_tensor * state  = ggml_new_tensor_4d(in_ctx, GGML_TYPE_F32, S_v, S_v, H, 1);

                leaves.push_back({ q, make_tensor_bytes(GGML_TYPE_F32, S_v, H * nt, 701u, -qscale, qscale) });
                leaves.push_back({ k, make_tensor_bytes(GGML_TYPE_F32, S_v, H * nt, 702u, -qscale, qscale) });
                leaves.push_back({ v, make_tensor_bytes(GGML_TYPE_F32, S_v, H * nt, 703u, -0.5f, 0.5f) });
                leaves.push_back({ g, make_tensor_bytes(GGML_TYPE_F32, 1, H * nt, 704u, -1.0f, -0.05f) });
                leaves.push_back({ beta, make_tensor_bytes(GGML_TYPE_F32, 1, H * nt, 705u, 0.05f, 0.5f) });
                leaves.push_back({ state, make_tensor_bytes(GGML_TYPE_F32, S_v, S_v * H, 706u, -0.1f, 0.1f) });

                ggml_tensor * out = ggml_gated_delta_net(g_ctx, q, k, v, g, beta, state, 1);
                ggml_build_forward_expand(gf, out);
                return out;
            }
        };

        const int64_t   S_v = 128, H = 16;
        graph_case_spec spec;
        spec.suite = "gdn";
        spec.name  = "gdn_sv128_h16_t" + std::to_string(nt);
        spec.op    = "GATED_DELTA_NET";
        spec.type  = "f32";
        spec.shape = "Sv=128,H=16,T=" + std::to_string(nt);
        spec.flops = 6.0 * static_cast<double>(S_v * S_v * H * nt);
        spec.bytes = static_cast<double>((2 * S_v * S_v * H + 4 * S_v * H * nt) * sizeof(float));
        spec.chain = 1;
        run_simple_graph_case(env, spec, gdn_builder(S_v, H, nt));
    }

    // 2. SSM_CONV standalone: d_inner=4096, d_conv=4
    for (int64_t nt : ssm_m) {
        struct ssm_builder : simple_graph_builder {
            int64_t d_inner, d_conv, nt;
            ssm_builder(int64_t d, int64_t c, int64_t n) : d_inner(d), d_conv(c), nt(n) {}
            ggml_tensor * build(ggml_context * in_ctx, ggml_context * g_ctx, ggml_cgraph * gf,
                                std::vector<leaf_init> & leaves, int ch) const override {
                ggml_tensor * sx = ggml_new_tensor_3d(in_ctx, GGML_TYPE_F32, d_conv - 1 + nt, d_inner, 1);
                ggml_tensor * w  = ggml_new_tensor_2d(in_ctx, GGML_TYPE_F32, d_conv, d_inner);
                leaves.push_back({ sx, make_tensor_bytes(GGML_TYPE_F32, d_conv - 1 + nt, d_inner, 711u) });
                leaves.push_back({ w, make_tensor_bytes(GGML_TYPE_F32, d_conv, d_inner, 712u) });
                ggml_tensor * first = nullptr;
                for (int i = 0; i < ch; ++i) {
                    ggml_tensor * y = ggml_ssm_conv(g_ctx, sx, w);
                    ggml_build_forward_expand(gf, y);
                    if (i == 0) first = y;
                }
                return first;
            }
        };

        const int64_t   d_inner = 4096, d_conv = 4;
        graph_case_spec spec;
        spec.suite = "gdn";
        spec.name  = "gdn_ssm_conv_d4096_k4_t" + std::to_string(nt);
        spec.op    = "SSM_CONV";
        spec.type  = "f32";
        spec.shape = "4096x" + std::to_string(nt);
        spec.flops = 2.0 * static_cast<double>(d_inner * d_conv * nt);
        spec.bytes = static_cast<double>((d_inner * (d_conv - 1 + nt) + d_inner * d_conv + d_inner * nt) * sizeof(float));
        spec.chain = chain;
        run_simple_graph_case(env, spec, ssm_builder(d_inner, d_conv, nt));
    }

    // 3. CONCAT->SSM_CONV chain (exercises FlagOS conv_pair and SPACEMIT0 SSM_CONV_CONCAT)
    for (int64_t nt : { int64_t(1), int64_t(128) }) {
        struct concat_ssm_builder : simple_graph_builder {
            int64_t d_inner, nt;
            concat_ssm_builder(int64_t d, int64_t n) : d_inner(d), nt(n) {}
            ggml_tensor * build(ggml_context * in_ctx, ggml_context * g_ctx, ggml_cgraph * gf,
                                std::vector<leaf_init> & leaves, int) const override {
                ggml_tensor * st  = ggml_new_tensor_3d(in_ctx, GGML_TYPE_F32, 3, d_inner, 1);
                ggml_tensor * qkv = ggml_new_tensor_3d(in_ctx, GGML_TYPE_F32, d_inner, nt, 1);
                ggml_tensor * w   = ggml_new_tensor_2d(in_ctx, GGML_TYPE_F32, 4, d_inner);
                leaves.push_back({ st, make_tensor_bytes(GGML_TYPE_F32, 3, d_inner, 721u) });
                leaves.push_back({ qkv, make_tensor_bytes(GGML_TYPE_F32, d_inner, nt, 722u) });
                leaves.push_back({ w, make_tensor_bytes(GGML_TYPE_F32, 4, d_inner, 723u) });
                ggml_tensor * qkv_t = ggml_transpose(g_ctx, qkv);
                ggml_tensor * cat   = ggml_concat(g_ctx, st, qkv_t, 0);
                ggml_tensor * out   = ggml_ssm_conv(g_ctx, cat, w);
                ggml_build_forward_expand(gf, out);
                return out;
            }
        };

        const int64_t   d_inner = 4096;
        graph_case_spec spec;
        spec.suite     = "gdn";
        spec.name      = "gdn_concat_ssm_conv_d4096_t" + std::to_string(nt);
        spec.op        = "CONCAT+SSM_CONV";
        spec.type      = "f32";
        spec.shape     = "4096x" + std::to_string(nt);
        spec.flops     = 2.0 * static_cast<double>(d_inner * 4 * nt);
        spec.bytes     = static_cast<double>((d_inner * (3 + 2 * nt + 4)) * sizeof(float));
        spec.chain     = 1;
        spec.use_sched = true;
        run_simple_graph_case(env, spec, concat_ssm_builder(d_inner, nt));
    }

    // 4. L2_NORM, SILU, SIGMOID, SOFTPLUS
    for (int64_t M : u_m) {
        // L2_NORM [128, 16, M]
        {
            struct l2_builder : simple_graph_builder {
                int64_t M;
                explicit l2_builder(int64_t m) : M(m) {}
                ggml_tensor * build(ggml_context * in_ctx, ggml_context * g_ctx, ggml_cgraph * gf,
                                    std::vector<leaf_init> & leaves, int ch) const override {
                    ggml_tensor * x = ggml_new_tensor_3d(in_ctx, GGML_TYPE_F32, 128, 16, M);
                    leaves.push_back({ x, make_tensor_bytes(GGML_TYPE_F32, 128, 16 * M, 731u) });
                    ggml_tensor * first = nullptr;
                    for (int i = 0; i < ch; ++i) {
                        ggml_tensor * y = ggml_l2_norm(g_ctx, x, 1e-6f);
                        ggml_build_forward_expand(gf, y);
                        if (i == 0) first = y;
                    }
                    return first;
                }
            };
            graph_case_spec spec;
            spec.suite = "gdn";
            spec.name  = "gdn_l2_norm_128x16_m" + std::to_string(M);
            spec.op    = "L2_NORM";
            spec.type  = "f32";
            spec.shape = "128x16x" + std::to_string(M);
            spec.flops = 3.0 * static_cast<double>(128 * 16 * M);
            spec.bytes = 2.0 * static_cast<double>(128 * 16 * M * sizeof(float));
            spec.chain = chain;
            run_simple_graph_case(env, spec, l2_builder(M));
        }

        // SILU [4096, M]
        {
            struct silu_builder : simple_graph_builder {
                int64_t M;
                explicit silu_builder(int64_t m) : M(m) {}
                ggml_tensor * build(ggml_context * in_ctx, ggml_context * g_ctx, ggml_cgraph * gf,
                                    std::vector<leaf_init> & leaves, int ch) const override {
                    ggml_tensor * x = ggml_new_tensor_2d(in_ctx, GGML_TYPE_F32, 4096, M);
                    leaves.push_back({ x, make_tensor_bytes(GGML_TYPE_F32, 4096, M, 732u, -3.0f, 3.0f) });
                    ggml_tensor * first = nullptr;
                    for (int i = 0; i < ch; ++i) {
                        ggml_tensor * y = ggml_silu(g_ctx, x);
                        ggml_build_forward_expand(gf, y);
                        if (i == 0) first = y;
                    }
                    return first;
                }
            };
            graph_case_spec spec;
            spec.suite = "gdn";
            spec.name  = "gdn_silu_4096_m" + std::to_string(M);
            spec.op    = "SILU";
            spec.type  = "f32";
            spec.shape = "4096x" + std::to_string(M);
            spec.flops = 4.0 * static_cast<double>(4096 * M);
            spec.bytes = 2.0 * static_cast<double>(4096 * M * sizeof(float));
            spec.chain = chain;
            run_simple_graph_case(env, spec, silu_builder(M));
        }

        // SIGMOID [4096, M]
        {
            struct sig_builder : simple_graph_builder {
                int64_t M;
                explicit sig_builder(int64_t m) : M(m) {}
                ggml_tensor * build(ggml_context * in_ctx, ggml_context * g_ctx, ggml_cgraph * gf,
                                    std::vector<leaf_init> & leaves, int ch) const override {
                    ggml_tensor * x = ggml_new_tensor_2d(in_ctx, GGML_TYPE_F32, 4096, M);
                    leaves.push_back({ x, make_tensor_bytes(GGML_TYPE_F32, 4096, M, 733u, -3.0f, 3.0f) });
                    ggml_tensor * first = nullptr;
                    for (int i = 0; i < ch; ++i) {
                        ggml_tensor * y = ggml_sigmoid(g_ctx, x);
                        ggml_build_forward_expand(gf, y);
                        if (i == 0) first = y;
                    }
                    return first;
                }
            };
            graph_case_spec spec;
            spec.suite = "gdn";
            spec.name  = "gdn_sigmoid_4096_m" + std::to_string(M);
            spec.op    = "SIGMOID";
            spec.type  = "f32";
            spec.shape = "4096x" + std::to_string(M);
            spec.flops = 3.0 * static_cast<double>(4096 * M);
            spec.bytes = 2.0 * static_cast<double>(4096 * M * sizeof(float));
            spec.chain = chain;
            run_simple_graph_case(env, spec, sig_builder(M));
        }

        // SOFTPLUS [16, M]
        {
            struct sp_builder : simple_graph_builder {
                int64_t M;
                explicit sp_builder(int64_t m) : M(m) {}
                ggml_tensor * build(ggml_context * in_ctx, ggml_context * g_ctx, ggml_cgraph * gf,
                                    std::vector<leaf_init> & leaves, int ch) const override {
                    ggml_tensor * x = ggml_new_tensor_2d(in_ctx, GGML_TYPE_F32, 16, M);
                    leaves.push_back({ x, make_tensor_bytes(GGML_TYPE_F32, 16, M, 734u, -3.0f, 3.0f) });
                    ggml_tensor * first = nullptr;
                    for (int i = 0; i < ch; ++i) {
                        ggml_tensor * y = ggml_softplus(g_ctx, x);
                        ggml_build_forward_expand(gf, y);
                        if (i == 0) first = y;
                    }
                    return first;
                }
            };
            graph_case_spec spec;
            spec.suite = "gdn";
            spec.name  = "gdn_softplus_16_m" + std::to_string(M);
            spec.op    = "SOFTPLUS";
            spec.type  = "f32";
            spec.shape = "16x" + std::to_string(M);
            spec.flops = 3.0 * static_cast<double>(16 * M);
            spec.bytes = 2.0 * static_cast<double>(16 * M * sizeof(float));
            spec.chain = chain;
            run_simple_graph_case(env, spec, sp_builder(M));
        }
    }
}

// ============================================================================
// Suite 5: elem (Norms, RoPE, SwiGLU, Binary, Router, GET_ROWS / SET_ROWS)
// ============================================================================
static void run_suite_elem(bench_env & env) {
    const int                  chain = std::max(1, env.cfg.chain);
    const std::vector<int64_t> ms    = env.cfg.quick ? std::vector<int64_t>{ 1, 128 } :
                                                       std::vector<int64_t>{ 1, 128, 512 };

    for (int64_t M : ms) {
        // RMS_NORM [2560, M]
        {
            struct rms_builder : simple_graph_builder {
                int64_t M;
                explicit rms_builder(int64_t m) : M(m) {}
                ggml_tensor * build(ggml_context * in_ctx, ggml_context * g_ctx, ggml_cgraph * gf,
                                    std::vector<leaf_init> & leaves, int ch) const override {
                    ggml_tensor * x = ggml_new_tensor_2d(in_ctx, GGML_TYPE_F32, 2560, M);
                    leaves.push_back({ x, make_tensor_bytes(GGML_TYPE_F32, 2560, M, 801u) });
                    ggml_tensor * first = nullptr;
                    for (int i = 0; i < ch; ++i) {
                        ggml_tensor * y = ggml_rms_norm(g_ctx, x, 1e-6f);
                        ggml_build_forward_expand(gf, y);
                        if (i == 0) first = y;
                    }
                    return first;
                }
            };
            graph_case_spec spec;
            spec.suite = "elem";
            spec.name  = "elem_rms_norm_2560_m" + std::to_string(M);
            spec.op    = "RMS_NORM";
            spec.type  = "f32";
            spec.shape = "2560x" + std::to_string(M);
            spec.flops = 3.0 * static_cast<double>(2560 * M);
            spec.bytes = 2.0 * static_cast<double>(2560 * M * sizeof(float));
            spec.chain = chain;
            run_simple_graph_case(env, spec, rms_builder(M));
        }

        // RMS_NORM+MUL 2-op chain [2560, M] * [2560]
        // Isolates SPACEMIT0's SPACEMIT_OP_RMS_NORM_MUL fusion vs FlagOS's 2-step wave.
        {
            struct rms_mul_builder : simple_graph_builder {
                int64_t M;
                explicit rms_mul_builder(int64_t m) : M(m) {}
                ggml_tensor * build(ggml_context * in_ctx, ggml_context * g_ctx, ggml_cgraph * gf,
                                    std::vector<leaf_init> & leaves, int ch) const override {
                    ggml_tensor * x = ggml_new_tensor_2d(in_ctx, GGML_TYPE_F32, 2560, M);
                    ggml_tensor * w = ggml_new_tensor_1d(in_ctx, GGML_TYPE_F32, 2560);
                    leaves.push_back({ x, make_tensor_bytes(GGML_TYPE_F32, 2560, M, 802u) });
                    leaves.push_back({ w, make_tensor_bytes(GGML_TYPE_F32, 2560, 1, 803u, 0.5f, 1.5f) });
                    ggml_tensor * first = nullptr;
                    for (int i = 0; i < ch; ++i) {
                        ggml_tensor * r = ggml_rms_norm(g_ctx, x, 1e-6f);
                        ggml_tensor * y = ggml_mul(g_ctx, r, w);
                        ggml_build_forward_expand(gf, y);
                        if (i == 0) first = y;
                    }
                    return first;
                }
            };
            graph_case_spec spec;
            spec.suite = "elem";
            spec.name  = "elem_rms_norm_mul_2560_m" + std::to_string(M);
            spec.op    = "RMS_NORM+MUL";
            spec.type  = "f32";
            spec.shape = "2560x" + std::to_string(M);
            spec.flops = 4.0 * static_cast<double>(2560 * M);
            spec.bytes = static_cast<double>((2 * 2560 * M + 2560) * sizeof(float));
            spec.chain = chain;
            run_simple_graph_case(env, spec, rms_mul_builder(M));
        }

        // ROPE normal & neox [128, 32, M]
        for (int mode : { GGML_ROPE_TYPE_NORMAL, GGML_ROPE_TYPE_NEOX }) {
            struct rope_builder : simple_graph_builder {
                int64_t M;
                int     mode;
                rope_builder(int64_t m, int md) : M(m), mode(md) {}
                ggml_tensor * build(ggml_context * in_ctx, ggml_context * g_ctx, ggml_cgraph * gf,
                                    std::vector<leaf_init> & leaves, int ch) const override {
                    ggml_tensor *        x   = ggml_new_tensor_3d(in_ctx, GGML_TYPE_F32, 128, 32, M);
                    ggml_tensor *        pos = ggml_new_tensor_1d(in_ctx, GGML_TYPE_I32, M);
                    std::vector<int32_t> pos_vals(static_cast<size_t>(M));
                    for (int64_t i = 0; i < M; ++i) {
                        pos_vals[static_cast<size_t>(i)] = static_cast<int32_t>(100 + i);
                    }
                    std::vector<uint8_t> pos_bytes(pos_vals.size() * sizeof(int32_t));
                    std::memcpy(pos_bytes.data(), pos_vals.data(), pos_bytes.size());
                    leaves.push_back({ x, make_tensor_bytes(GGML_TYPE_F32, 128, 32 * M, 804u) });
                    leaves.push_back({ pos, pos_bytes });
                    ggml_tensor * first = nullptr;
                    for (int i = 0; i < ch; ++i) {
                        ggml_tensor * y = ggml_rope_ext(g_ctx, x, pos, nullptr, 128, mode, 0, 1000000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
                        ggml_build_forward_expand(gf, y);
                        if (i == 0) first = y;
                    }
                    return first;
                }
            };
            graph_case_spec spec;
            spec.suite = "elem";
            spec.name  = std::string("elem_rope_") + (mode == GGML_ROPE_TYPE_NEOX ? "neox" : "norm") +
                         "_128x32_m" + std::to_string(M);
            spec.op    = "ROPE";
            spec.type  = "f32";
            spec.shape = "128x32x" + std::to_string(M);
            spec.flops = 6.0 * static_cast<double>(128 * 32 * M);
            spec.bytes = 2.0 * static_cast<double>(128 * 32 * M * sizeof(float));
            spec.chain = chain;
            run_simple_graph_case(env, spec, rope_builder(M, mode));
        }

        // SWIGLU split [9728, M]
        {
            struct swiglu_builder : simple_graph_builder {
                int64_t M;
                explicit swiglu_builder(int64_t m) : M(m) {}
                ggml_tensor * build(ggml_context * in_ctx, ggml_context * g_ctx, ggml_cgraph * gf,
                                    std::vector<leaf_init> & leaves, int ch) const override {
                    ggml_tensor * a = ggml_new_tensor_2d(in_ctx, GGML_TYPE_F32, 9728, M);
                    ggml_tensor * b = ggml_new_tensor_2d(in_ctx, GGML_TYPE_F32, 9728, M);
                    leaves.push_back({ a, make_tensor_bytes(GGML_TYPE_F32, 9728, M, 805u, -3.0f, 3.0f) });
                    leaves.push_back({ b, make_tensor_bytes(GGML_TYPE_F32, 9728, M, 806u, -1.0f, 1.0f) });
                    ggml_tensor * first = nullptr;
                    for (int i = 0; i < ch; ++i) {
                        ggml_tensor * y = ggml_swiglu_split(g_ctx, a, b);
                        ggml_build_forward_expand(gf, y);
                        if (i == 0) first = y;
                    }
                    return first;
                }
            };
            graph_case_spec spec;
            spec.suite = "elem";
            spec.name  = "elem_swiglu_9728_m" + std::to_string(M);
            spec.op    = "SWIGLU";
            spec.type  = "f32";
            spec.shape = "9728x" + std::to_string(M);
            spec.flops = 5.0 * static_cast<double>(9728 * M);
            spec.bytes = 3.0 * static_cast<double>(9728 * M * sizeof(float));
            spec.chain = chain;
            run_simple_graph_case(env, spec, swiglu_builder(M));
        }

        // ADD [2560, M], MUL [2560, M], MUL broadcast [2560, M] * [2560]
        {
            struct bin_builder : simple_graph_builder {
                int64_t M;
                int     kind; // 0=add, 1=mul, 2=mul_bcast
                bin_builder(int64_t m, int k) : M(m), kind(k) {}
                ggml_tensor * build(ggml_context * in_ctx, ggml_context * g_ctx, ggml_cgraph * gf,
                                    std::vector<leaf_init> & leaves, int ch) const override {
                    ggml_tensor * a = ggml_new_tensor_2d(in_ctx, GGML_TYPE_F32, 2560, M);
                    ggml_tensor * b = kind == 2 ? ggml_new_tensor_1d(in_ctx, GGML_TYPE_F32, 2560) :
                                                  ggml_new_tensor_2d(in_ctx, GGML_TYPE_F32, 2560, M);
                    leaves.push_back({ a, make_tensor_bytes(GGML_TYPE_F32, 2560, M, 807u) });
                    leaves.push_back({ b, make_tensor_bytes(GGML_TYPE_F32, 2560, kind == 2 ? 1 : M, 808u) });
                    ggml_tensor * first = nullptr;
                    for (int i = 0; i < ch; ++i) {
                        ggml_tensor * y = kind == 0 ? ggml_add(g_ctx, a, b) : ggml_mul(g_ctx, a, b);
                        ggml_build_forward_expand(gf, y);
                        if (i == 0) first = y;
                    }
                    return first;
                }
            };
            const char * names[3] = { "elem_add_2560_m", "elem_mul_2560_m", "elem_mul_bcast_2560_m" };
            const char * ops[3]   = { "ADD", "MUL", "MUL" };
            for (int k = 0; k < 3; ++k) {
                graph_case_spec spec;
                spec.suite = "elem";
                spec.name  = std::string(names[k]) + std::to_string(M);
                spec.op    = ops[k];
                spec.type  = "f32";
                spec.shape = "2560x" + std::to_string(M);
                spec.flops = static_cast<double>(2560 * M);
                spec.bytes = static_cast<double>((k == 2 ? (2 * 2560 * M + 2560) : (3 * 2560 * M)) * sizeof(float));
                spec.chain = chain;
                run_simple_graph_case(env, spec, bin_builder(M, k));
            }
        }

        // Router ops: SOFT_MAX [256, M], ARGSORT [256, M], SUM_ROWS [8, M], CLAMP [8, M], DIV [8, M]/[1, M]
        {
            struct sm_builder : simple_graph_builder {
                int64_t M;
                explicit sm_builder(int64_t m) : M(m) {}
                ggml_tensor * build(ggml_context * in_ctx, ggml_context * g_ctx, ggml_cgraph * gf,
                                    std::vector<leaf_init> & leaves, int ch) const override {
                    ggml_tensor * x = ggml_new_tensor_2d(in_ctx, GGML_TYPE_F32, 256, M);
                    leaves.push_back({ x, make_tensor_bytes(GGML_TYPE_F32, 256, M, 809u, -2.0f, 2.0f) });
                    ggml_tensor * first = nullptr;
                    for (int i = 0; i < ch; ++i) {
                        ggml_tensor * y = ggml_soft_max_ext(g_ctx, x, nullptr, 1.0f, 0.0f);
                        ggml_build_forward_expand(gf, y);
                        if (i == 0) first = y;
                    }
                    return first;
                }
            };
            graph_case_spec spec;
            spec.suite = "elem";
            spec.name  = "elem_soft_max_256_m" + std::to_string(M);
            spec.op    = "SOFT_MAX";
            spec.type  = "f32";
            spec.shape = "256x" + std::to_string(M);
            spec.flops = 5.0 * static_cast<double>(256 * M);
            spec.bytes = 2.0 * static_cast<double>(256 * M * sizeof(float));
            spec.chain = chain;
            run_simple_graph_case(env, spec, sm_builder(M));
        }

        {
            struct as_builder : simple_graph_builder {
                int64_t M;
                explicit as_builder(int64_t m) : M(m) {}
                ggml_tensor * build(ggml_context * in_ctx, ggml_context * g_ctx, ggml_cgraph * gf,
                                    std::vector<leaf_init> & leaves, int ch) const override {
                    ggml_tensor *      x = ggml_new_tensor_2d(in_ctx, GGML_TYPE_F32, 256, M);
                    // Distinct values per row so sort order is unambiguous during --verify.
                    std::vector<float> vals(static_cast<size_t>(256 * M));
                    std::mt19937       rng(810u);
                    for (int64_t r = 0; r < M; ++r) {
                        for (int64_t c = 0; c < 256; ++c) {
                            vals[static_cast<size_t>(r * 256 + c)] = static_cast<float>(c);
                        }
                        std::shuffle(vals.begin() + r * 256, vals.begin() + (r + 1) * 256, rng);
                    }
                    std::vector<uint8_t> bytes(vals.size() * sizeof(float));
                    std::memcpy(bytes.data(), vals.data(), bytes.size());
                    leaves.push_back({ x, bytes });
                    ggml_tensor * first = nullptr;
                    for (int i = 0; i < ch; ++i) {
                        ggml_tensor * y = ggml_argsort(g_ctx, x, GGML_SORT_ORDER_DESC);
                        ggml_build_forward_expand(gf, y);
                        if (i == 0) first = y;
                    }
                    return first;
                }
            };
            graph_case_spec spec;
            spec.suite = "elem";
            spec.name  = "elem_argsort_256_m" + std::to_string(M);
            spec.op    = "ARGSORT";
            spec.type  = "f32";
            spec.shape = "256x" + std::to_string(M);
            spec.flops = 0.0;
            spec.bytes = 2.0 * static_cast<double>(256 * M * sizeof(float));
            spec.chain = chain;
            run_simple_graph_case(env, spec, as_builder(M));
        }

        if (!env.cfg.quick || M == 128) {
            // SUM_ROWS [8, M]
            {
                struct sr_builder : simple_graph_builder {
                    int64_t M;
                    explicit sr_builder(int64_t m) : M(m) {}
                    ggml_tensor * build(ggml_context * in_ctx, ggml_context * g_ctx, ggml_cgraph * gf,
                                        std::vector<leaf_init> & leaves, int ch) const override {
                        ggml_tensor * x = ggml_new_tensor_2d(in_ctx, GGML_TYPE_F32, 8, M);
                        leaves.push_back({ x, make_tensor_bytes(GGML_TYPE_F32, 8, M, 811u, 0.01f, 1.0f) });
                        ggml_tensor * first = nullptr;
                        for (int i = 0; i < ch; ++i) {
                            ggml_tensor * y = ggml_sum_rows(g_ctx, x);
                            ggml_build_forward_expand(gf, y);
                            if (i == 0) first = y;
                        }
                        return first;
                    }
                };
                graph_case_spec spec;
                spec.suite = "elem";
                spec.name  = "elem_sum_rows_8_m" + std::to_string(M);
                spec.op    = "SUM_ROWS";
                spec.type  = "f32";
                spec.shape = "8x" + std::to_string(M);
                spec.flops = static_cast<double>(8 * M);
                spec.bytes = static_cast<double>((8 * M + M) * sizeof(float));
                spec.chain = chain;
                run_simple_graph_case(env, spec, sr_builder(M));
            }

            // CLAMP [8, M]
            {
                struct cl_builder : simple_graph_builder {
                    int64_t M;
                    explicit cl_builder(int64_t m) : M(m) {}
                    ggml_tensor * build(ggml_context * in_ctx, ggml_context * g_ctx, ggml_cgraph * gf,
                                        std::vector<leaf_init> & leaves, int ch) const override {
                        ggml_tensor * x = ggml_new_tensor_2d(in_ctx, GGML_TYPE_F32, 8, M);
                        leaves.push_back({ x, make_tensor_bytes(GGML_TYPE_F32, 8, M, 812u, -1.0f, 2.0f) });
                        ggml_tensor * first = nullptr;
                        for (int i = 0; i < ch; ++i) {
                            ggml_tensor * y = ggml_clamp(g_ctx, x, 1e-6f, 1.0f);
                            ggml_build_forward_expand(gf, y);
                            if (i == 0) first = y;
                        }
                        return first;
                    }
                };
                graph_case_spec spec;
                spec.suite = "elem";
                spec.name  = "elem_clamp_8_m" + std::to_string(M);
                spec.op    = "CLAMP";
                spec.type  = "f32";
                spec.shape = "8x" + std::to_string(M);
                spec.flops = static_cast<double>(8 * M);
                spec.bytes = 2.0 * static_cast<double>(8 * M * sizeof(float));
                spec.chain = chain;
                run_simple_graph_case(env, spec, cl_builder(M));
            }

            // DIV [8, M] / [1, M]
            {
                struct div_builder : simple_graph_builder {
                    int64_t M;
                    explicit div_builder(int64_t m) : M(m) {}
                    ggml_tensor * build(ggml_context * in_ctx, ggml_context * g_ctx, ggml_cgraph * gf,
                                        std::vector<leaf_init> & leaves, int ch) const override {
                        ggml_tensor * a = ggml_new_tensor_2d(in_ctx, GGML_TYPE_F32, 8, M);
                        ggml_tensor * b = ggml_new_tensor_2d(in_ctx, GGML_TYPE_F32, 1, M);
                        leaves.push_back({ a, make_tensor_bytes(GGML_TYPE_F32, 8, M, 813u, 0.05f, 1.0f) });
                        leaves.push_back({ b, make_tensor_bytes(GGML_TYPE_F32, 1, M, 814u, 0.5f, 2.0f) });
                        ggml_tensor * first = nullptr;
                        for (int i = 0; i < ch; ++i) {
                            ggml_tensor * y = ggml_div(g_ctx, a, b);
                            ggml_build_forward_expand(gf, y);
                            if (i == 0) first = y;
                        }
                        return first;
                    }
                };
                graph_case_spec spec;
                spec.suite = "elem";
                spec.name  = "elem_div_8_m" + std::to_string(M);
                spec.op    = "DIV";
                spec.type  = "f32";
                spec.shape = "8x" + std::to_string(M);
                spec.flops = static_cast<double>(8 * M);
                spec.bytes = static_cast<double>((16 * M + M) * sizeof(float));
                spec.chain = chain;
                run_simple_graph_case(env, spec, div_builder(M));
            }
        }

        // GET_ROWS: F32, Q6_K, Q4_0 ([2560, 4096], M rows)
        for (enum ggml_type tp : { GGML_TYPE_F32, GGML_TYPE_Q6_K, GGML_TYPE_Q4_0 }) {
            struct gr_builder : simple_graph_builder {
                enum ggml_type tp;
                int64_t        M;
                gr_builder(enum ggml_type t, int64_t m) : tp(t), M(m) {}
                ggml_tensor * build(ggml_context * in_ctx, ggml_context * g_ctx, ggml_cgraph * gf,
                                    std::vector<leaf_init> & leaves, int ch) const override {
                    ggml_tensor * src = ggml_new_tensor_2d(in_ctx, tp, 2560, 4096);
                    // Name quantized table with cache_k_ prefix so FlagOS keeps plain ggml layout (tensor_layout == 0).
                    if (tp != GGML_TYPE_F32) {
                        ggml_set_name(src, "cache_k_embd");
                    }
                    ggml_tensor *        idx = ggml_new_tensor_1d(in_ctx, GGML_TYPE_I32, M);
                    std::vector<int32_t> ids(static_cast<size_t>(M));
                    std::mt19937         rng(815u + static_cast<uint32_t>(M));
                    for (int64_t i = 0; i < M; ++i) {
                        ids[static_cast<size_t>(i)] = static_cast<int32_t>(rng() % 4096);
                    }
                    std::vector<uint8_t> idx_bytes(ids.size() * sizeof(int32_t));
                    std::memcpy(idx_bytes.data(), ids.data(), idx_bytes.size());
                    leaves.push_back({ src, make_tensor_bytes(tp, 2560, 4096, 816u) });
                    leaves.push_back({ idx, idx_bytes });
                    ggml_tensor * first = nullptr;
                    for (int i = 0; i < ch; ++i) {
                        ggml_tensor * y = ggml_get_rows(g_ctx, src, idx);
                        ggml_build_forward_expand(gf, y);
                        if (i == 0) first = y;
                    }
                    return first;
                }
            };
            graph_case_spec spec;
            spec.suite = "elem";
            spec.name  = std::string("elem_get_rows_") + ggml_type_name(tp) + "_2560_m" + std::to_string(M);
            spec.op    = "GET_ROWS";
            spec.type  = ggml_type_name(tp);
            spec.shape = "2560x4096_m" + std::to_string(M);
            spec.flops = 0.0;
            spec.bytes = static_cast<double>(M * (ggml_row_size(tp, 2560) + 2560 * sizeof(float)));
            spec.chain = chain;
            run_simple_graph_case(env, spec, gr_builder(tp, M));
        }

        // SET_ROWS: F16 and Q8_0 KV-cache write ([1024, 4096], M rows)
        for (enum ggml_type tp : { GGML_TYPE_F16, GGML_TYPE_Q8_0 }) {
            struct setr_builder : simple_graph_builder {
                enum ggml_type tp;
                int64_t        M;
                setr_builder(enum ggml_type t, int64_t m) : tp(t), M(m) {}
                ggml_tensor * build(ggml_context * in_ctx, ggml_context * g_ctx, ggml_cgraph * gf,
                                    std::vector<leaf_init> & leaves, int) const override {
                    ggml_tensor * dst = ggml_new_tensor_2d(in_ctx, tp, 1024, 4096);
                    ggml_set_name(dst, "cache_k_0");
                    ggml_tensor *        src = ggml_new_tensor_2d(in_ctx, GGML_TYPE_F32, 1024, M);
                    ggml_tensor *        idx = ggml_new_tensor_1d(in_ctx, GGML_TYPE_I64, M);
                    std::vector<int64_t> ids(static_cast<size_t>(M));
                    for (int64_t i = 0; i < M; ++i) {
                        ids[static_cast<size_t>(i)] = (i * 7) % 4096;
                    }
                    std::vector<uint8_t> idx_bytes(ids.size() * sizeof(int64_t));
                    std::memcpy(idx_bytes.data(), ids.data(), idx_bytes.size());
                    leaves.push_back({ dst, std::vector<uint8_t>(ggml_nbytes(dst), 0) });
                    leaves.push_back({ src, make_tensor_bytes(GGML_TYPE_F32, 1024, M, 817u) });
                    leaves.push_back({ idx, idx_bytes });
                    ggml_tensor * y = ggml_set_rows(g_ctx, dst, src, idx);
                    ggml_build_forward_expand(gf, y);
                    return y;
                }
            };
            graph_case_spec spec;
            spec.suite = "elem";
            spec.name  = std::string("elem_set_rows_") + ggml_type_name(tp) + "_1024_m" + std::to_string(M);
            spec.op    = "SET_ROWS";
            spec.type  = ggml_type_name(tp);
            spec.shape = "1024x4096_m" + std::to_string(M);
            spec.flops = 0.0;
            spec.bytes = static_cast<double>(M * (1024 * sizeof(float) + ggml_row_size(tp, 1024)));
            spec.chain = 1;
            run_simple_graph_case(env, spec, setr_builder(tp, M));
        }
    }
}

// ============================================================================
// Suite 6: repack (Load-time weight repack via ggml_backend_tensor_set)
// ============================================================================
static void run_repack_case(
        bench_env &    env,
        enum ggml_type w_type,
        int64_t        K,
        int64_t        N,
        int64_t        n_expert) {
    std::ostringstream cname;
    cname << "repack_" << ggml_type_name(w_type) << "_" << K << "x" << N;
    if (n_expert > 1) {
        cname << "x" << n_expert;
    }
    if (!env.match_case(cname.str())) {
        return;
    }

    const int warmup = std::min(env.cfg.warmup, 2);
    const int iters  = std::min(env.cfg.iters, 10);

    case_result res;
    res.backend = env.cfg.backend_name;
    res.suite   = "repack";
    res.name    = cname.str();
    res.op      = "REPACK";
    res.type    = ggml_type_name(w_type);
    res.shape   = n_expert > 1 ? (std::to_string(K) + "x" + std::to_string(N) + "x" + std::to_string(n_expert)) :
                                 (std::to_string(K) + "x" + std::to_string(N));
    res.cold_mb = 0;
    res.n_ring  = 1;
    res.chain   = 1;
    res.iters   = iters;

    const std::vector<uint8_t> w_bytes = make_tensor_bytes(w_type, K, N * n_expert, 901u + static_cast<uint32_t>(K + N));

    ggml_context * w_ctx = make_meta_ctx(16);
    ggml_tensor *  w     = n_expert > 1 ? ggml_new_tensor_3d(w_ctx, w_type, K, N, n_expert) :
                                          ggml_new_tensor_2d(w_ctx, w_type, K, N);

    ggml_backend_buffer_t w_buf = alloc_ctx_tensors_with_usage(w_ctx, env.target_buft, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    if (w_buf == nullptr) {
        res.note = "alloc failed";
        ggml_free(w_ctx);
        env.record(res);
        return;
    }

    // Check whether target_dev natively supports matmul on this repacked weight.
    ggml_context * probe_ctx = make_meta_ctx(16);
    ggml_tensor *  probe_op  = nullptr;
    if (n_expert > 1) {
        ggml_tensor * px   = ggml_new_tensor_3d(probe_ctx, GGML_TYPE_F32, K, 1, 1);
        ggml_tensor * pids = ggml_new_tensor_2d(probe_ctx, GGML_TYPE_I32, 8, 1);
        probe_op           = ggml_mul_mat_id(probe_ctx, w, px, pids);
    } else {
        ggml_tensor * px = ggml_new_tensor_2d(probe_ctx, GGML_TYPE_F32, K, 1);
        probe_op         = ggml_mul_mat(probe_ctx, w, px);
    }
    const bool supported = ggml_backend_dev_supports_op(env.target_dev, probe_op);
    ggml_free(probe_ctx);

    if (!supported) {
        ggml_backend_buffer_free(w_buf);
        ggml_free(w_ctx);
        env.record(res);
        return;
    }

    for (int i = 0; i < warmup; ++i) {
        ggml_backend_tensor_set(w, w_bytes.data(), 0, w_bytes.size());
    }
    std::vector<double> samples;
    samples.reserve(static_cast<size_t>(iters));
    for (int i = 0; i < iters; ++i) {
        const auto t0 = steady_clock::now();
        ggml_backend_tensor_set(w, w_bytes.data(), 0, w_bytes.size());
        const auto t1 = steady_clock::now();
        samples.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
    }

    res.supported = true;
    summarize_timings(samples, res, 0.0, static_cast<double>(w_bytes.size()));

    ggml_backend_buffer_free(w_buf);
    ggml_free(w_ctx);
    env.record(res);
}

static void run_suite_repack(bench_env & env) {
    if (env.cfg.quick) {
        run_repack_case(env, GGML_TYPE_Q4_0, 2560, 9728, 1);
        run_repack_case(env, GGML_TYPE_Q6_K, 2560, 9728, 1);
        run_repack_case(env, GGML_TYPE_Q4_0, 2048, 512, 256);
        return;
    }

    for (enum ggml_type tp : { GGML_TYPE_Q4_0, GGML_TYPE_Q4_1, GGML_TYPE_Q4_K, GGML_TYPE_Q5_0, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0 }) {
        run_repack_case(env, tp, 2560, 9728, 1);
    }
    run_repack_case(env, GGML_TYPE_Q4_0, 2048, 512, 256);
    run_repack_case(env, GGML_TYPE_Q4_1, 2048, 512, 256);
}

static void print_usage(const char * argv0) {
    std::fprintf(stderr,
                 "Usage: %s -b <DEVICE_NAME> [options]\n"
                 "Options:\n"
                 "  -b, --backend <NAME>   Target ggml device name (e.g. FlagOS:SpacemiT:0, SPACEMIT0, CPU)\n"
                 "  -t, --threads <N>      Thread count for backends exposing set_n_threads (default: 8)\n"
                 "  --suites <CSV>         Comma-separated suites: mm,mmid,fa,gdn,elem,repack\n"
                 "  --cold-mb <MB>         Cold-DRAM weight ring size in MiB (default: 32, 0=cache-hot)\n"
                 "  --warmup <N>           Warmup iterations per case (default: 5)\n"
                 "  --iters <N>            Measured iterations per case (default: 25)\n"
                 "  --chain <N>            Ops chained per graph for elem/gdn (default: 1)\n"
                 "  --verify               Compare output against CPU reference and report NMSE\n"
                 "  --quick                Run reduced matrix for fast smoke runs\n"
                 "  --filter <SUBSTR>      Only run cases whose name contains SUBSTR\n"
                 "  --jsonl <PATH>         Write JSONL records to PATH\n"
                 "  --list-devices         Print available ggml devices and exit\n",
                 argv0);
}

static std::set<std::string> split_csv(const std::string & s) {
    std::set<std::string> out;
    std::stringstream     ss(s);
    std::string           item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) {
            out.insert(item);
        }
    }
    return out;
}

static bool parse_args(int argc, char ** argv, bench_config & cfg) {
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto              need = [&](const char * flag) -> const char * {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Missing value for %s\n", flag);
                return nullptr;
            }
            return argv[++i];
        };

        if (arg == "-h" || arg == "--help") {
            print_usage(argv[0]);
            std::exit(0);
        } else if (arg == "-b" || arg == "--backend") {
            const char * v = need(arg.c_str());
            if (!v) return false;
            cfg.backend_name = v;
        } else if (arg == "-t" || arg == "--threads") {
            const char * v = need(arg.c_str());
            if (!v) return false;
            cfg.n_threads = std::max(1, std::atoi(v));
        } else if (arg == "--suites") {
            const char * v = need(arg.c_str());
            if (!v) return false;
            cfg.suites = split_csv(v);
        } else if (arg == "--cold-mb") {
            const char * v = need(arg.c_str());
            if (!v) return false;
            cfg.cold_mb = std::max(0, std::atoi(v));
        } else if (arg == "--warmup") {
            const char * v = need(arg.c_str());
            if (!v) return false;
            cfg.warmup = std::max(0, std::atoi(v));
        } else if (arg == "--iters") {
            const char * v = need(arg.c_str());
            if (!v) return false;
            cfg.iters = std::max(1, std::atoi(v));
        } else if (arg == "--chain") {
            const char * v = need(arg.c_str());
            if (!v) return false;
            cfg.chain = std::max(1, std::atoi(v));
        } else if (arg == "--verify") {
            cfg.verify = true;
        } else if (arg == "--quick") {
            cfg.quick = true;
        } else if (arg == "--filter") {
            const char * v = need(arg.c_str());
            if (!v) return false;
            cfg.filter = v;
        } else if (arg == "--jsonl") {
            const char * v = need(arg.c_str());
            if (!v) return false;
            cfg.jsonl_path = v;
        } else if (arg == "--list-devices") {
            cfg.list_devices = true;
        } else {
            std::fprintf(stderr, "Unknown argument: %s\n", arg.c_str());
            return false;
        }
    }
    return true;
}

static void maybe_set_threads(ggml_backend_dev_t dev, ggml_backend_t backend, int n_threads) {
    if (dev == nullptr || backend == nullptr) {
        return;
    }
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    if (reg == nullptr) {
        return;
    }
    auto set_n_threads = reinterpret_cast<ggml_backend_set_n_threads_t>(
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads"));
    if (set_n_threads != nullptr) {
        set_n_threads(backend, n_threads);
    }
}

}  // namespace

int main(int argc, char ** argv) {
    bench_env env;
    if (!parse_args(argc, argv, env.cfg)) {
        print_usage(argv[0]);
        return 2;
    }

    ggml_backend_load_all();

    if (env.cfg.list_devices) {
        const size_t n = ggml_backend_dev_count();
        for (size_t i = 0; i < n; ++i) {
            ggml_backend_dev_t dev = ggml_backend_dev_get(i);
            std::printf("%s: %s\n", ggml_backend_dev_name(dev), ggml_backend_dev_description(dev));
        }
        return 0;
    }

    if (env.cfg.backend_name.empty()) {
        std::fprintf(stderr, "Error: -b <DEVICE_NAME> is required (use --list-devices to inspect).\n");
        return 2;
    }

    env.target_dev = ggml_backend_dev_by_name(env.cfg.backend_name.c_str());
    if (env.target_dev == nullptr) {
        std::fprintf(stderr, "Error: device '%s' not found. Available devices:\n", env.cfg.backend_name.c_str());
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            ggml_backend_dev_t dev = ggml_backend_dev_get(i);
            std::fprintf(stderr, "  - %s (%s)\n", ggml_backend_dev_name(dev), ggml_backend_dev_description(dev));
        }
        return 1;
    }

    env.target_backend = ggml_backend_dev_init(env.target_dev, nullptr);
    if (env.target_backend == nullptr) {
        std::fprintf(stderr, "Error: failed to initialize backend '%s'.\n", env.cfg.backend_name.c_str());
        return 1;
    }
    env.target_buft = ggml_backend_dev_buffer_type(env.target_dev);
    maybe_set_threads(env.target_dev, env.target_backend, env.cfg.n_threads);

    env.cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (env.cpu_dev != nullptr) {
        if (env.cpu_dev == env.target_dev) {
            env.cpu_backend = env.target_backend;
            env.cpu_buft    = env.target_buft;
        } else {
            env.cpu_backend = ggml_backend_dev_init(env.cpu_dev, nullptr);
            if (env.cpu_backend != nullptr) {
                env.cpu_buft = ggml_backend_dev_buffer_type(env.cpu_dev);
                maybe_set_threads(env.cpu_dev, env.cpu_backend, std::min(env.cfg.n_threads, 4));
            }
        }
    }

    if (!env.cfg.jsonl_path.empty()) {
        env.jsonl_out.open(env.cfg.jsonl_path, std::ios::out | std::ios::trunc);
        if (!env.jsonl_out.is_open()) {
            std::fprintf(stderr, "Error: cannot open --jsonl output '%s'.\n", env.cfg.jsonl_path.c_str());
            return 1;
        }
    }

    std::printf("# spacemit_op_bench backend=%s cold_mb=%d warmup=%d iters=%d chain=%d verify=%d quick=%d\n",
                env.cfg.backend_name.c_str(), env.cfg.cold_mb, env.cfg.warmup, env.cfg.iters, env.cfg.chain,
                env.cfg.verify ? 1 : 0, env.cfg.quick ? 1 : 0);
    std::fflush(stdout);

    if (env.cfg.suites.count("mm")) {
        run_suite_mm(env);
    }
    if (env.cfg.suites.count("mmid")) {
        run_suite_mmid(env);
    }
    if (env.cfg.suites.count("fa")) {
        run_suite_fa(env);
    }
    if (env.cfg.suites.count("gdn")) {
        run_suite_gdn(env);
    }
    if (env.cfg.suites.count("elem")) {
        run_suite_elem(env);
    }
    if (env.cfg.suites.count("repack")) {
        run_suite_repack(env);
    }

    if (env.jsonl_out.is_open()) {
        env.jsonl_out.close();
    }

    if (env.cpu_backend != nullptr && env.cpu_backend != env.target_backend) {
        ggml_backend_free(env.cpu_backend);
    }
    ggml_backend_free(env.target_backend);
    return 0;
}
