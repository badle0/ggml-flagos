#include "flagos-core-diagnostics.h"

#include "ggml-impl.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {

std::mutex g_diag_mutex;

std::atomic<bool> g_ops_parsed{ false };
std::atomic<bool> g_ops_any{ false };
bool              g_ops_disabled[GGML_OP_COUNT] = {};

std::atomic<bool> g_trace_parsed{ false };
bool              g_trace = false;

std::atomic<bool> g_launch_parsed{ false };
bool              g_launch_per_step = false;

const char * safe_prefix(const char * prefix) {
    return prefix != nullptr && *prefix != '\0' ? prefix : "FlagOS";
}

bool value_is_stderr(const char * value) {
    return value != nullptr && (std::strcmp(value, "-") == 0 || std::strcmp(value, "1") == 0);
}

FILE * counter_stream(bool to_stderr, const std::string & path, const char * what, const std::string & prefix) {
    if (to_stderr) {
        return stderr;
    }
    FILE * f = std::fopen(path.c_str(), "a");
    if (f == nullptr) {
        GGML_LOG_ERROR("%s: cannot write the %s to %s\n", prefix.c_str(), what, path.c_str());
    }
    return f;
}

void parse_disabled_ops(const char * prefix) {
    const char * tag = safe_prefix(prefix);
    std::fill(std::begin(g_ops_disabled), std::end(g_ops_disabled), false);
    bool         any   = false;
    const char * value = std::getenv("GGML_FLAGOS_DISABLE_OPS");
    for (const char * p = value; p != nullptr && *p != '\0';) {
        const char * comma = std::strchr(p, ',');
        const char * end   = comma != nullptr ? comma : p + std::strlen(p);
        while (p < end && std::isspace(static_cast<unsigned char>(*p))) {
            p++;
        }
        while (end > p && std::isspace(static_cast<unsigned char>(end[-1]))) {
            end--;
        }
        const std::string name(p, static_cast<size_t>(end - p));
        if (!name.empty()) {
            bool found = false;
            for (int op = 0; op < GGML_OP_COUNT && !found; op++) {
                if (name == ggml_op_name(static_cast<enum ggml_op>(op))) {
                    g_ops_disabled[op] = true;
                    found = any = true;
                }
            }
            if (!found) {
                GGML_LOG_WARN("%s: GGML_FLAGOS_DISABLE_OPS: %s is no ggml op name; ignored\n", tag, name.c_str());
            }
        }
        p = comma != nullptr ? comma + 1 : end;
    }
    if (any) {
        GGML_LOG_WARN("%s: GGML_FLAGOS_DISABLE_OPS=%s: those ops stay on the CPU\n", tag, value);
    }
    g_ops_any.store(any, std::memory_order_relaxed);
}

uint64_t structure_of(const std::vector<flagos_core_diag_step> & steps) {
    uint64_t   h   = 0xcbf29ce484222325ULL;
    const auto mix = [&h](uint64_t v) { h = (h ^ v) * 0x100000001b3ULL; };
    for (const flagos_core_diag_step & s : steps) {
        mix(s.kernel_id);
        if (s.node != nullptr) {
            mix(static_cast<uint64_t>(s.node->op));
            for (int d = 0; d < GGML_MAX_DIMS; d++) {
                mix(static_cast<uint64_t>(s.node->ne[d]));
            }
            if (s.node->src[0] != nullptr) {
                mix(static_cast<uint64_t>(s.node->src[0]->type));
                mix(static_cast<uint64_t>(s.node->src[0]->ne[0]));
            }
        }
    }
    return h;
}

}  // namespace

std::string flagos_core_tensor_role(const ggml_tensor * t) {
    if (t == nullptr || t->name[0] == '\0') {
        return "-";
    }
    std::string n = t->name;
    n             = n.substr(0, n.find(' '));
    if (n.compare(0, 4, "blk.") == 0 && n.find('.', 4) != std::string::npos) {
        n = n.substr(n.find('.', 4) + 1);
    }
    const std::string weight = ".weight";
    if (n.size() > weight.size() && n.compare(n.size() - weight.size(), weight.size(), weight) == 0) {
        n.resize(n.size() - weight.size());
    }
    const size_t l = n.rfind("_l");
    if (l != std::string::npos && l + 2 < n.size() && n.find_first_not_of("0123456789", l + 2) == std::string::npos) {
        n.resize(l);
    }
    for (char & c : n) {
        if (!std::isalnum(static_cast<unsigned char>(c)) && c != '_' && c != '.' && c != '-') {
            c = '_';
        }
    }
    return n.empty() ? "-" : n;
}

std::string flagos_core_default_step_label(const std::vector<flagos_core_diag_step> & steps, size_t index) {
    const ggml_tensor * n = steps[index].node;
    char                buf[192];
    if (n == nullptr) {
        return steps[index].name != nullptr ? std::string(steps[index].name) : std::string("-");
    }
    std::snprintf(buf, sizeof(buf), "%s r%lld", ggml_op_name(n->op), static_cast<long long>(ggml_nrows(n)));
    return buf;
}

void flagos_core_diagnostics_reset() {
    {
        std::lock_guard<std::mutex> lock(g_diag_mutex);
        g_ops_parsed.store(false, std::memory_order_release);
        g_trace_parsed.store(false, std::memory_order_release);
        g_launch_parsed.store(false, std::memory_order_release);
    }
    flagos_core_plan_mode_reset();
}

flagos_core_launch_kind flagos_core_launch_mode() {
    if (!g_launch_parsed.load(std::memory_order_acquire)) {
        std::lock_guard<std::mutex> lock(g_diag_mutex);
        if (!g_launch_parsed.load(std::memory_order_relaxed)) {
            const char * v    = std::getenv("GGML_FLAGOS_SYNC_LAUNCH");
            g_launch_per_step = v != nullptr && *v != '\0' && std::strcmp(v, "0") != 0;
            g_launch_parsed.store(true, std::memory_order_release);
        }
    }
    return g_launch_per_step ? flagos_core_launch_kind::per_step : flagos_core_launch_kind::per_split;
}

bool flagos_core_op_disabled(enum ggml_op op, const char * log_prefix) {
    if (!g_ops_parsed.load(std::memory_order_acquire)) {
        std::lock_guard<std::mutex> lock(g_diag_mutex);
        if (!g_ops_parsed.load(std::memory_order_relaxed)) {
            parse_disabled_ops(log_prefix);
            g_ops_parsed.store(true, std::memory_order_release);
        }
    }
    return g_ops_any.load(std::memory_order_relaxed) && op >= 0 && op < GGML_OP_COUNT && g_ops_disabled[op];
}

bool flagos_core_trace_launch() {
    if (!g_trace_parsed.load(std::memory_order_acquire)) {
        std::lock_guard<std::mutex> lock(g_diag_mutex);
        if (!g_trace_parsed.load(std::memory_order_relaxed)) {
            const char * v = std::getenv("GGML_FLAGOS_TRACE_LAUNCH");
            g_trace        = v != nullptr && *v != '\0' && std::strcmp(v, "0") != 0;
            g_trace_parsed.store(true, std::memory_order_release);
        }
    }
    return g_trace;
}

void flagos_core_trace_steps(const std::vector<flagos_core_diag_step> & steps, const char * log_prefix) {
    const char * tag = safe_prefix(log_prefix);
    const size_t n   = steps.size();
    for (size_t i = 0; i < n; i++) {
        const ggml_tensor * node = steps[i].node;
        const ggml_tensor * src0 = node != nullptr ? node->src[0] : nullptr;
        GGML_LOG_INFO("%s: step %zu/%zu %s %s %s [%lld,%lld,%lld,%lld] %s %s\n", tag, i + 1, n,
                      steps[i].name != nullptr ? steps[i].name : "-",
                      node != nullptr && node->name[0] != '\0' ? node->name : "-",
                      node != nullptr ? ggml_op_name(node->op) : "-",
                      node != nullptr ? static_cast<long long>(node->ne[0]) : 0LL,
                      node != nullptr ? static_cast<long long>(node->ne[1]) : 0LL,
                      node != nullptr ? static_cast<long long>(node->ne[2]) : 0LL,
                      node != nullptr ? static_cast<long long>(node->ne[3]) : 0LL,
                      src0 != nullptr && src0->name[0] != '\0' ? src0->name : "-",
                      src0 != nullptr ? ggml_type_name(src0->type) : "-");
    }
}

flagos_core_stats_file::flagos_core_stats_file(const char * value, const char * prefix)
    : log_prefix(safe_prefix(prefix)) {
    to_stderr = value_is_stderr(value);
    if (!to_stderr && value != nullptr) {
        path = value;
    }
    if (writing()) {
        GGML_LOG_WARN("%s: the counters (GGML_FLAGOS_STATS) go to %s at exit\n", log_prefix.c_str(),
                      to_stderr ? "stderr" : path.c_str());
    }
}

flagos_core_stats_file * flagos_core_stats_file::get(const char * log_prefix) {
    static flagos_core_stats_file file(std::getenv("GGML_FLAGOS_STATS"), log_prefix);
    return file.writing() ? &file : nullptr;
}

void flagos_core_stats_file::add(const char * launch, int64_t rows, int64_t n_kv, const flagos_core_run_stats & run,
                                 double graph_us, flagos_core_plan_result plan, double lookup_us, double key_us,
                                 const char * device) {
    double kernel_ns = 0.0, busy_ns = 0.0, barrier_ns = 0.0;
    if (run.n_tiles > 0 && run.kernel_ns != nullptr) {
        for (size_t s = 0; s < run.n_steps; s++) {
            uint32_t slowest = 0;
            for (uint32_t t = 0; t < run.n_tiles; t++) {
                const uint32_t ns = run.kernel_ns[t * run.stride + s];
                kernel_ns += ns;
                slowest = std::max(slowest, ns);
            }
            busy_ns += slowest;
        }
    }
    if (run.n_tiles > 0 && run.barrier_ns != nullptr) {
        for (uint32_t t = 0; t < run.n_tiles; t++) {
            barrier_ns += static_cast<double>(run.barrier_ns[t]);
        }
    }
    const int64_t               kv_class = n_kv < 0 ? -1 : n_kv < 1024 ? 0 : n_kv < 4096 ? 1024 : 4096;
    const std::string           dev_key  = device != nullptr && *device != '\0' ? std::string(device) : log_prefix;
    std::lock_guard<std::mutex> lock(mutex);
    totals & k = kinds[std::make_tuple(dev_key, std::string(launch), rows, kv_class)];
    k.graphs++;
    k.steps += run.n_steps;
    k.launches += run.launches;
    k.graph_captures += run.graph_captures;
    k.graph_replays += run.graph_replays;
    k.tiles = run.n_tiles;
    k.graph_us += graph_us;
    k.launch_us += run.launch_us;
    k.kernel_us += kernel_ns / 1e3;
    k.busy_us += busy_ns / 1e3;
    k.barrier_us += barrier_ns / 1e3;
    k.plan_hits_uid += plan == flagos_core_plan_result::hit_uid;
    k.plan_misses += plan == flagos_core_plan_result::miss;
    k.plan_lookup_us += lookup_us;
    k.plan_key_us += key_us;
}

flagos_core_stats_file::~flagos_core_stats_file() {
    if (!writing() || kinds.empty()) {
        return;
    }
    FILE * f = counter_stream(to_stderr, path, "counters", log_prefix);
    if (f == nullptr) {
        return;
    }
    for (const auto & [key, k] : kinds) {
        std::fprintf(f,
                     "{\"device\":\"%s\",\"launch\":\"%s\",\"rows\":%lld,\"kv\":%lld,\"graphs\":%llu,\"steps\":%llu,"
                     "\"launches\":%llu,\"tiles\":%u,\"graph_us\":%.3f,\"launch_us\":%.3f,\"kernel_us\":%.3f,"
                     "\"busy_us\":%.3f,\"barrier_us\":%.3f,\"plan_hits_uid\":%llu,\"plan_misses\":%llu,"
                     "\"plan_lookup_us\":%.3f,\"plan_key_us\":%.3f,\"graph_captures\":%llu,\"graph_replays\":%llu}\n",
                     std::get<0>(key).c_str(), std::get<1>(key).c_str(), (long long) std::get<2>(key),
                     (long long) std::get<3>(key), (unsigned long long) k.graphs, (unsigned long long) k.steps,
                     (unsigned long long) k.launches, k.tiles, k.graph_us, k.launch_us, k.kernel_us, k.busy_us,
                     k.barrier_us, (unsigned long long) k.plan_hits_uid, (unsigned long long) k.plan_misses,
                     k.plan_lookup_us, k.plan_key_us, (unsigned long long) k.graph_captures,
                     (unsigned long long) k.graph_replays);
    }
    if (to_stderr) {
        std::fflush(f);
    } else {
        std::fclose(f);
    }
}

flagos_core_op_stats_file::flagos_core_op_stats_file(const char * value, const char * prefix)
    : log_prefix(safe_prefix(prefix)) {
    to_stderr = value_is_stderr(value);
    if (!to_stderr && value != nullptr) {
        path = value;
    }
    if (writing()) {
        GGML_LOG_WARN("%s: the op counters (GGML_FLAGOS_OP_STATS) go to %s at exit\n", log_prefix.c_str(),
                      to_stderr ? "stderr" : path.c_str());
    }
}

flagos_core_op_stats_file * flagos_core_op_stats_file::get(const char * log_prefix) {
    static flagos_core_op_stats_file file(std::getenv("GGML_FLAGOS_OP_STATS"), log_prefix);
    return file.writing() ? &file : nullptr;
}

void flagos_core_op_stats_file::sums::assign(size_t n, uint32_t tiles) {
    kernel_ns.assign(n, 0.0);
    busy_ns.assign(n, 0.0);
    wall_ns.assign(n, 0.0);
    tile_ns.assign(n * tiles, 0.0);
    slowest.assign(n * tiles, 0);
}

void flagos_core_op_stats_file::sums::add(const flagos_core_run_stats & run, size_t n, uint32_t tiles) {
    launch_us += run.launch_us;
    for (size_t s = 0; s < n; s++) {
        uint32_t slowest_ns = 0, at = 0;
        for (uint32_t t = 0; t < tiles; t++) {
            const uint32_t kernel = run.kernel_ns[t * run.stride + s];
            kernel_ns[s] += kernel;
            wall_ns[s] += static_cast<double>(kernel) + run.step_barrier_ns[t * run.stride + s];
            tile_ns[s * tiles + t] += kernel;
            if (kernel > slowest_ns) {
                slowest_ns = kernel;
                at         = t;
            }
        }
        busy_ns[s] += slowest_ns;
        slowest[s * tiles + at]++;
    }
}

void flagos_core_op_stats_file::add(const char * launch, int64_t rows, int64_t n_kv,
                                    const std::vector<flagos_core_diag_step> & steps, const flagos_core_run_stats & run,
                                    flagos_core_step_label_fn step_label, const char * device) {
    const size_t   n     = steps.size();
    const uint32_t tiles = run.n_tiles;
    if (run.n_steps != n || tiles == 0 || run.kernel_ns == nullptr || run.step_barrier_ns == nullptr) {
        return;
    }
    const uint64_t              shape   = structure_of(steps);
    const std::string           dev_key = device != nullptr && *device != '\0' ? std::string(device) : log_prefix;
    std::lock_guard<std::mutex> lock(mutex);
    totals &                    k = kinds[std::make_tuple(dev_key, std::string(launch), rows, n_kv, shape)];
    if (!k.seen) {
        k.seen  = true;
        k.tiles = tiles;
        for (size_t s = 0; s < n; s++) {
            k.labels.push_back(step_label != nullptr ? step_label(steps, s) : flagos_core_default_step_label(steps, s));
        }
        k.first.assign(n, tiles);
        k.later.assign(n, tiles);
        k.first.add(run, n, tiles);
        return;
    }
    if (k.tiles != tiles) {
        return;
    }
    k.graphs++;
    k.later.add(run, n, tiles);
}

void flagos_core_op_stats_file::write_kind(FILE * f,
                                           const std::tuple<std::string, std::string, int64_t, int64_t, uint64_t> & key,
                                           const totals & k, const sums & sum, uint64_t graphs, bool first) {
    std::vector<std::string>                   names;
    std::map<std::string, std::vector<size_t>> steps_of;
    std::vector<size_t>                        all(k.labels.size());
    for (size_t s = 0; s < k.labels.size(); s++) {
        std::vector<size_t> & of = steps_of[k.labels[s]];
        if (of.empty()) {
            names.push_back(k.labels[s]);
        }
        of.push_back(s);
        all[s] = s;
    }
    names.push_back("(all)");
    steps_of["(all)"] = all;
    const double per = 1e3 * static_cast<double>(std::max<uint64_t>(graphs, 1));
    for (const std::string & name : names) {
        double                kernel = 0.0, busy = 0.0, wall = 0.0;
        std::vector<double>   tile(k.tiles, 0.0);
        std::vector<uint64_t> slowest(k.tiles, 0);
        for (size_t s : steps_of[name]) {
            kernel += sum.kernel_ns[s];
            busy += sum.busy_ns[s];
            wall += sum.wall_ns[s];
            for (uint32_t t = 0; t < k.tiles; t++) {
                tile[t] += sum.tile_ns[s * k.tiles + t];
                slowest[t] += sum.slowest[s * k.tiles + t];
            }
        }
        std::string tile_us, slowest_n;
        for (uint32_t t = 0; t < k.tiles; t++) {
            char v[48];
            std::snprintf(v, sizeof(v), "%s%.3f", t > 0 ? "," : "", tile[t] / per);
            tile_us += v;
            std::snprintf(v, sizeof(v), "%s%llu", t > 0 ? "," : "", static_cast<unsigned long long>(slowest[t]));
            slowest_n += v;
        }
        std::fprintf(f,
                     "{\"device\":\"%s\",\"launch\":\"%s\",\"rows\":%lld,\"n_kv\":%lld,\"structure\":\"%016llx\","
                     "\"steps\":%zu,\"tiles\":%u,\"graphs\":%llu,%s\"label\":\"%s\",\"n\":%zu,\"wall_us\":%.3f,"
                     "\"kernel_us\":%.3f,\"busy_us\":%.3f,\"launch_us\":%.3f,\"tile_us\":[%s],\"slowest\":[%s]}\n",
                     std::get<0>(key).c_str(), std::get<1>(key).c_str(), static_cast<long long>(std::get<2>(key)),
                     static_cast<long long>(std::get<3>(key)), static_cast<unsigned long long>(std::get<4>(key)),
                     k.labels.size(), k.tiles, static_cast<unsigned long long>(graphs), first ? "\"first\":1," : "",
                     name.c_str(), steps_of[name].size(), wall / k.tiles / per, kernel / k.tiles / per, busy / per,
                     name == "(all)" ? 1e3 * sum.launch_us / per : 0.0, tile_us.c_str(), slowest_n.c_str());
    }
}

flagos_core_op_stats_file::~flagos_core_op_stats_file() {
    if (!writing() || kinds.empty()) {
        return;
    }
    FILE * f = counter_stream(to_stderr, path, "op counters", log_prefix);
    if (f == nullptr) {
        return;
    }
    for (const auto & [key, k] : kinds) {
        write_kind(f, key, k, k.later, k.graphs, false);
        write_kind(f, key, k, k.first, 1, true);
    }
    if (to_stderr) {
        std::fflush(f);
    } else {
        std::fclose(f);
    }
}
