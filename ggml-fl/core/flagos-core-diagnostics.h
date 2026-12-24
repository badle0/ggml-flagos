#pragma once

#include "flagos-core-plan.h"
#include "flagos-core-stats.h"

#include "ggml.h"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <map>
#include <mutex>
#include <string>
#include <tuple>
#include <vector>

struct flagos_core_run_stats_store : flagos_core_run_stats {
    std::vector<uint32_t> kernel_ns_rows;
    std::vector<uint32_t> step_barrier_ns_rows;
    std::vector<uint64_t> barrier_ns_rows;

    flagos_core_run_stats_store() : flagos_core_run_stats() {}

    flagos_core_run_stats_store(const flagos_core_run_stats_store &)             = delete;
    flagos_core_run_stats_store & operator=(const flagos_core_run_stats_store &) = delete;

    void reset(size_t graph_steps, uint32_t tiles) {
        stride         = graph_steps;
        n_steps        = 0;
        n_tiles        = 0;
        launches       = 0;
        graph_captures = 0;
        graph_replays  = 0;
        launch_us      = 0;
        if (tiles > 0 && kernel_ns_rows.size() < tiles * stride) {
            kernel_ns_rows.resize(tiles * stride);
            step_barrier_ns_rows.resize(tiles * stride);
        }
        barrier_ns_rows.assign(tiles, 0);
        max_tiles       = tiles;
        kernel_ns       = tiles > 0 ? kernel_ns_rows.data() : nullptr;
        step_barrier_ns = tiles > 0 ? step_barrier_ns_rows.data() : nullptr;
        barrier_ns      = tiles > 0 ? barrier_ns_rows.data() : nullptr;
    }
};

// Diagnostic description of one execution step (built only when trace or op stats are enabled).
struct flagos_core_diag_step {
    uint64_t            kernel_id = 0;
    const ggml_tensor * node      = nullptr;
    const char *        name      = nullptr;
};

using flagos_core_step_label_fn = std::string (*)(const std::vector<flagos_core_diag_step> & steps, size_t index);

void flagos_core_diagnostics_reset();

enum class flagos_core_launch_kind {
    per_split,
    per_step,
};

flagos_core_launch_kind flagos_core_launch_mode();
bool                    flagos_core_op_disabled(enum ggml_op op, const char * log_prefix = "FlagOS");
bool                    flagos_core_trace_launch();

void flagos_core_trace_steps(const std::vector<flagos_core_diag_step> & steps, const char * log_prefix = "FlagOS");

std::string flagos_core_tensor_role(const ggml_tensor * t);
std::string flagos_core_default_step_label(const std::vector<flagos_core_diag_step> & steps, size_t index);

class flagos_core_stats_file {
  public:
    static flagos_core_stats_file * get(const char * log_prefix = "FlagOS");

    void add(const char * launch, int64_t rows, int64_t n_kv, const flagos_core_run_stats & run, double graph_us,
             flagos_core_plan_result plan, double lookup_us, double key_us, const char * device = nullptr);

    ~flagos_core_stats_file();

    explicit flagos_core_stats_file(const char * value, const char * log_prefix = "FlagOS");

    flagos_core_stats_file(const flagos_core_stats_file &)             = delete;
    flagos_core_stats_file & operator=(const flagos_core_stats_file &) = delete;

  private:
    bool writing() const { return to_stderr || !path.empty(); }

    struct totals {
        uint64_t graphs = 0, steps = 0, launches = 0, graph_captures = 0, graph_replays = 0;
        uint32_t tiles  = 0;
        double   graph_us = 0.0, launch_us = 0.0, kernel_us = 0.0, busy_us = 0.0, barrier_us = 0.0;
        uint64_t plan_hits_uid = 0, plan_misses = 0;
        double   plan_lookup_us = 0.0, plan_key_us = 0.0;
    };

    std::string                                                              log_prefix;
    std::string                                                              path;
    bool                                                                     to_stderr = false;
    std::mutex                                                               mutex;
    std::map<std::tuple<std::string, std::string, int64_t, int64_t>, totals> kinds;
};

class flagos_core_op_stats_file {
  public:
    static flagos_core_op_stats_file * get(const char * log_prefix = "FlagOS");

    void add(const char * launch, int64_t rows, int64_t n_kv, const std::vector<flagos_core_diag_step> & steps,
             const flagos_core_run_stats & run, flagos_core_step_label_fn step_label = nullptr,
             const char * device = nullptr);

    ~flagos_core_op_stats_file();

    explicit flagos_core_op_stats_file(const char * value, const char * log_prefix = "FlagOS");

    flagos_core_op_stats_file(const flagos_core_op_stats_file &)             = delete;
    flagos_core_op_stats_file & operator=(const flagos_core_op_stats_file &) = delete;

  private:
    bool writing() const { return to_stderr || !path.empty(); }

    struct sums {
        double                launch_us = 0.0;
        std::vector<double>   kernel_ns, busy_ns, wall_ns;
        std::vector<double>   tile_ns;
        std::vector<uint64_t> slowest;

        void assign(size_t n, uint32_t tiles);
        void add(const flagos_core_run_stats & run, size_t n, uint32_t tiles);
    };

    struct totals {
        uint32_t                 tiles  = 0;
        uint64_t                 graphs = 0;
        bool                     seen   = false;
        std::vector<std::string> labels;
        sums                     first;
        sums                     later;
    };

    static void write_kind(FILE * f, const std::tuple<std::string, std::string, int64_t, int64_t, uint64_t> & key,
                           const totals & k, const sums & s, uint64_t graphs, bool first);

    std::string                                                                        log_prefix;
    std::string                                                                        path;
    bool                                                                               to_stderr = false;
    std::mutex                                                                         mutex;
    std::map<std::tuple<std::string, std::string, int64_t, int64_t, uint64_t>, totals> kinds;
};
