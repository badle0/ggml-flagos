#pragma once

// Thin SpacemiT wrapper over the shared diagnostics layer (core/flagos-core-diagnostics.h).
// Keeps spacemit_run_stats_store intact for the K3 C11 plugin boundary (flagos-spacemit-stats.h).

#include "core/flagos-core-diagnostics.h"
#include "flagos-spacemit-plan.h"
#include "flagos-spacemit-plugin.h"
#include "flagos-spacemit-stats.h"

#include "ggml.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

struct spacemit_run_stats_store : spacemit_run_stats {
    std::vector<uint32_t> kernel_ns_rows;
    std::vector<uint32_t> step_barrier_ns_rows;
    std::vector<uint64_t> barrier_ns_rows;

    spacemit_run_stats_store() : spacemit_run_stats() {}

    spacemit_run_stats_store(const spacemit_run_stats_store &)             = delete;
    spacemit_run_stats_store & operator=(const spacemit_run_stats_store &) = delete;

    void reset(size_t graph_steps, uint32_t tiles) {
        stride    = graph_steps;
        n_steps   = 0;
        n_tiles   = 0;
        launches  = 0;
        launch_us = 0;
        if (kernel_ns_rows.size() < tiles * stride) {
            kernel_ns_rows.resize(tiles * stride);
            step_barrier_ns_rows.resize(tiles * stride);
        }
        barrier_ns_rows.assign(tiles, 0);
        max_tiles       = tiles;
        kernel_ns       = kernel_ns_rows.data();
        step_barrier_ns = step_barrier_ns_rows.data();
        barrier_ns      = barrier_ns_rows.data();
    }
};

inline flagos_core_run_stats spacemit_run_stats_to_core(const spacemit_run_stats & run) {
    flagos_core_run_stats out = {};
    out.stride                = run.stride;
    out.n_steps               = run.n_steps;
    out.n_tiles               = run.n_tiles;
    out.max_tiles             = run.max_tiles;
    out.launches              = run.launches;
    out.launch_us             = run.launch_us;
    out.kernel_ns             = run.kernel_ns;
    out.step_barrier_ns       = run.step_barrier_ns;
    out.barrier_ns            = run.barrier_ns;
    return out;
}

inline std::vector<flagos_core_diag_step> spacemit_diag_steps_from(const std::vector<spacemit_plugin_step> & steps,
                                                                   const std::vector<const char *> & names) {
    std::vector<flagos_core_diag_step> out;
    out.reserve(steps.size());
    for (size_t i = 0; i < steps.size(); i++) {
        uint64_t id = 0;
        static_assert(sizeof(steps[i].fn) <= sizeof(id), "step function pointer must fit in uint64_t");
        std::memcpy(&id, &steps[i].fn, sizeof(steps[i].fn));
        out.push_back({ id, steps[i].node, i < names.size() ? names[i] : nullptr });
    }
    return out;
}

std::string spacemit_step_label(const std::vector<flagos_core_diag_step> & steps, size_t index);

using spacemit_launch_kind = flagos_core_launch_kind;

inline void spacemit_diagnostics_reset() {
    flagos_core_diagnostics_reset();
}

inline spacemit_launch_kind spacemit_launch_mode() {
    return flagos_core_launch_mode();
}

inline bool spacemit_op_disabled(enum ggml_op op) {
    return flagos_core_op_disabled(op, "FlagOS SpacemiT");
}

inline bool spacemit_trace_launch() {
    return flagos_core_trace_launch();
}

inline void spacemit_trace_steps(const std::vector<spacemit_plugin_step> & steps,
                                 const std::vector<const char *> & names) {
    flagos_core_trace_steps(spacemit_diag_steps_from(steps, names), "FlagOS SpacemiT");
}

class spacemit_stats_file {
  public:
    static spacemit_stats_file * get() {
        flagos_core_stats_file * core = flagos_core_stats_file::get("FlagOS SpacemiT");
        if (core == nullptr) {
            return nullptr;
        }
        static spacemit_stats_file wrapper(core);
        return &wrapper;
    }

    void add(const char * launch, int64_t rows, int64_t n_kv, const spacemit_run_stats & run, double graph_us,
             spacemit_plan_result plan, double lookup_us, double key_us, const char * device = nullptr) {
        impl_->add(launch, rows, n_kv, spacemit_run_stats_to_core(run), graph_us, plan, lookup_us, key_us, device);
    }

    explicit spacemit_stats_file(const char * value)
        : owned_(std::make_unique<flagos_core_stats_file>(value, "FlagOS SpacemiT")), impl_(owned_.get()) {}

    spacemit_stats_file(const spacemit_stats_file &)             = delete;
    spacemit_stats_file & operator=(const spacemit_stats_file &) = delete;

  private:
    explicit spacemit_stats_file(flagos_core_stats_file * shared) : impl_(shared) {}

    std::unique_ptr<flagos_core_stats_file> owned_;
    flagos_core_stats_file *                impl_ = nullptr;
};

class spacemit_op_stats_file {
  public:
    static spacemit_op_stats_file * get() {
        flagos_core_op_stats_file * core = flagos_core_op_stats_file::get("FlagOS SpacemiT");
        if (core == nullptr) {
            return nullptr;
        }
        static spacemit_op_stats_file wrapper(core);
        return &wrapper;
    }

    void add(const char * launch, int64_t rows, int64_t n_kv, const std::vector<spacemit_plugin_step> & steps,
             const std::vector<const char *> & names, const spacemit_run_stats & run,
             const char * device = nullptr) {
        GGML_ASSERT(names.size() == steps.size());
        impl_->add(launch, rows, n_kv, spacemit_diag_steps_from(steps, names), spacemit_run_stats_to_core(run),
                   spacemit_step_label, device);
    }

    explicit spacemit_op_stats_file(const char * value)
        : owned_(std::make_unique<flagos_core_op_stats_file>(value, "FlagOS SpacemiT")), impl_(owned_.get()) {}

    spacemit_op_stats_file(const spacemit_op_stats_file &)             = delete;
    spacemit_op_stats_file & operator=(const spacemit_op_stats_file &) = delete;

  private:
    explicit spacemit_op_stats_file(flagos_core_op_stats_file * shared) : impl_(shared) {}

    std::unique_ptr<flagos_core_op_stats_file> owned_;
    flagos_core_op_stats_file *                impl_ = nullptr;
};
