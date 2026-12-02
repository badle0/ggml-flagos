#pragma once

// Thin SpacemiT wrapper over the shared 1-slot plan key (core/flagos-core-plan.h).

#include "core/flagos-core-plan.h"
#include "flagos-spacemit-plugin.h"

#include <cstddef>
#include <cstdint>
#include <vector>

using spacemit_plan_mode     = flagos_core_plan_mode;
using spacemit_plan_result   = flagos_core_plan_result;
using spacemit_plan_counters = flagos_core_plan_counters;

inline spacemit_plan_mode spacemit_plan_mode_get() {
    return flagos_core_plan_mode_get();
}

inline void spacemit_plan_mode_reset() {
    flagos_core_plan_mode_reset();
}

inline spacemit_plan_counters spacemit_plan_counters_take() {
    return flagos_core_plan_counters_take();
}

inline void spacemit_plan_counters_add(spacemit_plan_result result) {
    flagos_core_plan_counters_add(result);
}

class spacemit_plan_cache {
  public:
    std::vector<spacemit_plugin_step> steps;
    std::vector<const char *>         names;
    size_t                            workspace_size = 0;

    spacemit_plan_result probe(const ggml_cgraph * cgraph, uint64_t word, bool want_names) const {
        return key_.probe(cgraph, word, want_names);
    }

    void reset() {
        key_.reset();
        steps.clear();
        names.clear();
        workspace_size = 0;
    }

    void set_key(const ggml_cgraph * cgraph, uint64_t word) {
        key_.set_key(cgraph, word, names.size() == steps.size());
    }

  private:
    flagos_core_plan_key key_;
};
