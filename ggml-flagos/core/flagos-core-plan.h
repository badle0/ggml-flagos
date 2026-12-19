#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

struct ggml_cgraph;
struct ggml_tensor;

enum class flagos_core_plan_mode {
    none,       // every graph is checked and expanded; nothing cached
    uid_trust,  // default: 1-slot key checked before contract expansion; hit reuses plan
};

// Reads GGML_FLAGOS_PLAN (when non-empty), falling back to deprecated FLAGOS_SPACEMIT_PLAN with a warning.
// Unset/empty/"uid-trust" -> uid_trust; "none" -> none; unknown values warn once and keep uid_trust.
flagos_core_plan_mode flagos_core_plan_mode_get();

// Re-enables env parsing on the next flagos_core_plan_mode_get() call (tests only).
void flagos_core_plan_mode_reset();

enum class flagos_core_plan_result {
    off,
    hit_uid,
    miss,
};

struct flagos_core_plan_counters {
    uint64_t hits_uid = 0;
    uint64_t misses   = 0;
};

flagos_core_plan_counters flagos_core_plan_counters_take();
void                      flagos_core_plan_counters_add(flagos_core_plan_result result);

// Provider-neutral 1-slot graph plan key: matches a stamped graph uid (!= 0),
// provider configuration word, named-plan requirement, and exact node pointer list.
class flagos_core_plan_key {
  public:
    flagos_core_plan_result probe(const ggml_cgraph * cgraph, uint64_t word, bool want_names) const;
    void                    reset();
    void                    set_key(const ggml_cgraph * cgraph, uint64_t word, bool named);

  private:
    bool                             valid_ = false;
    uint64_t                         uid_   = 0;
    uint64_t                         word_  = 0;
    bool                             named_ = false;
    std::vector<const ggml_tensor *> nodes_;
};
