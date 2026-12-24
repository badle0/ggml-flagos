#include "flagos-core-plan.h"

#include "ggml-impl.h"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <mutex>

namespace {

std::atomic<uint64_t> g_hits_uid{ 0 };
std::atomic<uint64_t> g_misses{ 0 };

std::mutex            g_mode_mutex;
std::atomic<bool>     g_mode_parsed{ false };
flagos_core_plan_mode g_mode = flagos_core_plan_mode::uid_trust;

}  // namespace

flagos_core_plan_mode flagos_core_plan_mode_get() {
    if (!g_mode_parsed.load(std::memory_order_acquire)) {
        std::lock_guard<std::mutex> lock(g_mode_mutex);
        if (!g_mode_parsed.load(std::memory_order_relaxed)) {
            const char * var_name = "GGML_FLAGOS_PLAN";
            const char * v        = std::getenv("GGML_FLAGOS_PLAN");
            if (v == nullptr || *v == '\0') {
                const char * legacy = std::getenv("FLAGOS_SPACEMIT_PLAN");
                if (legacy != nullptr && *legacy != '\0') {
                    var_name = "FLAGOS_SPACEMIT_PLAN";
                    v        = legacy;
                    GGML_LOG_WARN("%s: FLAGOS_SPACEMIT_PLAN is deprecated; use GGML_FLAGOS_PLAN instead\n", __func__);
                }
            }
            if (v == nullptr || *v == '\0' || std::strcmp(v, "uid-trust") == 0) {
                g_mode = flagos_core_plan_mode::uid_trust;
            } else if (std::strcmp(v, "none") == 0) {
                g_mode = flagos_core_plan_mode::none;
            } else {
                GGML_LOG_WARN("%s: %s=%s: unknown setting ignored (uid-trust)\n", __func__, var_name, v);
                g_mode = flagos_core_plan_mode::uid_trust;
            }
            g_mode_parsed.store(true, std::memory_order_release);
        }
    }
    return g_mode;
}

void flagos_core_plan_mode_reset() {
    std::lock_guard<std::mutex> lock(g_mode_mutex);
    g_mode_parsed.store(false, std::memory_order_release);
}

flagos_core_plan_counters flagos_core_plan_counters_take() {
    flagos_core_plan_counters c;
    c.hits_uid = g_hits_uid.exchange(0);
    c.misses   = g_misses.exchange(0);
    return c;
}

void flagos_core_plan_counters_add(flagos_core_plan_result result) {
    switch (result) {
        case flagos_core_plan_result::off:
            return;
        case flagos_core_plan_result::hit_uid:
            g_hits_uid++;
            break;
        case flagos_core_plan_result::miss:
            g_misses++;
            break;
    }
}

flagos_core_plan_result flagos_core_plan_key::probe(const ggml_cgraph * cgraph, uint64_t word, bool want_names) const {
    const bool hit = valid_ && cgraph->uid != 0 && cgraph->uid == uid_ && word == word_ && (!want_names || named_) &&
                     static_cast<size_t>(cgraph->n_nodes) == nodes_.size() &&
                     std::equal(nodes_.begin(), nodes_.end(), cgraph->nodes);
    return hit ? flagos_core_plan_result::hit_uid : flagos_core_plan_result::miss;
}

void flagos_core_plan_key::reset() {
    valid_ = false;
    uid_   = 0;
    word_  = 0;
    named_ = false;
    nodes_.clear();
}

void flagos_core_plan_key::set_key(const ggml_cgraph * cgraph, uint64_t word, bool named) {
    uid_   = cgraph->uid;
    word_  = word;
    named_ = named;
    nodes_.assign(cgraph->nodes, cgraph->nodes + cgraph->n_nodes);
    valid_ = uid_ != 0;
}
