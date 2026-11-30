// The core's plan cache (flagos-spacemit-plan.h; plan.md "S1 step 3b spec", "S1 step 3c spec").

#include "flagos-spacemit-plan.h"

#include "ggml-impl.h"  // ggml_cgraph: uid, n_nodes, nodes

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <mutex>

namespace {

std::atomic<uint64_t> g_hits_uid{ 0 };
std::atomic<uint64_t> g_misses{ 0 };

std::mutex         g_mode_mutex;
std::atomic<bool>  g_mode_parsed{ false };  // FLAGOS_SPACEMIT_PLAN, parsed once (and again after a reset)
spacemit_plan_mode g_mode = spacemit_plan_mode::uid_trust;

}  // namespace

spacemit_plan_mode spacemit_plan_mode_get() {
    if (!g_mode_parsed.load(std::memory_order_acquire)) {
        std::lock_guard<std::mutex> lock(g_mode_mutex);
        if (!g_mode_parsed.load(std::memory_order_relaxed)) {
            const char * v = std::getenv("FLAGOS_SPACEMIT_PLAN");
            if (v == nullptr || *v == '\0' || std::strcmp(v, "uid-trust") == 0) {
                g_mode = spacemit_plan_mode::uid_trust;
            } else if (std::strcmp(v, "none") == 0) {
                g_mode = spacemit_plan_mode::none;
            } else {
                GGML_LOG_WARN("%s: FLAGOS_SPACEMIT_PLAN=%s: unknown setting ignored (uid-trust)\n", __func__, v);
                g_mode = spacemit_plan_mode::uid_trust;
            }
            g_mode_parsed.store(true, std::memory_order_release);
        }
    }
    return g_mode;
}

void spacemit_plan_mode_reset() {
    std::lock_guard<std::mutex> lock(g_mode_mutex);
    g_mode_parsed.store(false, std::memory_order_release);
}

spacemit_plan_counters spacemit_plan_counters_take() {
    spacemit_plan_counters c;
    c.hits_uid = g_hits_uid.exchange(0);
    c.misses   = g_misses.exchange(0);
    return c;
}

void spacemit_plan_counters_add(spacemit_plan_result result) {
    switch (result) {
        case spacemit_plan_result::off:
            return;
        case spacemit_plan_result::hit_uid:
            g_hits_uid++;
            break;
        case spacemit_plan_result::miss:
            g_misses++;
            break;
    }
}

spacemit_plan_result spacemit_plan_cache::probe(const ggml_cgraph * cgraph, uint64_t word, bool want_names) const {
    // a plan expanded without the op counters' names cannot serve a graph that wants them (the counters' switch is
    // read once per process, so this does not happen; a guard). The pointer walk: CUDA asserts only the node count and
    // Hexagon checks nothing; within a trusted hit's 18 us key on Qwen3-4B (run 12), and it catches a uid reused on
    // other objects
    const bool hit = valid_ && cgraph->uid != 0 && cgraph->uid == uid_ && word == word_ && (!want_names || named_) &&
                     static_cast<size_t>(cgraph->n_nodes) == nodes_.size() &&
                     std::equal(nodes_.begin(), nodes_.end(), cgraph->nodes);
    return hit ? spacemit_plan_result::hit_uid : spacemit_plan_result::miss;
}

void spacemit_plan_cache::reset() {
    valid_ = false;
    steps.clear();
    names.clear();
    workspace_size = 0;
}

void spacemit_plan_cache::set_key(const ggml_cgraph * cgraph, uint64_t word) {
    uid_   = cgraph->uid;
    word_  = word;
    named_ = names.size() == steps.size();
    nodes_.assign(cgraph->nodes, cgraph->nodes + cgraph->n_nodes);
    valid_ = uid_ != 0;
}
