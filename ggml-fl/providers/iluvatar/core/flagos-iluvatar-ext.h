#pragma once

/*
 * Optional pure-C11 extension tables queried via iluvatar_plugin_v1::get_proc_address.
 * Keeps the frozen v1 plugin table unchanged while adding GPU event profiling
 * (flagos_iluvatar_profile_v1) and stream graph capture/replay (flagos_iluvatar_graph_v1).
 */

#include "flagos-iluvatar-plugin.h"

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define FLAGOS_ILUVATAR_PROFILE_V1_NAME     "flagos_iluvatar_profile_v1"
#define FLAGOS_ILUVATAR_PROFILE_API_VERSION 1u

#define FLAGOS_ILUVATAR_GRAPH_V1_NAME       "flagos_iluvatar_graph_v1"
#define FLAGOS_ILUVATAR_GRAPH_API_VERSION   1u

#define FLAGOS_ILUVATAR_GRAPH_STATS_V1_NAME     "flagos_iluvatar_graph_stats_v1"
#define FLAGOS_ILUVATAR_GRAPH_STATS_API_VERSION 1u

typedef struct iluvatar_plugin_event      iluvatar_plugin_event;
typedef struct iluvatar_plugin_graph_exec iluvatar_plugin_graph_exec;

typedef struct iluvatar_graph_stats {
    uint64_t capture_begins;
    uint64_t capture_ends;
    uint64_t graph_instantiations;
    uint64_t graph_launches;
    uint64_t graph_destroys;
} iluvatar_graph_stats;

typedef struct iluvatar_graph_stats_v1 {
    uint32_t api_version;
    uint32_t struct_size;
    void (*get)(struct iluvatar_graph_stats * out);
    void (*reset)(void);
} iluvatar_graph_stats_v1;

typedef struct iluvatar_profile_v1 {
    uint32_t api_version;
    uint32_t struct_size;
    enum iluvatar_status (*event_create)(iluvatar_plugin_device * dev, iluvatar_plugin_event ** out_event);
    void                 (*event_destroy)(iluvatar_plugin_event * event);
    enum iluvatar_status (*event_record)(iluvatar_plugin_event * event, iluvatar_plugin_stream * stream);
    enum iluvatar_status (*event_elapsed_ms)(iluvatar_plugin_event * start, iluvatar_plugin_event * end,
                                             float * out_ms);
} iluvatar_profile_v1;

typedef struct iluvatar_graph_v1 {
    uint32_t api_version;
    uint32_t struct_size;
    enum iluvatar_status (*capture_begin)(iluvatar_plugin_stream * stream);
    enum iluvatar_status (*capture_end)(iluvatar_plugin_stream * stream, iluvatar_plugin_graph_exec ** out_exec);
    enum iluvatar_status (*graph_launch)(iluvatar_plugin_graph_exec * exec, iluvatar_plugin_stream * stream);
    void                 (*graph_destroy)(iluvatar_plugin_graph_exec * exec);
} iluvatar_graph_v1;

#ifdef __cplusplus
}
#endif
