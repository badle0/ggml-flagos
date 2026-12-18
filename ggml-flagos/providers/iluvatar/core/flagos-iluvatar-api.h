#pragma once

#include "flagos-iluvatar-ext.h"
#include "flagos-provider.h"

const flagos_provider_v1 * flagos_iluvatar_provider();

// Optional diagnostic counters from the loaded Iluvatar plugin's graph lifecycle hooks.
bool   flagos_iluvatar_graph_stats_get(iluvatar_graph_stats * out);
bool   flagos_iluvatar_graph_stats_reset();
size_t flagos_iluvatar_retained_artifact_bytes();
