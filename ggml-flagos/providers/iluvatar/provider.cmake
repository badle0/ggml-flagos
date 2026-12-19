# Iluvatar BI-V150 provider, the core's side: the thin adapter over core/flagos-core-backend,
# the C11 plugin loader, and the AOT kernel manifest parser. Built with zero CoreX SDK includes
# or libraries; the plugin (plugin.cmake) is a separate shared library loaded via dlopen.

set(FLAGOS_ILUVATAR_DIR "${CMAKE_CURRENT_LIST_DIR}")

if (NOT BUILD_SHARED_LIBS)
    message(FATAL_ERROR "FlagOS Iluvatar: needs BUILD_SHARED_LIBS=ON (the core loads libflagos-provider-iluvatar via dlopen)")
endif()

list(APPEND FLAGOS_SOURCES
    "${FLAGOS_ILUVATAR_DIR}/core/flagos-iluvatar-api.h"
    "${FLAGOS_ILUVATAR_DIR}/core/flagos-iluvatar-plugin.h"
    "${FLAGOS_ILUVATAR_DIR}/core/flagos-iluvatar-ext.h"
    "${FLAGOS_ILUVATAR_DIR}/core/flagos-iluvatar-loader.h"
    "${FLAGOS_ILUVATAR_DIR}/core/flagos-iluvatar-loader.cpp"
    "${FLAGOS_ILUVATAR_DIR}/core/flagos-iluvatar-manifest.h"
    "${FLAGOS_ILUVATAR_DIR}/core/flagos-iluvatar-manifest.cpp"
    "${FLAGOS_ILUVATAR_DIR}/core/flagos-iluvatar-ops.h"
    "${FLAGOS_ILUVATAR_DIR}/core/flagos-iluvatar-ops-internal.h"
    "${FLAGOS_ILUVATAR_DIR}/core/flagos-iluvatar-ops.cpp"
    "${FLAGOS_ILUVATAR_DIR}/core/flagos-iluvatar-ops-attn.cpp"
    "${FLAGOS_ILUVATAR_DIR}/core/flagos-iluvatar-ops-gemm.cpp"
    "${FLAGOS_ILUVATAR_DIR}/core/flagos-iluvatar-ops-hybrid.cpp"
    "${FLAGOS_ILUVATAR_DIR}/core/flagos-iluvatar-weights.h"
    "${FLAGOS_ILUVATAR_DIR}/core/flagos-iluvatar-weights.cpp"
    "${FLAGOS_ILUVATAR_DIR}/core/flagos-iluvatar.cpp")
list(APPEND FLAGOS_PRIVATE_DEFINITIONS GGML_FLAGOS_HAVE_ILUVATAR)
