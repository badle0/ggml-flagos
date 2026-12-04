# SpacemiT K3 provider, the core's side: the ggml vtables, the contracts, the plan cache, the diagnostics and the
# loader, built without libspert and without the IME2 toolchain. The plugin, which holds those, is its own library
# (plugin.cmake, included right after the ggml-flagos target).

set(FLAGOS_SPACEMIT_DIR "${CMAKE_CURRENT_LIST_DIR}")

# The core loads the plugin via dlopen only; there is no statically linked form.
if (NOT BUILD_SHARED_LIBS)
    message(FATAL_ERROR "FlagOS SpacemiT: requires BUILD_SHARED_LIBS=ON "
                        "(the core loads libflagos-provider-spacemit via dlopen)")
endif()

# the CPU backend's SpacemiT path would be a second TCM user in the same process
if (CMAKE_SYSTEM_PROCESSOR MATCHES "riscv64" AND GGML_CPU_RISCV64_SPACEMIT)
    message(FATAL_ERROR "FlagOS SpacemiT: GGML_FLAGOS_SPACEMIT and GGML_CPU_RISCV64_SPACEMIT cannot be combined; "
                        "build them in separate build directories")
endif()

list(APPEND FLAGOS_SOURCES
    "${FLAGOS_SPACEMIT_DIR}/core/flagos-spacemit-api.h"
    "${FLAGOS_SPACEMIT_DIR}/core/flagos-spacemit.cpp"
    "${FLAGOS_SPACEMIT_DIR}/core/flagos-spacemit-plugin.h"
    "${FLAGOS_SPACEMIT_DIR}/core/flagos-spacemit-stats.h"
    "${FLAGOS_SPACEMIT_DIR}/core/flagos-spacemit-diagnostics.h"
    "${FLAGOS_SPACEMIT_DIR}/core/flagos-spacemit-loader.h"
    "${FLAGOS_SPACEMIT_DIR}/core/flagos-spacemit-loader.cpp"
    "${FLAGOS_SPACEMIT_DIR}/core/flagos-spacemit-plan.h"
    "${FLAGOS_SPACEMIT_DIR}/core/flagos-spacemit-ops.h"
    "${FLAGOS_SPACEMIT_DIR}/core/flagos-spacemit-ops.cpp")
list(APPEND FLAGOS_PRIVATE_DEFINITIONS GGML_FLAGOS_HAVE_SPACEMIT)
