# Shared FlagOS core (provider-neutral L0 support): status, stats, 1-slot plan key, diagnostics, and dlopen loader.
# Links zero vendor SDKs.

set(FLAGOS_CORE_DIR "${CMAKE_CURRENT_LIST_DIR}")

list(APPEND FLAGOS_SOURCES
    "${FLAGOS_CORE_DIR}/flagos-core-status.h"
    "${FLAGOS_CORE_DIR}/flagos-core-stats.h"
    "${FLAGOS_CORE_DIR}/flagos-core-plan.h"
    "${FLAGOS_CORE_DIR}/flagos-core-plan.cpp"
    "${FLAGOS_CORE_DIR}/flagos-core-diagnostics.h"
    "${FLAGOS_CORE_DIR}/flagos-core-diagnostics.cpp"
    "${FLAGOS_CORE_DIR}/flagos-core-loader.h"
    "${FLAGOS_CORE_DIR}/flagos-core-loader.cpp"
    "${FLAGOS_CORE_DIR}/flagos-core-backend.h"
    "${FLAGOS_CORE_DIR}/flagos-core-backend.cpp")
list(APPEND FLAGOS_PRIVATE_LIBRARIES ${CMAKE_DL_LIBS})
