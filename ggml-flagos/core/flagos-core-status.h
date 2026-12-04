#pragma once

#ifdef __cplusplus
extern "C" {
#endif

enum flagos_core_status {
    FLAGOS_CORE_STATUS_SUCCESS = 0,
    FLAGOS_CORE_STATUS_FAILED,
    FLAGOS_CORE_STATUS_UNSUPPORTED,
    FLAGOS_CORE_STATUS_ALLOC_FAILED,
    FLAGOS_CORE_STATUS_INVALID_ARGUMENT,
};

const char * flagos_core_status_name(enum flagos_core_status status);

#ifdef __cplusplus
}
#endif
