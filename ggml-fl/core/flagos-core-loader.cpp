#if defined(__linux__) && !defined(_GNU_SOURCE)
#    define _GNU_SOURCE  // dladdr
#endif

#include "flagos-core-loader.h"

#include <cstdlib>

#if !defined(_WIN32)
#    include <dlfcn.h>
#endif

namespace {

// Static data symbol used as dladdr anchor (avoids function-pointer-to-void* cast under -Wpedantic).
const int k_dladdr_anchor = 0;

void set_detail(std::string * detail, const std::string & text) {
    if (detail != nullptr) {
        *detail = text;
    }
}

std::string dl_error() {
#if defined(_WIN32)
    return "no dlopen on this platform";
#else
    const char * text = dlerror();
    return text != nullptr ? text : "unknown dynamic-linker error";
#endif
}

}  // namespace

const char * flagos_core_status_name(enum flagos_core_status status) {
    switch (status) {
        case FLAGOS_CORE_STATUS_SUCCESS:          return "success";
        case FLAGOS_CORE_STATUS_FAILED:           return "failed";
        case FLAGOS_CORE_STATUS_UNSUPPORTED:      return "unsupported";
        case FLAGOS_CORE_STATUS_ALLOC_FAILED:     return "alloc_failed";
        case FLAGOS_CORE_STATUS_INVALID_ARGUMENT: return "invalid_argument";
    }
    return "unknown";
}

std::string flagos_core_default_plugin_path(const char * library_stem, const char * provider_env) {
    if (provider_env != nullptr && *provider_env != '\0') {
        const char * specific = std::getenv(provider_env);
        if (specific != nullptr && *specific != '\0') {
            return specific;
        }
    }
    const char * from_env = std::getenv("GGML_FLAGOS_PROVIDER_PATH");
    if (from_env != nullptr && *from_env != '\0') {
        return from_env;
    }
    if (library_stem == nullptr || *library_stem == '\0') {
        return "";
    }
#if defined(_WIN32)
    return "";
#else
    Dl_info info;
    if (dladdr(&k_dladdr_anchor, &info) == 0 || info.dli_fname == nullptr) {
        return "";
    }
    const std::string own = info.dli_fname;
    const size_t      cut = own.find_last_of('/');
#    if defined(__APPLE__)
    const std::string name = std::string("lib") + library_stem + ".dylib";
#    else
    const std::string name = std::string("lib") + library_stem + ".so";
#    endif
    return cut != std::string::npos ? own.substr(0, cut + 1) + name : name;
#endif
}

flagos_core_dl_status flagos_core_dl_open(const char * library_path, const char * entry_symbol, void ** out_handle,
                                          void ** out_symbol, std::string * detail) {
    if (out_handle == nullptr || out_symbol == nullptr) {
        set_detail(detail, "null output parameter");
        return flagos_core_dl_status::not_found;
    }
    *out_handle = nullptr;
    *out_symbol = nullptr;
    set_detail(detail, "");

    if (library_path == nullptr || *library_path == '\0') {
        set_detail(detail, "no plugin path (dladdr found no library for the core)");
        return flagos_core_dl_status::not_found;
    }

#if defined(_WIN32)
    (void) entry_symbol;
    set_detail(detail, "no dlopen on this platform");
    return flagos_core_dl_status::not_found;
#else
    dlerror();
    void * handle = dlopen(library_path, RTLD_NOW | RTLD_LOCAL);
    if (handle == nullptr) {
        set_detail(detail, dl_error());
        return flagos_core_dl_status::not_found;
    }
    dlerror();
    void * sym = dlsym(handle, entry_symbol);
    if (sym == nullptr) {
        set_detail(detail, dl_error());
        dlclose(handle);
        return flagos_core_dl_status::no_entry;
    }
    *out_handle = handle;
    *out_symbol = sym;
    return flagos_core_dl_status::ok;
#endif
}

void flagos_core_dl_close(void * handle) {
#if !defined(_WIN32)
    if (handle != nullptr) {
        dlclose(handle);
    }
#else
    (void) handle;
#endif
}

const char * flagos_core_find_null_member(const flagos_core_table_member * members, size_t count) {
    if (members == nullptr) {
        return nullptr;
    }
    for (size_t i = 0; i < count; i++) {
        if (!members[i].present) {
            return members[i].name != nullptr ? members[i].name : "(unnamed)";
        }
    }
    return nullptr;
}
