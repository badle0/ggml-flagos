#pragma once

// The SpacemiT provider's plugin loader: locates libflagos-provider-spacemit beside the core library (or via
// GGML_FLAGOS_SPACEMIT_PROVIDER_PATH / GGML_FLAGOS_PROVIDER_PATH), dlopens it, resolves the entry symbol, and validates
// the returned vtable. Any failure registers no device.
//
// Internal to the provider; C++ because the core is C++. Loaded via dlopen only (provider.cmake enforces
// BUILD_SHARED_LIBS=ON).

#include "flagos-spacemit-plugin.h"

#include <string>

enum class spacemit_load_result {
    ok,
    not_found,      // no path, or the library does not open
    no_entry,       // no flagos_spacemit_plugin_v1 symbol
    entry_refused,  // the entry returned no table (it refused the host table)
    bad_version,    // api_version is not FLAGOS_SPACEMIT_PLUGIN_API_VERSION
    short_struct,   // struct_size is shorter than the required part of the table
    null_member,    // a required member is NULL
    missing_kernel, // kernels() does not offer a kernel the core's contracts name
    no_device,      // the plugin found no device (the ordinary case on a host without the AI cores)
};

struct spacemit_plugin;  // the dlopen handle, the table and the path

// Loads the plugin at path, or at spacemit_plugin_default_path() when path is nullptr, and checks its table. On ok
// *out holds the plugin, whose handle is kept until spacemit_plugin_unload; on any failure *out is nullptr, the
// library is closed again and detail names the cause (the dlerror text, the member, the kernel name).
spacemit_load_result spacemit_plugin_load(const char * path, const spacemit_host_v1 & host,
                                          const char * const * required_kernels, size_t n_required,
                                          spacemit_plugin ** out, std::string * detail);

void                       spacemit_plugin_unload(spacemit_plugin * plugin);
const spacemit_plugin_v1 * spacemit_plugin_table(const spacemit_plugin * plugin);
const char *               spacemit_plugin_path(const spacemit_plugin * plugin);

// GGML_FLAGOS_SPACEMIT_PROVIDER_PATH, then GGML_FLAGOS_PROVIDER_PATH when set (that path only, no fallback), else the
// sibling libflagos-provider-spacemit.{dylib,so} beside the core binary (empty when dladdr cannot locate the core).
std::string spacemit_plugin_default_path();
