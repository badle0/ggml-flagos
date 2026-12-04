#include "flagos-spacemit-loader.h"

#include "core/flagos-core-loader.h"

#include <cstddef>
#include <cstring>

struct spacemit_plugin {
    void *                     handle = nullptr;
    const spacemit_plugin_v1 * table  = nullptr;
    std::string                path;
};

const char * spacemit_status_name(enum spacemit_status status) {
    switch (status) {
        case SPACEMIT_STATUS_SUCCESS:          return "success";
        case SPACEMIT_STATUS_FAILED:           return "failed";
        case SPACEMIT_STATUS_UNSUPPORTED:      return "unsupported";
        case SPACEMIT_STATUS_ALLOC_FAILED:     return "alloc_failed";
        case SPACEMIT_STATUS_INVALID_ARGUMENT: return "invalid_argument";
    }
    return "unknown";
}

std::string spacemit_plugin_default_path() {
    return flagos_core_default_plugin_path("flagos-provider-spacemit", "GGML_FLAGOS_SPACEMIT_PROVIDER_PATH");
}

spacemit_load_result spacemit_plugin_load(const char * path, const spacemit_host_v1 & host,
                                          const char * const * required_kernels, size_t n_required,
                                          spacemit_plugin ** out, std::string * detail) {
    if (out == nullptr) {
        return spacemit_load_result::not_found;
    }
    *out = nullptr;
    if (detail != nullptr) {
        detail->clear();
    }

    const std::string library = path != nullptr ? std::string(path) : spacemit_plugin_default_path();
    void *            handle  = nullptr;
    void *            sym     = nullptr;
    const flagos_core_dl_status opened =
        flagos_core_dl_open(library.c_str(), "flagos_spacemit_plugin_v1", &handle, &sym, detail);
    if (opened == flagos_core_dl_status::not_found) {
        return spacemit_load_result::not_found;
    }
    if (opened == flagos_core_dl_status::no_entry) {
        return spacemit_load_result::no_entry;
    }

    const auto fail = [&](spacemit_load_result result, const std::string & text) {
        if (detail != nullptr) {
            *detail = text;
        }
        flagos_core_dl_close(handle);
        return result;
    };

    using entry_fn = const spacemit_plugin_v1 * (*) (const spacemit_host_v1 *);
    entry_fn entry = nullptr;
    static_assert(sizeof(entry) == sizeof(sym), "POSIX function pointer must match void * size");
    std::memcpy(&entry, &sym, sizeof(entry));

    const spacemit_plugin_v1 * table = entry(&host);
    if (table == nullptr) {
        return fail(spacemit_load_result::entry_refused, "flagos_spacemit_plugin_v1 returned no table");
    }
    if (table->api_version != FLAGOS_SPACEMIT_PLUGIN_API_VERSION) {
        return fail(spacemit_load_result::bad_version,
                    "api_version " + std::to_string(table->api_version) + ", expected " +
                        std::to_string(FLAGOS_SPACEMIT_PLUGIN_API_VERSION));
    }
    const size_t required_size = sizeof(spacemit_plugin_v1);
    if (table->struct_size < required_size) {
        return fail(spacemit_load_result::short_struct, "struct_size " + std::to_string(table->struct_size) +
                                                            ", at least " + std::to_string(required_size) + " needed");
    }

    const flagos_core_table_member members[] = {
        { "device_count",       table->device_count != nullptr       },
        { "device_open",        table->device_open != nullptr        },
        { "device_close",       table->device_close != nullptr       },
        { "device_props",       table->device_props != nullptr       },
        { "device_memory",      table->device_memory != nullptr      },
        { "buffer_alloc",       table->buffer_alloc != nullptr       },
        { "buffer_free",        table->buffer_free != nullptr        },
        { "buffer_base",        table->buffer_base != nullptr        },
        { "tensor_layout",      table->tensor_layout != nullptr      },
        { "tensor_alloc_size",  table->tensor_alloc_size != nullptr  },
        { "tensor_set",         table->tensor_set != nullptr         },
        { "tensor_get",         table->tensor_get != nullptr         },
        { "tensor_fill",        table->tensor_fill != nullptr        },
        { "stream_create",      table->stream_create != nullptr      },
        { "stream_destroy",     table->stream_destroy != nullptr     },
        { "stream_synchronize", table->stream_synchronize != nullptr },
        { "kernels",            table->kernels != nullptr            },
        { "replay",             table->replay != nullptr             },
        { "get_proc_address",   table->get_proc_address != nullptr   },
        { "buffer_clear",       table->buffer_clear != nullptr       },
    };
    if (const char * missing = flagos_core_find_null_member(members, sizeof(members) / sizeof(members[0]))) {
        return fail(spacemit_load_result::null_member, std::string(missing) + " is NULL");
    }

    uint32_t                       n_kernels = 0;
    const spacemit_plugin_kernel * kernels   = table->kernels(&n_kernels);
    for (size_t i = 0; i < n_required; i++) {
        bool found = false;
        for (uint32_t k = 0; k < n_kernels && !found; k++) {
            found = kernels != nullptr && kernels[k].name != nullptr && kernels[k].fn != nullptr &&
                    std::strcmp(kernels[k].name, required_kernels[i]) == 0;
        }
        if (!found) {
            return fail(spacemit_load_result::missing_kernel, std::string("no kernel ") + required_kernels[i]);
        }
    }

    if (table->device_count() == 0) {
        return fail(spacemit_load_result::no_device, "the plugin found no device");
    }

    auto * plugin  = new spacemit_plugin;
    plugin->handle = handle;
    plugin->table  = table;
    plugin->path   = library;
    *out           = plugin;
    return spacemit_load_result::ok;
}

void spacemit_plugin_unload(spacemit_plugin * plugin) {
    if (plugin == nullptr) {
        return;
    }
    flagos_core_dl_close(plugin->handle);
    delete plugin;
}

const spacemit_plugin_v1 * spacemit_plugin_table(const spacemit_plugin * plugin) {
    return plugin != nullptr ? plugin->table : nullptr;
}

const char * spacemit_plugin_path(const spacemit_plugin * plugin) {
    return plugin != nullptr ? plugin->path.c_str() : nullptr;
}
