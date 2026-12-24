#include "flagos-iluvatar-loader.h"

#include "core/flagos-core-loader.h"

#include <cstddef>
#include <cstring>

struct iluvatar_plugin {
    void *                     handle = nullptr;
    const iluvatar_plugin_v1 * table  = nullptr;
    std::string                path;
};

const char * iluvatar_status_name(enum iluvatar_status status) {
    switch (status) {
        case ILUVATAR_STATUS_SUCCESS:          return "success";
        case ILUVATAR_STATUS_FAILED:           return "failed";
        case ILUVATAR_STATUS_UNSUPPORTED:      return "unsupported";
        case ILUVATAR_STATUS_ALLOC_FAILED:     return "alloc_failed";
        case ILUVATAR_STATUS_INVALID_ARGUMENT: return "invalid_argument";
    }
    return "unknown";
}

std::string iluvatar_plugin_default_path() {
    return flagos_core_default_plugin_path("flagos-provider-iluvatar", "GGML_FLAGOS_ILUVATAR_PROVIDER_PATH");
}

iluvatar_load_result iluvatar_plugin_load(const char * path, iluvatar_plugin ** out, std::string * detail) {
    if (out == nullptr) {
        return iluvatar_load_result::not_found;
    }
    *out = nullptr;
    if (detail != nullptr) {
        detail->clear();
    }

    const std::string library = path != nullptr ? std::string(path) : iluvatar_plugin_default_path();
    void *            handle  = nullptr;
    void *            sym     = nullptr;
    const flagos_core_dl_status opened =
        flagos_core_dl_open(library.c_str(), FLAGOS_ILUVATAR_PLUGIN_ENTRY, &handle, &sym, detail);
    if (opened == flagos_core_dl_status::not_found) {
        return iluvatar_load_result::not_found;
    }
    if (opened == flagos_core_dl_status::no_entry) {
        return iluvatar_load_result::no_entry;
    }

    const auto fail = [&](iluvatar_load_result result, const std::string & text) {
        if (detail != nullptr) {
            *detail = text;
        }
        flagos_core_dl_close(handle);
        return result;
    };

    iluvatar_plugin_entry_fn entry = nullptr;
    static_assert(sizeof(entry) == sizeof(sym), "POSIX function pointer must match void * size");
    std::memcpy(&entry, &sym, sizeof(entry));

    const iluvatar_plugin_v1 * table = entry();
    if (table == nullptr) {
        return fail(iluvatar_load_result::entry_refused, "flagos_iluvatar_plugin_v1 returned no table");
    }
    if (table->api_version != FLAGOS_ILUVATAR_PLUGIN_API_VERSION) {
        return fail(iluvatar_load_result::bad_version,
                    "api_version " + std::to_string(table->api_version) + ", expected " +
                        std::to_string(FLAGOS_ILUVATAR_PLUGIN_API_VERSION));
    }
    const size_t required_size = sizeof(iluvatar_plugin_v1);
    if (table->struct_size < required_size) {
        return fail(iluvatar_load_result::short_struct,
                    "struct_size " + std::to_string(table->struct_size) + ", at least " +
                        std::to_string(required_size) + " needed");
    }

    const flagos_core_table_member members[] = {
        { "device_probe",       table->device_probe != nullptr       },
        { "device_open",        table->device_open != nullptr        },
        { "device_close",       table->device_close != nullptr       },
        { "device_info",        table->device_info != nullptr        },
        { "device_memory",      table->device_memory != nullptr      },
        { "buffer_alloc",       table->buffer_alloc != nullptr       },
        { "buffer_free",        table->buffer_free != nullptr        },
        { "buffer_base",        table->buffer_base != nullptr        },
        { "buffer_clear",       table->buffer_clear != nullptr       },
        { "mem_write",          table->mem_write != nullptr          },
        { "mem_read",           table->mem_read != nullptr           },
        { "mem_fill",           table->mem_fill != nullptr           },
        { "mem_copy_d2d",       table->mem_copy_d2d != nullptr       },
        { "stream_create",      table->stream_create != nullptr      },
        { "stream_destroy",     table->stream_destroy != nullptr     },
        { "stream_synchronize", table->stream_synchronize != nullptr },
        { "module_load_data",   table->module_load_data != nullptr   },
        { "module_unload",      table->module_unload != nullptr      },
        { "kernel_get",         table->kernel_get != nullptr         },
        { "launch_batch",       table->launch_batch != nullptr       },
        { "get_proc_address",   table->get_proc_address != nullptr   },
    };
    if (const char * missing = flagos_core_find_null_member(members, sizeof(members) / sizeof(members[0]))) {
        return fail(iluvatar_load_result::null_member, std::string(missing) + " is NULL");
    }

    uint32_t             dev_count = 0;
    enum iluvatar_status st        = table->device_probe(&dev_count);
    if (st != ILUVATAR_STATUS_SUCCESS || dev_count == 0) {
        return fail(iluvatar_load_result::no_device,
                    st == ILUVATAR_STATUS_SUCCESS ? std::string("the plugin found no device")
                                                  : std::string("device_probe failed: ") + iluvatar_status_name(st));
    }

    auto * plugin  = new iluvatar_plugin;
    plugin->handle = handle;
    plugin->table  = table;
    plugin->path   = library;
    *out           = plugin;
    return iluvatar_load_result::ok;
}

void iluvatar_plugin_unload(iluvatar_plugin * plugin) {
    if (plugin == nullptr) {
        return;
    }
    flagos_core_dl_close(plugin->handle);
    delete plugin;
}

const iluvatar_plugin_v1 * iluvatar_plugin_table(const iluvatar_plugin * plugin) {
    return plugin != nullptr ? plugin->table : nullptr;
}

const char * iluvatar_plugin_path(const iluvatar_plugin * plugin) {
    return plugin != nullptr ? plugin->path.c_str() : nullptr;
}
