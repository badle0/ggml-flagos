#pragma once

#include "flagos-iluvatar-plugin.h"

#include <string>

enum class iluvatar_load_result {
    ok,
    not_found,
    no_entry,
    entry_refused,
    bad_version,
    short_struct,
    null_member,
    no_device,
};

struct iluvatar_plugin;

const char * iluvatar_status_name(enum iluvatar_status status);

// GGML_FLAGOS_ILUVATAR_PROVIDER_PATH, then GGML_FLAGOS_PROVIDER_PATH when set (that file only, no fallback), else sibling libflagos-provider-iluvatar.{dylib,so}.
std::string iluvatar_plugin_default_path();

iluvatar_load_result iluvatar_plugin_load(const char * path, iluvatar_plugin ** out, std::string * detail);

void                       iluvatar_plugin_unload(iluvatar_plugin * plugin);
const iluvatar_plugin_v1 * iluvatar_plugin_table(const iluvatar_plugin * plugin);
const char *               iluvatar_plugin_path(const iluvatar_plugin * plugin);
