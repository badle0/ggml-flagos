#pragma once

#include "flagos-core-status.h"

#include <cstddef>
#include <string>

enum class flagos_core_dl_status {
    ok,
    not_found,
    no_entry,
};

// Required-member entry checked without casting function pointers to void * (-Wpedantic clean).
struct flagos_core_table_member {
    const char * name;
    bool         present;
};

// Resolution order (no fallback once an env var is set and non-empty):
//   1. provider_env (e.g. GGML_FLAGOS_SPACEMIT_PROVIDER_PATH / GGML_FLAGOS_ILUVATAR_PROVIDER_PATH)
//   2. GGML_FLAGOS_PROVIDER_PATH (global single-provider override)
//   3. Sibling shared library named lib<library_stem>.{dylib,so} beside the core binary via dladdr.
std::string flagos_core_default_plugin_path(const char * library_stem, const char * provider_env = nullptr);

// Opens library_path with RTLD_NOW | RTLD_LOCAL and resolves entry_symbol.
// On failure closes the handle and writes an explanation to detail (if non-null).
flagos_core_dl_status flagos_core_dl_open(const char * library_path, const char * entry_symbol, void ** out_handle,
                                          void ** out_symbol, std::string * detail);

void flagos_core_dl_close(void * handle);

// Returns the name of the first member with present == false, or nullptr if all are present.
const char * flagos_core_find_null_member(const flagos_core_table_member * members, size_t count);
