#include "fake-plugin-common.h"

static const iluvatar_plugin_v1 fake_table = {
    FLAGOS_ILUVATAR_PLUGIN_API_VERSION,
    sizeof(iluvatar_plugin_v1) - sizeof(void *),
    FAKE_ILUVATAR_PLUGIN_COMMON_INIT
};

FLAGOS_ILUVATAR_PLUGIN_EXPORT const iluvatar_plugin_v1 * flagos_iluvatar_plugin_v1(void) {
    return &fake_table;
}
