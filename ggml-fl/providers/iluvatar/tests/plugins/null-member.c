#include "fake-plugin-common.h"

static const iluvatar_plugin_v1 fake_table = {
    FLAGOS_ILUVATAR_PLUGIN_API_VERSION,
    sizeof(iluvatar_plugin_v1),
    fake_device_probe,
    fake_device_open,
    fake_device_close,
    fake_device_info,
    fake_device_memory,
    fake_buffer_alloc,
    fake_buffer_free,
    fake_buffer_base,
    fake_buffer_clear,
    fake_mem_write,
    fake_mem_read,
    fake_mem_fill,
    fake_mem_copy_d2d,
    fake_stream_create,
    fake_stream_destroy,
    fake_stream_synchronize,
    fake_module_load_data,
    fake_module_unload,
    fake_kernel_get,
    NULL, /* fault: launch_batch is NULL */
    fake_get_proc_address
};

FLAGOS_ILUVATAR_PLUGIN_EXPORT const iluvatar_plugin_v1 * flagos_iluvatar_plugin_v1(void) {
    (void) fake_launch_batch;
    return &fake_table;
}
