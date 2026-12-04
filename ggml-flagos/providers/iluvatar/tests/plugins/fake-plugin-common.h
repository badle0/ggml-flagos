#pragma once

#include "flagos-iluvatar-blas.h"
#include "flagos-iluvatar-ext.h"
#include "flagos-iluvatar-plugin.h"

static enum iluvatar_status fake_device_probe(uint32_t * out_count) {
    if (out_count != NULL) {
        *out_count = 1;
    }
    return ILUVATAR_STATUS_SUCCESS;
}

static enum iluvatar_status fake_device_open(uint32_t ordinal, iluvatar_plugin_device ** out_dev) {
    (void) ordinal;
    (void) out_dev;
    return ILUVATAR_STATUS_SUCCESS;
}

static void fake_device_close(iluvatar_plugin_device * dev) {
    (void) dev;
}

static enum iluvatar_status fake_device_info(iluvatar_plugin_device * dev, struct iluvatar_device_info * out_info) {
    (void) dev;
    (void) out_info;
    return ILUVATAR_STATUS_SUCCESS;
}

static enum iluvatar_status fake_device_memory(iluvatar_plugin_device * dev, size_t * out_free, size_t * out_total) {
    (void) dev;
    if (out_free != NULL) {
        *out_free = 0;
    }
    if (out_total != NULL) {
        *out_total = 0;
    }
    return ILUVATAR_STATUS_SUCCESS;
}

static enum iluvatar_status fake_buffer_alloc(iluvatar_plugin_device * dev, size_t size,
                                              iluvatar_plugin_buffer ** out_buf) {
    (void) dev;
    (void) size;
    (void) out_buf;
    return ILUVATAR_STATUS_ALLOC_FAILED;
}

static void fake_buffer_free(iluvatar_plugin_buffer * buf) {
    (void) buf;
}

static void * fake_buffer_base(iluvatar_plugin_buffer * buf) {
    (void) buf;
    return NULL;
}

static enum iluvatar_status fake_buffer_clear(iluvatar_plugin_buffer * buf, uint8_t value, size_t size) {
    (void) buf;
    (void) value;
    (void) size;
    return ILUVATAR_STATUS_SUCCESS;
}

static enum iluvatar_status fake_mem_write(iluvatar_plugin_buffer * buf, size_t off, const void * src, size_t size) {
    (void) buf;
    (void) off;
    (void) src;
    (void) size;
    return ILUVATAR_STATUS_SUCCESS;
}

static enum iluvatar_status fake_mem_read(iluvatar_plugin_buffer * buf, size_t off, void * dst, size_t size) {
    (void) buf;
    (void) off;
    (void) dst;
    (void) size;
    return ILUVATAR_STATUS_SUCCESS;
}

static enum iluvatar_status fake_mem_fill(iluvatar_plugin_buffer * buf, size_t off, uint8_t value, size_t size) {
    (void) buf;
    (void) off;
    (void) value;
    (void) size;
    return ILUVATAR_STATUS_SUCCESS;
}

static enum iluvatar_status fake_mem_copy_d2d(iluvatar_plugin_buffer * dst, size_t dst_off,
                                              iluvatar_plugin_buffer * src, size_t src_off, size_t size) {
    (void) dst;
    (void) dst_off;
    (void) src;
    (void) src_off;
    (void) size;
    return ILUVATAR_STATUS_SUCCESS;
}

static enum iluvatar_status fake_stream_create(iluvatar_plugin_device * dev, iluvatar_plugin_stream ** out_stream) {
    (void) dev;
    (void) out_stream;
    return ILUVATAR_STATUS_SUCCESS;
}

static void fake_stream_destroy(iluvatar_plugin_stream * stream) {
    (void) stream;
}

static enum iluvatar_status fake_stream_synchronize(iluvatar_plugin_stream * stream) {
    (void) stream;
    return ILUVATAR_STATUS_SUCCESS;
}

static enum iluvatar_status fake_module_load_data(iluvatar_plugin_device * dev, const void * data, size_t size,
                                                  iluvatar_plugin_module ** out_mod) {
    (void) dev;
    (void) data;
    (void) size;
    (void) out_mod;
    return ILUVATAR_STATUS_SUCCESS;
}

static void fake_module_unload(iluvatar_plugin_module * mod) {
    (void) mod;
}

static enum iluvatar_status fake_kernel_get(iluvatar_plugin_module * mod, const char * symbol,
                                            iluvatar_plugin_kernel ** out_kernel) {
    (void) mod;
    (void) symbol;
    (void) out_kernel;
    return ILUVATAR_STATUS_SUCCESS;
}

static enum iluvatar_status fake_launch_batch(iluvatar_plugin_stream * stream,
                                              const struct iluvatar_launch_desc * steps, size_t count) {
    (void) stream;
    (void) steps;
    (void) count;
    return ILUVATAR_STATUS_SUCCESS;
}

static void * fake_get_proc_address(const char * name) {
    (void) name;
    return NULL;
}

#define FAKE_ILUVATAR_PLUGIN_COMMON_INIT \
    fake_device_probe,                   \
    fake_device_open,                    \
    fake_device_close,                   \
    fake_device_info,                    \
    fake_device_memory,                  \
    fake_buffer_alloc,                   \
    fake_buffer_free,                    \
    fake_buffer_base,                    \
    fake_buffer_clear,                   \
    fake_mem_write,                      \
    fake_mem_read,                       \
    fake_mem_fill,                       \
    fake_mem_copy_d2d,                   \
    fake_stream_create,                  \
    fake_stream_destroy,                 \
    fake_stream_synchronize,             \
    fake_module_load_data,               \
    fake_module_unload,                  \
    fake_kernel_get,                     \
    fake_launch_batch,                   \
    fake_get_proc_address
