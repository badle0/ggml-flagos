// Host mock AOT kernel module for flagos-check-spacemit.
// Exports the exact 6 spine-triton In-Launch C ABI symbols verified in Phase 1A/1B so the host test
// device can exercise manifest validation, dlopen/dlsym, In-Launch spert::Context* plumbing,
// multi-threaded host_executor dispatch, and plan-cache invalidation on non-RISC-V hosts.

#include <math.h>
#include <stdint.h>

#if defined(__GNUC__) || defined(__clang__)
#    define MOCK_AOT_EXPORT __attribute__((visibility("default")))
#else
#    define MOCK_AOT_EXPORT
#endif

struct mock_memref0d {
    void *  allocated;
    void *  aligned;
    int64_t offset;
};

struct mock_host_tile_ctx {
    uint32_t ith;
    uint32_t nth;
};

static uint32_t tile_index(const void * ctx) {
    return ((const struct mock_host_tile_ctx *) ctx)->ith;
}

MOCK_AOT_EXPORT void add_kernel_tt(void * ctx, int64_t a0, void * ma, int64_t b0, void * mb, int64_t o0, void * mo,
                                   float alpha, int32_t n, int32_t gx, int32_t gy, int32_t gz) {
    (void) a0;
    (void) b0;
    (void) o0;
    (void) gy;
    (void) gz;
    const float * a   = (const float *) ((const struct mock_memref0d *) ma)->aligned;
    const float * b   = (const float *) ((const struct mock_memref0d *) mb)->aligned;
    float *       out = (float *) ((const struct mock_memref0d *) mo)->aligned;
    const int32_t ith = (int32_t) tile_index(ctx);
    for (int32_t i = ith; i < n; i += gx) {
        out[i] = a[i] + alpha * b[i];
    }
}

MOCK_AOT_EXPORT void mul_kernel_tt(void * ctx, int64_t a0, void * ma, int64_t b0, void * mb, int64_t o0, void * mo,
                                   int32_t n, int32_t gx, int32_t gy, int32_t gz) {
    (void) a0;
    (void) b0;
    (void) o0;
    (void) gy;
    (void) gz;
    const float * a   = (const float *) ((const struct mock_memref0d *) ma)->aligned;
    const float * b   = (const float *) ((const struct mock_memref0d *) mb)->aligned;
    float *       out = (float *) ((const struct mock_memref0d *) mo)->aligned;
    const int32_t ith = (int32_t) tile_index(ctx);
    for (int32_t i = ith; i < n; i += gx) {
        out[i] = a[i] * b[i];
    }
}

MOCK_AOT_EXPORT void mul_kernel_ts(void * ctx, int64_t a0, void * ma, int64_t o0, void * mo, float scale, int32_t n,
                                   int32_t gx, int32_t gy, int32_t gz) {
    (void) a0;
    (void) o0;
    (void) gy;
    (void) gz;
    const float * a   = (const float *) ((const struct mock_memref0d *) ma)->aligned;
    float *       out = (float *) ((const struct mock_memref0d *) mo)->aligned;
    const int32_t ith = (int32_t) tile_index(ctx);
    for (int32_t i = ith; i < n; i += gx) {
        out[i] = a[i] * scale;
    }
}

MOCK_AOT_EXPORT void clamp_kernel(void * ctx, int64_t a0, void * ma, int64_t o0, void * mo, float mn, float mx,
                                  int32_t n, int32_t gx, int32_t gy, int32_t gz) {
    (void) a0;
    (void) o0;
    (void) gy;
    (void) gz;
    const float * a   = (const float *) ((const struct mock_memref0d *) ma)->aligned;
    float *       out = (float *) ((const struct mock_memref0d *) mo)->aligned;
    const int32_t ith = (int32_t) tile_index(ctx);
    for (int32_t i = ith; i < n; i += gx) {
        float v = a[i];
        if (v < mn) {
            v = mn;
        }
        if (v > mx) {
            v = mx;
        }
        out[i] = v;
    }
}

MOCK_AOT_EXPORT void silu_forward_kernel(void * ctx, int64_t a0, void * ma, int64_t o0, void * mo, int32_t n,
                                         int32_t gx, int32_t gy, int32_t gz) {
    (void) a0;
    (void) o0;
    (void) gy;
    (void) gz;
    const float * a   = (const float *) ((const struct mock_memref0d *) ma)->aligned;
    float *       out = (float *) ((const struct mock_memref0d *) mo)->aligned;
    const int32_t ith = (int32_t) tile_index(ctx);
    for (int32_t i = ith; i < n; i += gx) {
        const float x = a[i];
        out[i]        = x / (1.0f + expf(-x));
    }
}

MOCK_AOT_EXPORT void sigmoid_forward_kernel(void * ctx, int64_t a0, void * ma, int64_t o0, void * mo, int32_t n,
                                            int32_t gx, int32_t gy, int32_t gz) {
    (void) a0;
    (void) o0;
    (void) gy;
    (void) gz;
    const float * a   = (const float *) ((const struct mock_memref0d *) ma)->aligned;
    float *       out = (float *) ((const struct mock_memref0d *) mo)->aligned;
    const int32_t ith = (int32_t) tile_index(ctx);
    for (int32_t i = ith; i < n; i += gx) {
        const float x = a[i];
        out[i]        = 1.0f / (1.0f + expf(-x));
    }
}
