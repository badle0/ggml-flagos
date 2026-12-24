#pragma once

// Minimal test-only CoreX/CUDA Driver API header for running the unmodified
// flagos-iluvatar-plugin.cpp on non-CoreX hosts (never used on BI-V150).

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef int      CUresult;
typedef int      CUdevice;
typedef void *   CUcontext;
typedef void *   CUstream;
typedef void *   CUevent;
typedef void *   CUgraph;
typedef void *   CUgraphExec;
typedef void *   CUgraphNode;
typedef void *   CUmodule;
typedef void *   CUfunction;
typedef uint64_t CUdeviceptr;

typedef enum CUdevice_attribute_enum {
    CU_DEVICE_ATTRIBUTE_WARP_SIZE                = 10,
    CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT     = 16,
    CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR = 75,
    CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR = 76,
} CUdevice_attribute;

#define CUDA_SUCCESS             0
#define CUDA_ERROR_INVALID_VALUE 1
#define CUDA_ERROR_OUT_OF_MEMORY 2
#define CUDA_ERROR_NO_DEVICE     100
#define CUDA_ERROR_NOT_FOUND     500
#define CUDA_ERROR_UNKNOWN       999

#define CU_STREAM_DEFAULT        0x0u
#define CU_STREAM_NON_BLOCKING   0x1u
#define CU_EVENT_DEFAULT         0x0u

typedef enum CUstreamCaptureMode_enum {
    CU_STREAM_CAPTURE_MODE_GLOBAL       = 0,
    CU_STREAM_CAPTURE_MODE_THREAD_LOCAL = 1,
    CU_STREAM_CAPTURE_MODE_RELAXED      = 2,
} CUstreamCaptureMode;

CUresult cuInit(unsigned int flags);
CUresult cuDriverGetVersion(int * driverVersion);
CUresult cuDeviceGetCount(int * count);
CUresult cuDeviceGet(CUdevice * device, int ordinal);
CUresult cuDeviceGetName(char * name, int len, CUdevice dev);
CUresult cuDeviceGetAttribute(int * pi, CUdevice_attribute attrib, CUdevice dev);
CUresult cuDeviceTotalMem(size_t * bytes, CUdevice dev);
CUresult cuDeviceGetPCIBusId(char * pciBusId, int len, CUdevice dev);
CUresult cuDevicePrimaryCtxRetain(CUcontext * pctx, CUdevice dev);
CUresult cuDevicePrimaryCtxRelease(CUdevice dev);
CUresult cuCtxSetCurrent(CUcontext ctx);
CUresult cuMemGetInfo(size_t * free_mem, size_t * total_mem);
CUresult cuMemAlloc(CUdeviceptr * dptr, size_t bytesize);
CUresult cuMemFree(CUdeviceptr dptr);
CUresult cuMemsetD8(CUdeviceptr dstDevice, unsigned char uc, size_t N);
CUresult cuMemcpyHtoD(CUdeviceptr dstDevice, const void * srcHost, size_t ByteCount);
CUresult cuMemcpyDtoH(void * dstHost, CUdeviceptr srcDevice, size_t ByteCount);
CUresult cuMemcpyDtoD(CUdeviceptr dstDevice, CUdeviceptr srcDevice, size_t ByteCount);
CUresult cuStreamCreate(CUstream * phStream, unsigned int flags);
CUresult cuStreamDestroy(CUstream hStream);
CUresult cuStreamSynchronize(CUstream hStream);
CUresult cuEventCreate(CUevent * phEvent, unsigned int flags);
CUresult cuEventDestroy(CUevent hEvent);
CUresult cuEventRecord(CUevent hEvent, CUstream hStream);
CUresult cuEventElapsedTime(float * pMilliseconds, CUevent hStart, CUevent hEnd);
CUresult cuStreamBeginCapture(CUstream hStream, CUstreamCaptureMode mode);
CUresult cuStreamEndCapture(CUstream hStream, CUgraph * phGraph);
CUresult cuGraphInstantiate(CUgraphExec * phGraphExec, CUgraph hGraph, CUgraphNode * phErrorNode, char * logBuffer,
                            size_t bufferSize);
CUresult cuGraphDestroy(CUgraph hGraph);
CUresult cuGraphLaunch(CUgraphExec hGraphExec, CUstream hStream);
CUresult cuGraphExecDestroy(CUgraphExec hGraphExec);
CUresult cuModuleLoadData(CUmodule * module, const void * image);
CUresult cuModuleUnload(CUmodule hmod);
CUresult cuModuleGetFunction(CUfunction * hfunc, CUmodule hmod, const char * name);
CUresult cuLaunchKernel(CUfunction f,
                        unsigned int gridDimX, unsigned int gridDimY, unsigned int gridDimZ,
                        unsigned int blockDimX, unsigned int blockDimY, unsigned int blockDimZ,
                        unsigned int sharedMemBytes, CUstream hStream,
                        void ** kernelParams, void ** extra);

#ifdef __cplusplus
}
#endif
