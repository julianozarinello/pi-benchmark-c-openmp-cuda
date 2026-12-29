#include "pi.h"
#include <cuda_runtime.h>
#include <cstdio>

enum { THREADS = 256, MAX_BLOCKS = 4096 };
static double *buffer_a = nullptr, *buffer_b = nullptr;
static cudaEvent_t event_start = nullptr, event_stop = nullptr;
static char device_name[256];

/* Redução em árvore por bloco; não depende de atomicAdd(double). */
__device__ double block_sum(double value, double *shared)
{
    shared[threadIdx.x] = value;
    __syncthreads();
    for (unsigned offset = blockDim.x / 2; offset > 0; offset /= 2) {
        if (threadIdx.x < offset)
            shared[threadIdx.x] += shared[threadIdx.x + offset];
        __syncthreads();
    }
    return shared[0];
}

__global__ void leibniz(uint64_t terms, double *partial)
{
    __shared__ double shared[THREADS];
    const uint64_t stride = (uint64_t)blockDim.x * gridDim.x;
    double sum = 0.0;
    for (uint64_t k = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
         k < terms; k += stride)
        sum += pi_term(k);
    const double total = block_sum(sum, shared);
    if (threadIdx.x == 0)
        partial[blockIdx.x] = total;
}

__global__ void reduce_partials(const double *input, double *output,
                                unsigned count)
{
    __shared__ double shared[THREADS];
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    const double total = block_sum(i < count ? input[i] : 0.0, shared);
    if (threadIdx.x == 0)
        output[blockIdx.x] = total;
}

static int check(cudaError_t status, char *error, unsigned long capacity)
{
    if (status == cudaSuccess)
        return 0;
    std::snprintf(error, capacity, "%s", cudaGetErrorString(status));
    return -1;
}

void pi_cuda_cleanup(void)
{
    if (buffer_a) cudaFree(buffer_a);
    if (buffer_b) cudaFree(buffer_b);
    if (event_start) cudaEventDestroy(event_start);
    if (event_stop) cudaEventDestroy(event_stop);
    buffer_a = buffer_b = nullptr;
    event_start = event_stop = nullptr;
}

int pi_cuda_prepare(char *error, unsigned long capacity)
{
    int count = 0;
    if (check(cudaGetDeviceCount(&count), error, capacity) != 0)
        return 1; /* runtime/driver indisponível */
    if (count == 0) {
        std::snprintf(error, capacity, "nenhuma GPU NVIDIA disponível");
        return 1;
    }
    cudaDeviceProp props;
    if (check(cudaSetDevice(0), error, capacity) ||
        check(cudaGetDeviceProperties(&props, 0), error, capacity) ||
        check(cudaMalloc((void **)&buffer_a, MAX_BLOCKS * sizeof(double)), error, capacity) ||
        check(cudaMalloc((void **)&buffer_b, MAX_BLOCKS * sizeof(double)), error, capacity) ||
        check(cudaEventCreate(&event_start), error, capacity) ||
        check(cudaEventCreate(&event_stop), error, capacity)) {
        pi_cuda_cleanup();
        return -1;
    }
    std::snprintf(device_name, sizeof(device_name), "%s", props.name);
    return 0;
}

const char *pi_cuda_device(void) { return device_name; }

int pi_cuda_run(uint64_t terms, pi_sample *sample, char *error,
                unsigned long capacity)
{
    unsigned blocks = (unsigned)((terms + THREADS - 1) / THREADS > MAX_BLOCKS
                      ? MAX_BLOCKS : (terms + THREADS - 1) / THREADS);
    const double start = pi_now();
    if (check(cudaEventRecord(event_start), error, capacity)) return -1;
    leibniz<<<blocks, THREADS>>>(terms, buffer_a);
    if (check(cudaGetLastError(), error, capacity)) return -1;
    double *input = buffer_a, *output = buffer_b;
    unsigned count = blocks;
    while (count > 1) {
        const unsigned next = (count + THREADS - 1) / THREADS;
        reduce_partials<<<next, THREADS>>>(input, output, count);
        if (check(cudaGetLastError(), error, capacity)) return -1;
        double *swap = input;
        input = output;
        output = swap;
        count = next;
    }
    if (check(cudaEventRecord(event_stop), error, capacity)) return -1;
    double sum;
    /* Cópia bloqueante no mesmo stream: aguarda todas as reduções. */
    if (check(cudaMemcpy(&sum, input, sizeof(sum), cudaMemcpyDeviceToHost), error, capacity))
        return -1;
    sample->pi = 4.0 * sum;
    sample->seconds = pi_now() - start;
    float elapsed_ms;
    if (check(cudaEventSynchronize(event_stop), error, capacity) ||
        check(cudaEventElapsedTime(&elapsed_ms, event_start, event_stop), error, capacity))
        return -1;
    sample->kernel_seconds = (double)elapsed_ms / 1000.0;
    sample->workers = THREADS;
    return 0;
}
