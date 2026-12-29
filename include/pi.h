#ifndef PI_H
#define PI_H

#include <stdint.h>

/* A mesma expressão e precisão são usadas em todas as implementações. */
#ifdef __CUDACC__
#define PI_HD __host__ __device__
#else
#define PI_HD
#endif
static PI_HD inline double pi_term(uint64_t k)
{
    return ((k & 1U) ? -1.0 : 1.0) / (2.0 * (double)k + 1.0);
}

typedef struct {
    double pi;
    double seconds;
    double kernel_seconds; /* zero nos métodos CPU */
    int workers; /* threads OpenMP; threads por bloco no CUDA */
} pi_sample;

#ifdef __cplusplus
extern "C" {
#endif
double pi_now(void);
pi_sample pi_serial(uint64_t terms);
pi_sample pi_openmp(uint64_t terms, int threads);

#ifdef PI_WITH_CUDA
/* Contexto e buffers são criados uma vez, antes do aquecimento. */
int pi_cuda_prepare(char *error, unsigned long capacity);
int pi_cuda_run(uint64_t terms, pi_sample *sample, char *error,
                unsigned long capacity);
void pi_cuda_cleanup(void);
const char *pi_cuda_device(void);
#endif
#ifdef __cplusplus
}
#endif
#endif
