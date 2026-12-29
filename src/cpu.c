#define _POSIX_C_SOURCE 200809L
#include "pi.h"

#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

double pi_now(void)
{
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) {
        perror("clock_gettime");
        exit(EXIT_FAILURE);
    }
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

pi_sample pi_serial(uint64_t terms)
{
    pi_sample result = {0};
    double sum = 0.0;
    const double start = pi_now();
    for (uint64_t k = 0; k < terms; ++k)
        sum += pi_term(k);
    result.pi = 4.0 * sum;
    result.seconds = pi_now() - start;
    result.workers = 1;
    return result;
}

pi_sample pi_openmp(uint64_t terms, int threads)
{
    pi_sample result = {0};
    double sum = 0.0;
    const double start = pi_now();
    #pragma omp parallel num_threads(threads) reduction(+:sum)
    {
        #pragma omp single
        result.workers = omp_get_num_threads();
        #pragma omp for schedule(static)
        for (uint64_t k = 0; k < terms; ++k)
            sum += pi_term(k);
    }
    result.pi = 4.0 * sum;
    result.seconds = pi_now() - start;
    return result;
}
