#include "pi.h"

#include <errno.h>
#include <inttypes.h>
#include <math.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { MAX_REPEATS = 1000 };
static const uint64_t MAX_TERMS = UINT64_C(1000000000000);

static void usage(const char *program)
{
    printf("Uso: %s [opções]\n"
           "  --terms N       Termos de Leibniz (1..10^12; padrão: 10000000)\n"
           "  --repeats R     Repetições medidas (1..1000; padrão: 5)\n"
           "  --threads T     Threads OpenMP (1..65536; padrão: máximo do runtime)\n"
           "  --backend B     all, serial, openmp ou cuda (padrão: all)\n"
           "  --csv ARQUIVO   Salva resumo em CSV (sobrescreve o arquivo)\n"
           "  --help          Mostra esta ajuda\n", program);
}

static int number(const char *text, uint64_t maximum, uint64_t *result)
{
    if (!*text) return 0;
    for (const char *p = text; *p; ++p)
        if (*p < '0' || *p > '9') return 0;
    errno = 0;
    char *end;
    const unsigned long long value = strtoull(text, &end, 10);
    if (errno || *end || value == 0 || value > maximum) return 0;
    *result = (uint64_t)value;
    return 1;
}

static int by_time(const void *left, const void *right)
{
    const double a = ((const pi_sample *)left)->seconds;
    const double b = ((const pi_sample *)right)->seconds;
    return (a > b) - (a < b);
}

int main(int argc, char **argv)
{
    uint64_t terms = 10000000, value;
    int repeats = 5, threads = omp_get_max_threads();
    const char *backend = "all", *csv_path = NULL;
    for (int i = 1; i < argc; ++i) {
        const char *option = argv[i];
        if (!strcmp(option, "--help")) { usage(argv[0]); return 0; }
        if (i + 1 >= argc) {
            fprintf(stderr, "Opção sem valor: %s\n", option); return 2;
        }
        const char *arg = argv[++i];
        if (!strcmp(option, "--terms") && number(arg, MAX_TERMS, &value))
            terms = value;
        else if (!strcmp(option, "--repeats") && number(arg, MAX_REPEATS, &value))
            repeats = (int)value;
        else if (!strcmp(option, "--threads") && number(arg, 65536, &value))
            threads = (int)value;
        else if (!strcmp(option, "--backend") &&
                 (!strcmp(arg, "all") || !strcmp(arg, "serial") ||
                  !strcmp(arg, "openmp") || !strcmp(arg, "cuda")))
            backend = arg;
        else if (!strcmp(option, "--csv") && *arg)
            csv_path = arg;
        else {
            fprintf(stderr, "Opção ou valor inválido: %s %s\n", option, arg); return 2;
        }
    }
    omp_set_dynamic(0);
    int use_cuda = 0;
    const int all = !strcmp(backend, "all");
    if (all || !strcmp(backend, "cuda")) {
#ifdef PI_WITH_CUDA
        char error[512];
        int status = pi_cuda_prepare(error, sizeof(error));
        if (status != 0) {
            fprintf(stderr, "CUDA: %s\n", error);
            if (!all || status < 0) return 1;
        } else {
            use_cuda = 1;
            fprintf(stderr, "GPU: %s\n", pi_cuda_device());
        }
#else
        fprintf(stderr, "CUDA não incluído neste binário; compile com make cuda.\n");
        if (!all) return 2;
#endif
    }
    FILE *csv = NULL;
    if (csv_path) {
        csv = fopen(csv_path, "w");
        if (!csv) { perror(csv_path); goto failure; }
        fprintf(csv, "backend,terms,repeats,workers,pi,abs_error,median_s,min_s,max_s,speedup,kernel_s,seconds_saved,time_reduction_pct,cpu_efficiency\n");
    }
    printf("Série de Leibniz | termos: %" PRIu64 " | repetições: %d\n", terms, repeats);
    printf("Um aquecimento completo por método, excluído das medições.\n");
    printf("%-8s %7s %19s %11s %12s %12s %12s %9s %11s\n",
           "Método", "Workers", "PI", "Erro abs.", "Mediana (s)", "Mínimo (s)", "Máximo (s)", "Speedup", "Redução (%)");
    const char *names[] = {"serial", "openmp", "cuda"};
    double serial_median = 0.0;
    for (int method = 0; method < 3; ++method) {
        if (!all && strcmp(backend, names[method])) continue;
        if (method == 2 && !use_cuda) continue;
        pi_sample samples[MAX_REPEATS];
        for (int r = -1; r < repeats; ++r) {
            pi_sample sample = {0};
            if (method == 0) sample = pi_serial(terms);
            else if (method == 1) sample = pi_openmp(terms, threads);
#ifdef PI_WITH_CUDA
            else {
                char error[512];
                if (pi_cuda_run(terms, &sample, error, sizeof(error))) {
                    fprintf(stderr, "Erro CUDA: %s\n", error); goto failure;
                }
            }
#endif
            if (!isfinite(sample.pi) || sample.seconds <= 0.0) {
                fprintf(stderr, "Resultado ou duração inválida no método %s.\n", names[method]);
                goto failure;
            }
            if (r >= 0) samples[r] = sample;
        }
        qsort(samples, (size_t)repeats, sizeof(samples[0]), by_time);
        const pi_sample selected = samples[repeats / 2];
        const double median = repeats % 2 ? selected.seconds :
                              (selected.seconds + samples[repeats / 2 - 1].seconds) / 2.0;
        if (method == 0) serial_median = median;
        const double speedup = serial_median > 0.0 ? serial_median / median : 0.0;
        const double saved = serial_median - median;
        const double reduction_pct = speedup > 0.0 ? 100.0 * saved / serial_median : 0.0;
        const double error = fabs(selected.pi - acos(-1.0));
        char speedup_text[32];
        char reduction_text[32];
        if (speedup > 0.0) snprintf(speedup_text, sizeof(speedup_text), "%.3fx", speedup);
        else snprintf(speedup_text, sizeof(speedup_text), "n/a");
        if (speedup > 0.0) snprintf(reduction_text, sizeof(reduction_text), "%+.2f", reduction_pct);
        else snprintf(reduction_text, sizeof(reduction_text), "n/a");
        printf("%-8s %7d %19.15f %11.3e %12.6g %12.6g %12.6g %9s %11s\n",
               names[method], selected.workers, selected.pi, error, median,
               samples[0].seconds, samples[repeats - 1].seconds, speedup_text, reduction_text);
        if (method != 0 && speedup > 0.0) {
            printf("  Economia frente ao serial: %+.6g s", saved);
            if (method == 1)
                printf(" | Eficiência CPU: %.2f%%", 100.0 * speedup / selected.workers);
            putchar('\n');
        }
        if (method == 2)
            printf("  Intervalo GPU da amostra central: %.6g s (eventos CUDA).\n", selected.kernel_seconds);
        if (csv) {
            fprintf(csv, "%s,%" PRIu64 ",%d,%d,%.17g,%.17g,%.17g,%.17g,%.17g,",
                    names[method], terms, repeats, selected.workers, selected.pi,
                    error, median, samples[0].seconds, samples[repeats - 1].seconds);
            if (speedup > 0.0) fprintf(csv, "%.17g", speedup);
            fputc(',', csv);
            if (method == 2) fprintf(csv, "%.17g", selected.kernel_seconds);
            fputc(',', csv);
            if (speedup > 0.0) fprintf(csv, "%.17g", saved);
            fputc(',', csv);
            if (speedup > 0.0) fprintf(csv, "%.17g", reduction_pct);
            fputc(',', csv);
            if (speedup > 0.0 && method != 2)
                fprintf(csv, "%.17g", speedup / selected.workers);
            fputc('\n', csv);
        }
    }
    if (csv && fclose(csv) != 0) { csv = NULL; perror(csv_path); goto failure; }
#ifdef PI_WITH_CUDA
    pi_cuda_cleanup();
#endif
    return 0;

failure:
    if (csv) fclose(csv);
#ifdef PI_WITH_CUDA
    pi_cuda_cleanup();
#endif
    return 1;
}
