// ENGINE-1876 (review item 7): patch 0118's "no AVX-512 kernels in this CPU variant" note is said once by whichever worker thread gets there
// first. It was a plain static int read and written by every thread on its first Q4_K / Q6_K / IQ4_XS / MXFP4 dot product: a data race,
// and with several threads arriving together the line could print more than once. This starts THREADS threads on one barrier, all calling
// the variant's ggml_vec_dot_q4_K_q8_K at once with GGML_K_AVX512=1 (which asks for the kernels, so the note prints), and counts the line.
//   cc -O1 -pthread tests/k512_note_once.c -o k512_note_once -ldl
//   ./k512_note_once <libggml-cpu-VARIANT.so built WITHOUT the AVX-512 kernels, e.g. haswell>     -> "k512_note_once: PASS (1 line, 32 threads)"
// Build it and the library with -fsanitize=thread to see the race itself (the old flag is reported, the atomic one is not).
// Exit 0 = exactly one line; 1 = another count; 2 = setup failed (no library, no symbol). Run it several times: one race chance per process.
#define _GNU_SOURCE
#include <dlfcn.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define THREADS 32
#define QK_K 256
// block sizes of b13565 (ggml-common.h): block_q4_K = 2 fp16 + 12 scale bytes + 128 quant bytes; block_q8_K = float d + 256 int8 + 16 int16 sums
#define Q4_K_BYTES (2 * 2 + 12 + QK_K / 2)
#define Q8_K_BYTES (4 + QK_K + 2 * (QK_K / 16))

typedef void (*vec_dot_fn)(int n, float * s, size_t bs, const void * vx, size_t bx, const void * vy, size_t by, int nrc);

static vec_dot_fn fn;
static pthread_barrier_t bar;
static _Alignas(64) unsigned char xq[Q4_K_BYTES];
static _Alignas(64) unsigned char yq[Q8_K_BYTES];

static void * worker(void * arg) {
    float s = 0.0f;
    (void) arg;
    pthread_barrier_wait(&bar);
    fn(QK_K, &s, 0, xq, 0, yq, 0, 1);
    return NULL;
}

int main(int argc, char ** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s <libggml-cpu-VARIANT.so>\n", argv[0]);
        return 2;
    }
    setenv("GGML_K_AVX512", "1", 1);
    char tmpl[] = "/tmp/k512_note_once_XXXXXX";
    const char * dir = getenv("TMPDIR");
    char path[4096];
    snprintf(path, sizeof path, "%s/k512_note_once_XXXXXX", dir && dir[0] ? dir : "/tmp");
    int fd = mkstemp(path);
    if (fd < 0) {
        fd = mkstemp(tmpl);
        if (fd < 0) { perror("mkstemp"); return 2; }
        strcpy(path, tmpl);
    }
    void * h = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (!h) { fprintf(stderr, "k512_note_once: dlopen failed: %s\n", dlerror()); return 2; }
    fn = (vec_dot_fn) dlsym(h, "ggml_vec_dot_q4_K_q8_K");
    if (!fn) { fprintf(stderr, "k512_note_once: no ggml_vec_dot_q4_K_q8_K in %s\n", argv[1]); return 2; }
    if (dlsym(h, "ggml_cpu_k512_state")) {
        fprintf(stderr, "k512_note_once: %s has the AVX-512 kernels: pass a variant without them (e.g. haswell)\n", argv[1]);
        return 2;
    }

    fflush(stderr);
    int saved = dup(2);
    dup2(fd, 2);                                  // the library writes its note to stderr: catch it in the file
    pthread_t t[THREADS];
    pthread_barrier_init(&bar, NULL, THREADS);
    for (int i = 0; i < THREADS; ++i) pthread_create(&t[i], NULL, worker, NULL);
    for (int i = 0; i < THREADS; ++i) pthread_join(t[i], NULL);
    fflush(stderr);
    dup2(saved, 2);
    close(saved);

    FILE * f = fopen(path, "r");
    int lines = 0;
    char buf[1024];
    while (f && fgets(buf, sizeof buf, f)) {
        if (strstr(buf, "GGML_K_AVX512 set but this CPU library variant has no AVX-512")) lines++;
    }
    if (f) fclose(f);
    unlink(path);
    if (lines != 1) {
        printf("k512_note_once: FAIL (%d lines from %d threads, want exactly 1)\n", lines, THREADS);
        return 1;
    }
    printf("k512_note_once: PASS (1 line, %d threads)\n", THREADS);
    return 0;
}
