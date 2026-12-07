// PATCH-834 / PATCH-835 (patches 0093 / 0094): makes Vulkan memory calls fail on demand, to check the error paths on a real GPU.
// Not part of the quick suite and not run in CI: it needs a GPU and a llama-server built with the Vulkan backend (Linux).
//   cc -shared -fPIC -O2 -o vk_fault_shim.so tests/vk_fault_shim.c -ldl
//   VKFAIL_FLAG=/path/flag VKFAIL_STATS=/path/stats LD_PRELOAD=./vk_fault_shim.so llama-server ...
// While the flag file exists its first word picks the call that fails with VK_ERROR_OUT_OF_DEVICE_MEMORY: "alloc" (vkAllocateMemory), "bind"
// (vkBindBufferMemory) or "map" (vkMapMemory). The stats file holds "live=<allocations not freed> live_bytes=<their size> failed=<injected>".
// ggml-vulkan loads its functions through vkGetInstanceProcAddr / vkGetDeviceProcAddr, so those two are wrapped.
#define _GNU_SOURCE
#include <dlfcn.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>

static PFN_vkGetInstanceProcAddr real_gipa;
static PFN_vkGetDeviceProcAddr real_gdpa;
static PFN_vkAllocateMemory real_alloc;
static PFN_vkFreeMemory real_free;
static PFN_vkBindBufferMemory real_bind;
static PFN_vkMapMemory real_map;

#define MAX_LIVE 65536
static struct { VkDeviceMemory mem; VkDeviceSize size; } live[MAX_LIVE];
static long n_live, n_failed;
static unsigned long long live_bytes;
static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;

static void write_stats(void) {      // under mu
    const char * p = getenv("VKFAIL_STATS");
    FILE * f = p ? fopen(p, "w") : NULL;
    if (f) {
        fprintf(f, "live=%ld live_bytes=%llu failed=%ld\n", n_live, live_bytes, n_failed);
        fclose(f);
    }
}

static int must_fail(const char * what) {
    const char * p = getenv("VKFAIL_FLAG");
    FILE * f = p ? fopen(p, "r") : NULL;
    if (!f) {
        return 0;
    }
    char word[16] = {0};
    const int got = fscanf(f, "%15s", word);
    fclose(f);
    if (got != 1 || strcmp(word, what)) {
        return 0;
    }
    pthread_mutex_lock(&mu);
    n_failed++;
    fprintf(stderr, "vk_fault_shim: failing %s (#%ld)\n", what, n_failed);
    write_stats();
    pthread_mutex_unlock(&mu);
    return 1;
}

static VKAPI_ATTR VkResult VKAPI_CALL my_alloc(VkDevice d, const VkMemoryAllocateInfo * info, const VkAllocationCallbacks * cb, VkDeviceMemory * mem) {
    if (must_fail("alloc")) {
        return VK_ERROR_OUT_OF_DEVICE_MEMORY;
    }
    const VkResult r = real_alloc(d, info, cb, mem);
    if (r == VK_SUCCESS) {
        pthread_mutex_lock(&mu);
        for (int i = 0; i < MAX_LIVE; i++) {
            if (live[i].mem == VK_NULL_HANDLE) {
                live[i].mem = *mem;
                live[i].size = info->allocationSize;
                n_live++;
                live_bytes += info->allocationSize;
                break;
            }
        }
        write_stats();
        pthread_mutex_unlock(&mu);
    }
    return r;
}

static VKAPI_ATTR void VKAPI_CALL my_free(VkDevice d, VkDeviceMemory mem, const VkAllocationCallbacks * cb) {
    if (mem != VK_NULL_HANDLE) {
        pthread_mutex_lock(&mu);
        for (int i = 0; i < MAX_LIVE; i++) {
            if (live[i].mem == mem) {
                live[i].mem = VK_NULL_HANDLE;
                n_live--;
                live_bytes -= live[i].size;
                break;
            }
        }
        write_stats();
        pthread_mutex_unlock(&mu);
    }
    real_free(d, mem, cb);
}

static VKAPI_ATTR VkResult VKAPI_CALL my_bind(VkDevice d, VkBuffer b, VkDeviceMemory mem, VkDeviceSize off) {
    return must_fail("bind") ? VK_ERROR_OUT_OF_DEVICE_MEMORY : real_bind(d, b, mem, off);
}

static VKAPI_ATTR VkResult VKAPI_CALL my_map(VkDevice d, VkDeviceMemory mem, VkDeviceSize off, VkDeviceSize size, VkMemoryMapFlags flags, void ** data) {
    return must_fail("map") ? VK_ERROR_OUT_OF_DEVICE_MEMORY : real_map(d, mem, off, size, flags, data);
}

#define WRAP(vkname, mine, real)                       \
    if (!strcmp(name, vkname)) {                       \
        if (!f) return NULL;                           \
        real = (__typeof__(real)) f;                   \
        return (PFN_vkVoidFunction) mine;              \
    }

static PFN_vkVoidFunction pick(const char * name, PFN_vkVoidFunction f) {
    WRAP("vkAllocateMemory", my_alloc, real_alloc)
    WRAP("vkFreeMemory", my_free, real_free)
    WRAP("vkBindBufferMemory", my_bind, real_bind)
    WRAP("vkMapMemory", my_map, real_map)
    return f;
}

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL vkGetDeviceProcAddr(VkDevice d, const char * name) {
    if (!real_gdpa) {
        real_gdpa = (PFN_vkGetDeviceProcAddr) dlsym(RTLD_NEXT, "vkGetDeviceProcAddr");
    }
    return pick(name, real_gdpa(d, name));
}

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL vkGetInstanceProcAddr(VkInstance i, const char * name) {
    if (!real_gipa) {
        real_gipa = (PFN_vkGetInstanceProcAddr) dlsym(RTLD_NEXT, "vkGetInstanceProcAddr");
    }
    if (!strcmp(name, "vkGetDeviceProcAddr")) {
        return (PFN_vkVoidFunction) vkGetDeviceProcAddr;
    }
    return pick(name, real_gipa(i, name));
}
