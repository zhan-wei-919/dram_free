#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <time.h>
#include <unistd.h>

#define MAX_WORKERS 64
#define SUB_STRIPE_BYTES (4ULL * 1024ULL * 1024ULL) /* 4 MiB NVMe sweet spot */

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

typedef struct {
    uint64_t offset;
    uint8_t *buf;
    uint64_t size;
} io_task_t;

typedef struct io_pool {
    int fd;
    char *path;
    int num_threads;
    int pin_numa_start_cpu; /* < 0 disables pinning */
    int pin_numa_num_cpus;
    int use_odirect;

    pthread_t threads[MAX_WORKERS];
    pthread_mutex_t mu;
    pthread_cond_t cv_work;
    pthread_cond_t cv_done;
    pthread_mutex_t batch_mu;

    const io_task_t *tasks;
    int num_tasks;
    int is_write;
    atomic_int next_idx;
    atomic_int err_code;
    uint64_t generation;
    int active_workers;
    int stop;
} io_pool_t;

typedef struct {
    io_pool_t *pool;
    int tid;
} worker_init_t;

static void maybe_pin_worker(const io_pool_t *p, int tid) {
    if (p->pin_numa_start_cpu < 0 || p->pin_numa_num_cpus <= 0) return;
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    int cpu = p->pin_numa_start_cpu + (tid % p->pin_numa_num_cpus);
    CPU_SET(cpu, &cpuset);
    (void)pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &cpuset);
}

static int do_pread_full(int fd, uint8_t *buf, uint64_t size, uint64_t offset) {
    uint64_t done = 0;
    while (done < size) {
        ssize_t r = pread(fd, buf + done, (size_t)(size - done), (off_t)(offset + done));
        if (r < 0) {
            if (errno == EINTR) continue;
            return errno;
        }
        if (r == 0) return EIO;
        done += (uint64_t)r;
    }
    return 0;
}

static int do_pwrite_full(int fd, const uint8_t *buf, uint64_t size, uint64_t offset) {
    uint64_t done = 0;
    while (done < size) {
        ssize_t r = pwrite(fd, buf + done, (size_t)(size - done), (off_t)(offset + done));
        if (r < 0) {
            if (errno == EINTR) continue;
            return errno;
        }
        if (r == 0) return EIO;
        done += (uint64_t)r;
    }
    return 0;
}

static void *worker_main(void *arg) {
    worker_init_t *wi = (worker_init_t *)arg;
    io_pool_t *p = wi->pool;
    int tid = wi->tid;
    free(wi);

    maybe_pin_worker(p, tid);

    uint64_t seen_gen = 0;
    for (;;) {
        pthread_mutex_lock(&p->mu);
        while (!p->stop && p->generation == seen_gen) {
            pthread_cond_wait(&p->cv_work, &p->mu);
        }
        if (p->stop) {
            pthread_mutex_unlock(&p->mu);
            break;
        }
        seen_gen = p->generation;
        pthread_mutex_unlock(&p->mu);

        for (;;) {
            int idx = atomic_fetch_add_explicit(&p->next_idx, 1, memory_order_relaxed);
            if (idx >= p->num_tasks) break;
            const io_task_t *t = &p->tasks[idx];
            int rc = p->is_write
                         ? do_pwrite_full(p->fd, t->buf, t->size, t->offset)
                         : do_pread_full(p->fd, t->buf, t->size, t->offset);
            if (rc != 0) {
                int expected = 0;
                atomic_compare_exchange_strong(&p->err_code, &expected, rc);
            }
        }

        pthread_mutex_lock(&p->mu);
        p->active_workers--;
        if (p->active_workers == 0) {
            pthread_cond_signal(&p->cv_done);
        }
        pthread_mutex_unlock(&p->mu);
    }
    return NULL;
}

void *io_pool_create(const char *path, uint64_t total_bytes, int num_threads,
                     int pin_start_cpu, int pin_num_cpus, int use_odirect) {
    if (num_threads < 1) num_threads = 1;
    if (num_threads > MAX_WORKERS) num_threads = MAX_WORKERS;

    int flags = O_RDWR | O_CREAT;
#ifdef O_DIRECT
    if (use_odirect) flags |= O_DIRECT;
#endif
    int fd = open(path, flags, 0600);
    if (fd < 0) {
        fprintf(stderr, "[odirect_io] open(%s, odirect=%d) failed: %s\n",
                path, use_odirect, strerror(errno));
        return NULL;
    }

    if (total_bytes > 0) {
        if (fallocate(fd, 0, 0, (off_t)total_bytes) != 0) {
            if (ftruncate(fd, (off_t)total_bytes) != 0) {
                fprintf(stderr, "[odirect_io] ftruncate(%llu) failed: %s\n",
                        (unsigned long long)total_bytes, strerror(errno));
                close(fd);
                return NULL;
            }
        }
    }

    io_pool_t *p = (io_pool_t *)calloc(1, sizeof(io_pool_t));
    if (!p) {
        close(fd);
        return NULL;
    }
    p->fd = fd;
    p->path = strdup(path);
    p->num_threads = num_threads;
    p->pin_numa_start_cpu = pin_start_cpu;
    p->pin_numa_num_cpus = pin_num_cpus;
    p->use_odirect = use_odirect;

    pthread_mutex_init(&p->mu, NULL);
    pthread_mutex_init(&p->batch_mu, NULL);
    pthread_cond_init(&p->cv_work, NULL);
    pthread_cond_init(&p->cv_done, NULL);

    for (int i = 0; i < num_threads; i++) {
        worker_init_t *wi = (worker_init_t *)malloc(sizeof(worker_init_t));
        wi->pool = p;
        wi->tid = i;
        if (pthread_create(&p->threads[i], NULL, worker_main, wi) != 0) {
            free(wi);
            p->num_threads = i;
            break;
        }
    }
    return (void *)p;
}

static int io_pool_exec_batch(void *handle, const uint64_t *offsets,
                              void *const *bufs, const uint64_t *sizes,
                              int count, int is_write, int do_fdatasync,
                              double *out_elapsed_sec) {
    io_pool_t *p = (io_pool_t *)handle;
    if (!p || count <= 0) {
        if (out_elapsed_sec) *out_elapsed_sec = 0.0;
        return 0;
    }

    /* Split any single large extent > 4 MiB across worker threads for peak NVMe BW */
    int total_tasks = 0;
    for (int i = 0; i < count; i++) {
        uint64_t sz = sizes[i];
        if (sz == 0) continue;
        if (sz > SUB_STRIPE_BYTES && p->num_threads > 1) {
            total_tasks += (int)((sz + SUB_STRIPE_BYTES - 1) / SUB_STRIPE_BYTES);
        } else {
            total_tasks += 1;
        }
    }
    if (total_tasks == 0) {
        if (out_elapsed_sec) *out_elapsed_sec = 0.0;
        return 0;
    }

    io_task_t stack_tasks[256];
    io_task_t *tasks = (total_tasks <= 256)
                           ? stack_tasks
                           : (io_task_t *)malloc((size_t)total_tasks * sizeof(io_task_t));
    if (!tasks) return ENOMEM;

    int k = 0;
    for (int i = 0; i < count; i++) {
        uint64_t sz = sizes[i];
        if (sz == 0) continue;
        uint64_t off = offsets[i];
        uint8_t *buf = (uint8_t *)bufs[i];
        if (sz > SUB_STRIPE_BYTES && p->num_threads > 1) {
            uint64_t pos = 0;
            while (pos < sz) {
                uint64_t chunk = (sz - pos > SUB_STRIPE_BYTES) ? SUB_STRIPE_BYTES : (sz - pos);
                tasks[k].offset = off + pos;
                tasks[k].buf = buf + pos;
                tasks[k].size = chunk;
                k++;
                pos += chunk;
            }
        } else {
            tasks[k].offset = off;
            tasks[k].buf = buf;
            tasks[k].size = sz;
            k++;
        }
    }

    pthread_mutex_lock(&p->batch_mu);
    double t0 = now_sec();

    int rc = 0;
    if (k == 1) {
        rc = is_write
                 ? do_pwrite_full(p->fd, tasks[0].buf, tasks[0].size, tasks[0].offset)
                 : do_pread_full(p->fd, tasks[0].buf, tasks[0].size, tasks[0].offset);
    } else {
        pthread_mutex_lock(&p->mu);
        p->tasks = tasks;
        p->num_tasks = k;
        p->is_write = is_write;
        atomic_store(&p->next_idx, 0);
        atomic_store(&p->err_code, 0);
        p->active_workers = p->num_threads;
        p->generation++;
        pthread_cond_broadcast(&p->cv_work);
        while (p->active_workers > 0) {
            pthread_cond_wait(&p->cv_done, &p->mu);
        }
        pthread_mutex_unlock(&p->mu);
        rc = atomic_load(&p->err_code);
    }

    if (rc == 0 && is_write && do_fdatasync) {
        if (fdatasync(p->fd) != 0) rc = errno;
    }

    double elapsed = now_sec() - t0;
    pthread_mutex_unlock(&p->batch_mu);

    if (tasks != stack_tasks) free(tasks);
    if (out_elapsed_sec) *out_elapsed_sec = elapsed;
    return rc;
}

int io_pool_pread_batch(void *handle, const uint64_t *offsets,
                        void *const *bufs, const uint64_t *sizes,
                        int count, double *out_elapsed_sec) {
    return io_pool_exec_batch(handle, offsets, bufs, sizes, count, 0, 0, out_elapsed_sec);
}

int io_pool_pwrite_batch(void *handle, const uint64_t *offsets,
                         void *const *bufs, const uint64_t *sizes,
                         int count, int do_fdatasync, double *out_elapsed_sec) {
    return io_pool_exec_batch(handle, offsets, bufs, sizes, count, 1, do_fdatasync, out_elapsed_sec);
}

void io_pool_destroy(void *handle, int unlink_file) {
    io_pool_t *p = (io_pool_t *)handle;
    if (!p) return;

    pthread_mutex_lock(&p->mu);
    p->stop = 1;
    pthread_cond_broadcast(&p->cv_work);
    pthread_mutex_unlock(&p->mu);

    for (int i = 0; i < p->num_threads; i++) {
        pthread_join(p->threads[i], NULL);
    }
    if (p->fd >= 0) close(p->fd);
    if (unlink_file && p->path) unlink(p->path);
    free(p->path);
    pthread_mutex_destroy(&p->mu);
    pthread_mutex_destroy(&p->batch_mu);
    pthread_cond_destroy(&p->cv_work);
    pthread_cond_destroy(&p->cv_done);
    free(p);
}
