# Locks and their order

What each lock guards and which may be held while another is taken. Written from the source on 2026-12-07. **Nothing enforces it**: no test or
tool checks the order, so a change that takes a lock inside another one has to be checked against this page by hand, and this page updated.

## Plugin (src/)

One rule covers it: **`state_t::mu` is the only lock under which another lock is taken.** Nothing takes `mu` while holding any other lock.

```
state_t::mu
  -> rq_mu, wmu, step_mu, pf_mu, fds_buf_mu
  -> the read-failure registry's lock, the sampling log's lock
```

| Lock | Where | Guards | Taken while holding `mu` |
|---|---|---|---|
| `mu` | state_t | the expert table, LRU lists, byte counts, budget, tensor registration, the profile counts | (outermost) |
| `rq_mu` | state_t | the background read queue and the queue's stop flag | yes: queueing reads and page releases |
| `wmu` | state_t | the parallel-read workers' task, generation and busy count | yes: `run_parallel` from `preload` and `prepare_group` |
| `fds_buf_mu` | state_t | the buffered file handles opened on demand | yes |
| `step_mu` | state_t | the per-step routing records | yes: the stats snapshot |
| `pf_mu` | state_t | what the read-ahead thread is planned from | yes: `forget_range` |
| registry lock | mc_readfail.h | the failed read ranges | yes |
| sampling lock | mc_e1_sample.h | the sampling log | yes: the stats snapshot |
| `g_bufs_mu` | mc_buffer.inl | the list of our buffers | no |
| `cmu` | one per buffer | which chunks of that buffer are committed | no |
| `rmu` | `gpu_cache_ensure` | its address-range table (released before `mu` is taken) | no |
| long-prompt report lock | mc_backend.inl | the memory and timing figures of the long-prompt blocks | no |
| `exec_pool_t::m` | mc_pool.inl | parking and waking the compute workers | no |

Rules that follow from holding `mu` across work done elsewhere:

- **Work given to `run_parallel` must never take `mu`.** The caller may hold it while it waits for the workers (`read_job` and the pack reads take only
  `fds_buf_mu` and the registry lock).
- A background reader takes `mu` only to clear an expert's `loading` flag. Code that waits for that flag while holding `mu` must wait on `load_cv`
  (which releases `mu`), never spin or sleep.
- The read-ahead thread takes no lock, which is why `forget_range` may join it under `mu`. Give it a lock and that join can deadlock.
- The reader, rebalance and peer threads are joined only after `mu` and `rq_mu` are released (`stop_threads`, `peers_stop`).
- The crash handler and the exit-without-threads path only try `mu` (`try_lock`): the thread that failed may hold it.

## Control page (bin/moe_cache_ui.py)

| Order | Locks |
|---|---|
| `Handler.start_lock` then `Handler.extra_lock` | `start_lock` makes the checks and the reservation of a further server one step; it is not held while the server starts |

Taken alone: `Handler.fails_lock` (wrong-token times), `Runner.lock` (one start of a server at a time; held while the launcher process is spawned,
at most 30 s), `AuditJob.lock`, the server object's `group_lock`, and one lock per saved conversation (`_chat_lock`).

## Other Python parts

| Order | Locks | Where |
|---|---|---|
| `_UMASK_LOCK` then `_PLAN_LOCK` | a quiet plan on Linux holds the umask lock while it plans; the planner module is loaded once under the other | bin/moe_cache.py |
| `Pool.lock` then `Backend.count` or `Backend.lock` | a model switch holds the pool lock while it drains the old server and starts the new one | bin/moe_cache_on_demand.py |

Taken alone: `Downloads.lock`, `Job.lock` (bin/moe_cache_download.py) and the monitor's lock (bin/moe_cache_monitor.py).
