use std::cell::Cell;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, OnceLock};
use std::thread;
use std::time::{Duration, Instant};

const SPIN_TIMEOUT: Duration = Duration::from_millis(2);
const SPIN_CHECK_MASK: usize = 1023;

#[repr(C, align(64))]
struct CacheAlignedUsize(AtomicUsize);

#[repr(C, align(64))]
struct CacheAlignedU64(AtomicU64);

struct PoolState {
    epoch: CacheAlignedU64,
    done_cnt: CacheAlignedUsize,
    sleeping_cnt: CacheAlignedUsize,
    active_threads: AtomicUsize,
    fn_ptr: AtomicUsize,
    ctx_ptr: AtomicUsize,
    park_mu: Mutex<()>,
    park_cv: Condvar,
    dispatch_mu: Mutex<()>,
}

struct ThreadPool {
    num_threads: usize,
    ordered_cpus: Vec<usize>,
    state: &'static PoolState,
}

thread_local! {
    static IN_POOL: Cell<bool> = const { Cell::new(false) };
}

static GLOBAL_POOL: OnceLock<ThreadPool> = OnceLock::new();

#[cfg(target_os = "linux")]
unsafe extern "C" {
    fn sched_setaffinity(pid: i32, cpusetsize: usize, mask: *const u64) -> i32;
}

#[cfg(target_os = "linux")]
fn pin_current_to_cpu(cpu: usize) {
    if cpu >= 1024 {
        return;
    }
    let mut mask = [0u64; 16];
    mask[cpu / 64] |= 1u64 << (cpu % 64);
    // SAFETY: `mask` is a valid 128-byte Linux `cpu_set_t` bitmap and `pid = 0` targets current thread.
    unsafe {
        let _ = sched_setaffinity(0, std::mem::size_of_val(&mask), mask.as_ptr());
    }
}

#[cfg(not(target_os = "linux"))]
fn pin_current_to_cpu(_cpu: usize) {}

#[cfg(target_os = "linux")]
fn parse_cpu_list(raw: &str) -> Vec<usize> {
    let mut out = Vec::new();
    for part in raw.trim().split(',') {
        let p = part.trim();
        if p.is_empty() {
            continue;
        }
        if let Some((a, b)) = p.split_once('-') {
            if let (Ok(start), Ok(end)) = (a.trim().parse::<usize>(), b.trim().parse::<usize>()) {
                for cpu in start..=end {
                    out.push(cpu);
                }
            }
        } else if let Ok(cpu) = p.parse::<usize>() {
            out.push(cpu);
        }
    }
    out
}

/// Detect all logical CPUs grouped by physical core, returning `(phys_count, ordered_cpus)`.
/// The first `phys_count` entries are CCD-interleaved primary physical cores; any remaining
/// entries are CCD-interleaved SMT siblings so `RAYON_NUM_THREADS > phys_count` pins every
/// worker cleanly while the default stays at `phys_count`.
#[cfg(target_os = "linux")]
fn detect_ordered_cpus() -> (usize, Vec<usize>) {
    use std::collections::{BTreeMap, BTreeSet};
    use std::fs;

    let mut present: Vec<usize> = fs::read_to_string("/sys/devices/system/cpu/present")
        .map(|s| parse_cpu_list(&s))
        .unwrap_or_default();
    if present.is_empty() {
        let n = thread::available_parallelism()
            .map(|x| x.get())
            .unwrap_or(1);
        return (n, (0..n).collect());
    }
    present.sort_unstable();
    present.dedup();

    let mut seen_cores = BTreeSet::new();
    let mut primary_clusters: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    let mut sibling_clusters: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for cpu in present {
        let sib_path = format!("/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list");
        let core_rep = fs::read_to_string(&sib_path)
            .ok()
            .and_then(|s| parse_cpu_list(&s).into_iter().min())
            .unwrap_or(cpu);
        let l3_path = format!("/sys/devices/system/cpu/cpu{cpu}/cache/index3/shared_cpu_list");
        let cluster_id = fs::read_to_string(&l3_path)
            .ok()
            .and_then(|s| parse_cpu_list(&s).into_iter().min())
            .unwrap_or(0);
        if seen_cores.insert(core_rep) {
            primary_clusters.entry(cluster_id).or_default().push(cpu);
        } else {
            sibling_clusters.entry(cluster_id).or_default().push(cpu);
        }
    }

    let interleave = |clusters: BTreeMap<usize, Vec<usize>>| -> Vec<usize> {
        let groups: Vec<Vec<usize>> = clusters.into_values().collect();
        let max_len = groups.iter().map(Vec::len).max().unwrap_or(0);
        let mut out = Vec::new();
        for i in 0..max_len {
            for g in &groups {
                if let Some(&cpu) = g.get(i) {
                    out.push(cpu);
                }
            }
        }
        out
    };

    let primary = interleave(primary_clusters);
    if primary.is_empty() {
        return (1, vec![0]);
    }
    let phys_count = primary.len();
    let siblings = interleave(sibling_clusters);
    let mut ordered = Vec::with_capacity(primary.len() + siblings.len());
    ordered.extend(primary);
    ordered.extend(siblings);
    (phys_count, ordered)
}

#[cfg(not(target_os = "linux"))]
fn detect_ordered_cpus() -> (usize, Vec<usize>) {
    let n = thread::available_parallelism()
        .map(|x| x.get())
        .unwrap_or(1);
    (n, (0..n).collect())
}

fn resolve_num_threads(phys_count: usize) -> usize {
    std::env::var("RAYON_NUM_THREADS")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .filter(|&n| n > 0)
        .unwrap_or(phys_count)
        .max(1)
}

unsafe fn invoke_job(fn_ptr: usize, ctx_ptr: usize, tid: usize, active: usize) {
    if fn_ptr == 0 {
        return;
    }
    // SAFETY: Caller guarantees `fn_ptr` is `trampoline::<F>` and `ctx_ptr` points to a live `&F`
    // until `done_cnt` reaches `num_threads - 1`.
    let func: unsafe fn(*const (), usize, usize) = unsafe { std::mem::transmute(fn_ptr) };
    unsafe { func(ctx_ptr as *const (), tid, active) };
}

struct DoneGuard(&'static CacheAlignedUsize);

impl Drop for DoneGuard {
    fn drop(&mut self) {
        self.0.0.fetch_add(1, Ordering::AcqRel);
    }
}

fn worker_loop(tid: usize, state: &'static PoolState, cpu: Option<usize>) {
    if let Some(c) = cpu {
        pin_current_to_cpu(c);
    }
    IN_POOL.set(true);
    let mut local_epoch = 0u64;
    loop {
        let mut spins = 0usize;
        let mut start: Option<Instant> = None;
        let new_epoch = loop {
            let e = state.epoch.0.load(Ordering::Acquire);
            if e != local_epoch {
                break e;
            }
            std::hint::spin_loop();
            spins = spins.wrapping_add(1);
            if (spins & SPIN_CHECK_MASK) == 0 {
                let s = *start.get_or_insert_with(Instant::now);
                if s.elapsed() >= SPIN_TIMEOUT {
                    let mut guard = state.park_mu.lock().unwrap_or_else(|err| err.into_inner());
                    state.sleeping_cnt.0.fetch_add(1, Ordering::SeqCst);
                    loop {
                        let cur = state.epoch.0.load(Ordering::SeqCst);
                        if cur != local_epoch {
                            state.sleeping_cnt.0.fetch_sub(1, Ordering::SeqCst);
                            drop(guard);
                            start = None;
                            break;
                        }
                        guard = state
                            .park_cv
                            .wait(guard)
                            .unwrap_or_else(|err| err.into_inner());
                    }
                }
            }
        };
        local_epoch = new_epoch;
        let _done = DoneGuard(&state.done_cnt);
        let active = state.active_threads.load(Ordering::Acquire);
        if tid < active {
            let fn_ptr = state.fn_ptr.load(Ordering::Acquire);
            let ctx_ptr = state.ctx_ptr.load(Ordering::Acquire);
            unsafe { invoke_job(fn_ptr, ctx_ptr, tid, active) };
        }
    }
}

fn get_pool() -> &'static ThreadPool {
    GLOBAL_POOL.get_or_init(|| {
        let (phys_count, ordered_cpus) = detect_ordered_cpus();
        let num_threads = resolve_num_threads(phys_count);
        let state: &'static PoolState = Box::leak(Box::new(PoolState {
            epoch: CacheAlignedU64(AtomicU64::new(0)),
            done_cnt: CacheAlignedUsize(AtomicUsize::new(0)),
            sleeping_cnt: CacheAlignedUsize(AtomicUsize::new(0)),
            active_threads: AtomicUsize::new(0),
            fn_ptr: AtomicUsize::new(0),
            ctx_ptr: AtomicUsize::new(0),
            park_mu: Mutex::new(()),
            park_cv: Condvar::new(),
            dispatch_mu: Mutex::new(()),
        }));
        for tid in 1..num_threads {
            let cpu = ordered_cpus.get(tid).copied();
            thread::Builder::new()
                .name(format!("droska-w{tid}"))
                .spawn(move || worker_loop(tid, state, cpu))
                .expect("failed to spawn droska-infer worker thread");
        }
        ThreadPool {
            num_threads,
            ordered_cpus,
            state,
        }
    })
}

/// Number of threads configured in the global inference pool.
#[inline]
pub fn num_threads() -> usize {
    get_pool().num_threads
}

/// Pin the calling thread (scheduler / main thread) to logical core 0 of the pool topology.
pub fn pin_current_to_core0() {
    let pool = get_pool();
    if let Some(&cpu0) = pool.ordered_cpus.first() {
        pin_current_to_cpu(cpu0);
    }
}

unsafe fn trampoline<F: Fn(usize, usize) + Sync>(ctx: *const (), tid: usize, active: usize) {
    // SAFETY: Caller keeps the `F` reference alive until every worker finishes.
    unsafe { (*(ctx as *const F))(tid, active) };
}

fn dispatch_static<F: Fn(usize, usize) + Sync>(active: usize, f: &F) {
    let pool = get_pool();
    let workers = pool.num_threads - 1;
    let state = pool.state;
    let _dispatch_guard = state
        .dispatch_mu
        .lock()
        .unwrap_or_else(|err| err.into_inner());

    state.active_threads.store(active, Ordering::Release);
    state
        .fn_ptr
        .store(trampoline::<F> as *const () as usize, Ordering::Release);
    state
        .ctx_ptr
        .store(f as *const F as usize, Ordering::Release);
    state.done_cnt.0.store(0, Ordering::Release);
    state.epoch.0.fetch_add(1, Ordering::SeqCst);

    if state.sleeping_cnt.0.load(Ordering::SeqCst) > 0 {
        let _guard = state.park_mu.lock().unwrap_or_else(|err| err.into_inner());
        state.park_cv.notify_all();
    }

    IN_POOL.set(true);
    let _reset = ResetInPool;
    f(0, active);
    drop(_reset);

    while state.done_cnt.0.load(Ordering::Acquire) < workers {
        std::hint::spin_loop();
    }
}

struct ResetInPool;

impl Drop for ResetInPool {
    fn drop(&mut self) {
        IN_POOL.set(false);
    }
}

/// Run `f(tid, active)` across `active = n_items.min(num_threads())` pinned threads.
pub fn parallel_for_static<F: Fn(usize, usize) + Sync>(n_items: usize, f: F) {
    if n_items == 0 {
        return;
    }
    let nt = num_threads();
    if n_items == 1 || nt == 1 || IN_POOL.get() {
        f(0, 1);
        return;
    }
    let active = n_items.min(nt);
    dispatch_static(active, &f);
}

/// Dynamically load-balance `0..total_tiles` across pinned threads using one atomic counter.
pub fn parallel_for_dynamic<F: Fn(usize) + Sync>(total_tiles: usize, f: F) {
    if total_tiles == 0 {
        return;
    }
    let nt = num_threads();
    if total_tiles == 1 || nt == 1 || IN_POOL.get() {
        for i in 0..total_tiles {
            f(i);
        }
        return;
    }
    let next = CacheAlignedUsize(AtomicUsize::new(0));
    let active = total_tiles.min(nt);
    let runner = |_tid: usize, _active: usize| loop {
        let idx = next.0.fetch_add(1, Ordering::Relaxed);
        if idx >= total_tiles {
            break;
        }
        f(idx);
    };
    dispatch_static(active, &runner);
}

/// Split `slice` into `chunk_len` mutable chunks and process them dynamically across pinned threads.
pub fn par_chunks_mut<T: Send>(
    slice: &mut [T],
    chunk_len: usize,
    f: impl Fn(usize, &mut [T]) + Sync,
) {
    if slice.is_empty() {
        return;
    }
    let total = slice.len();
    let n_chunks = total.div_ceil(chunk_len);
    if n_chunks <= 1 || num_threads() == 1 || IN_POOL.get() {
        for (ci, chunk) in slice.chunks_mut(chunk_len).enumerate() {
            f(ci, chunk);
        }
        return;
    }
    let base = slice.as_mut_ptr() as usize;
    parallel_for_dynamic(n_chunks, |ci| {
        let start = ci * chunk_len;
        let len = (total - start).min(chunk_len);
        // SAFETY: Disjoint `[start..start + len)` slices; `parallel_for_dynamic` joins all workers.
        let chunk = unsafe { std::slice::from_raw_parts_mut((base as *mut T).add(start), len) };
        f(ci, chunk);
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    #[test]
    fn static_dynamic_and_chunks_cover_every_element() {
        let mut hits = vec![0usize; 257];
        par_chunks_mut(&mut hits, 17, |_ci, chunk| {
            for v in chunk.iter_mut() {
                *v += 1;
            }
        });
        assert!(hits.iter().all(|&v| v == 1));

        let sum = AtomicUsize::new(0);
        parallel_for_dynamic(100, |i| {
            sum.fetch_add(i + 1, Ordering::Relaxed);
        });
        assert_eq!(sum.load(Ordering::Relaxed), 5050);

        let tid_sum = AtomicUsize::new(0);
        let active_seen = AtomicUsize::new(0);
        parallel_for_static(4, |tid, active| {
            tid_sum.fetch_add(tid + 1, Ordering::Relaxed);
            active_seen.store(active, Ordering::Relaxed);
            // Nested call must run sequentially without deadlocking on `dispatch_mu`.
            let inner = AtomicUsize::new(0);
            parallel_for_dynamic(3, |k| {
                inner.fetch_add(k + 1, Ordering::Relaxed);
            });
            assert_eq!(inner.load(Ordering::Relaxed), 6);
        });
        let a = active_seen.load(Ordering::Relaxed);
        assert!((1..=4).contains(&a));
        assert_eq!(tid_sum.load(Ordering::Relaxed), a * (a + 1) / 2);
    }

    #[test]
    fn concurrent_callers_serialize_safely() {
        let handles: Vec<_> = (0..4)
            .map(|t| {
                thread::spawn(move || {
                    for iter in 0..10 {
                        let mut data = vec![0usize; 64];
                        let val = t * 100 + iter + 1;
                        par_chunks_mut(&mut data, 8, |_ci, chunk| {
                            for v in chunk.iter_mut() {
                                *v = val;
                            }
                        });
                        assert!(data.iter().all(|&v| v == val));
                    }
                })
            })
            .collect();
        for h in handles {
            h.join().unwrap();
        }
    }
}
