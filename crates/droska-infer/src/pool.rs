use std::cell::Cell;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering, fence};
use std::sync::{Condvar, Mutex, OnceLock};
use std::thread;
use std::time::{Duration, Instant};

const SPIN_TIMEOUT: Duration = Duration::from_millis(2);
const SPIN_CHECK_MASK: usize = 1023;

#[repr(C, align(64))]
struct CacheAlignedUsize(AtomicUsize);

#[repr(C, align(64))]
struct CacheAlignedMutex<T>(Mutex<T>);

#[repr(C, align(64))]
struct DispatchJob {
    active_threads: AtomicUsize,
    fn_ptr: AtomicUsize,
    ctx_ptr: AtomicUsize,
    epoch: AtomicU64,
}

#[repr(C, align(64))]
struct WorkerWake {
    start_epoch: AtomicU64,
    sleeping: AtomicBool,
    park_mu: Mutex<()>,
    park_cv: Condvar,
}

impl WorkerWake {
    fn new() -> Self {
        Self {
            start_epoch: AtomicU64::new(0),
            sleeping: AtomicBool::new(false),
            park_mu: Mutex::new(()),
            park_cv: Condvar::new(),
        }
    }
}

#[repr(C, align(64))]
struct WorkerDone {
    done_epoch: AtomicU64,
}

impl WorkerDone {
    fn new() -> Self {
        Self {
            done_epoch: AtomicU64::new(0),
        }
    }
}

struct PoolState {
    job: DispatchJob,
    dispatch_mu: CacheAlignedMutex<()>,
    worker_wakes: Box<[WorkerWake]>,
    worker_dones: Box<[WorkerDone]>,
}

struct ThreadPool {
    num_threads: usize,
    /// Number of pool threads (`tid = 0..ccd0_count`) pinned to the first (largest-L3) CCD.
    ccd0_count: usize,
    /// Whether CCD0's L3 is strictly larger than the next cluster's (e.g. 7950X3D 96 vs 32 MiB).
    ccd0_vcache: bool,
    ccd0_l3_bytes: usize,
    ccd1_l3_bytes: usize,
    ordered_cpus: Vec<usize>,
    state: &'static PoolState,
}

/// Detected CPU topology: contiguous L3-cluster ordering of logical CPUs.
struct CpuTopology {
    phys_count: usize,
    ccd0_count: usize,
    ccd0_vcache: bool,
    ccd0_l3_bytes: usize,
    ccd1_l3_bytes: usize,
    ordered: Vec<usize>,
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

#[cfg(any(target_os = "linux", test))]
fn parse_cache_size_kb(raw: &str) -> usize {
    let s = raw.trim();
    if let Some(n) = s.strip_suffix('K').or_else(|| s.strip_suffix('k')) {
        n.trim().parse().unwrap_or(0)
    } else if let Some(n) = s.strip_suffix('M').or_else(|| s.strip_suffix('m')) {
        n.trim().parse::<usize>().unwrap_or(0).saturating_mul(1024)
    } else if let Some(n) = s.strip_suffix('G').or_else(|| s.strip_suffix('g')) {
        n.trim()
            .parse::<usize>()
            .unwrap_or(0)
            .saturating_mul(1024 * 1024)
    } else {
        s.parse::<usize>().unwrap_or(0) / 1024
    }
}

/// Group CPUs by physical core and L3 cache cluster. Primary physical cores are ordered
/// contiguously by L3 cluster with largest L3 cache first (breaking ties by ascending `cluster_id`),
/// so on asymmetric X3D CPUs (e.g. 7950X3D) CCD0's 96 MiB 3D V-Cache cores come first (`0..7`),
/// followed by CCD1 (`8..15`), then SMT siblings in the same cluster order.
#[cfg(any(target_os = "linux", test))]
fn order_cpus_by_l3_clusters(entries: &[(usize, usize, usize, usize)]) -> CpuTopology {
    use std::cmp::Reverse;
    use std::collections::{BTreeMap, BTreeSet};

    let mut seen_cores = BTreeSet::new();
    let mut primary_clusters: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    let mut sibling_clusters: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    let mut cluster_l3_kb: BTreeMap<usize, usize> = BTreeMap::new();

    for &(cpu, core_rep, cluster_id, l3_kb) in entries {
        cluster_l3_kb
            .entry(cluster_id)
            .and_modify(|cur| *cur = (*cur).max(l3_kb))
            .or_insert(l3_kb);
        if seen_cores.insert(core_rep) {
            primary_clusters.entry(cluster_id).or_default().push(cpu);
        } else {
            sibling_clusters.entry(cluster_id).or_default().push(cpu);
        }
    }

    let mut cluster_order: Vec<(usize, usize)> = cluster_l3_kb.into_iter().collect();
    cluster_order.sort_unstable_by_key(|&(cluster_id, l3_kb)| (Reverse(l3_kb), cluster_id));
    let ccd0_vcache = cluster_order.len() >= 2 && cluster_order[0].1 > cluster_order[1].1;
    let ccd0_l3_bytes = cluster_order
        .first()
        .map_or(0, |&(_, kb)| kb.saturating_mul(1024));
    let ccd1_l3_bytes = cluster_order
        .get(1)
        .map_or(0, |&(_, kb)| kb.saturating_mul(1024));

    let mut primary = Vec::new();
    let mut siblings = Vec::new();
    let mut ccd0_count = 0usize;
    for (cluster_id, _) in cluster_order {
        if let Some(cpus) = primary_clusters.remove(&cluster_id) {
            if ccd0_count == 0 {
                ccd0_count = cpus.len();
            }
            primary.extend(cpus);
        }
        if let Some(cpus) = sibling_clusters.remove(&cluster_id) {
            siblings.extend(cpus);
        }
    }

    if primary.is_empty() {
        return CpuTopology {
            phys_count: 1,
            ccd0_count: 1,
            ccd0_vcache: false,
            ccd0_l3_bytes: 0,
            ccd1_l3_bytes: 0,
            ordered: vec![0],
        };
    }
    let phys_count = primary.len();
    let mut ordered = Vec::with_capacity(primary.len() + siblings.len());
    ordered.extend(primary);
    ordered.extend(siblings);
    CpuTopology {
        phys_count,
        ccd0_count,
        ccd0_vcache,
        ccd0_l3_bytes,
        ccd1_l3_bytes,
        ordered,
    }
}

/// Detect all logical CPUs grouped by physical core and L3 cache cluster. The first `phys_count`
/// entries are contiguous L3-cluster primary physical cores (largest L3 first, e.g. CCD0 3D V-Cache
/// `0..7` then CCD1 `8..15`); any remaining entries are SMT siblings in the same cluster order.
#[cfg(target_os = "linux")]
fn detect_ordered_cpus() -> CpuTopology {
    use std::fs;

    let mut present: Vec<usize> = fs::read_to_string("/sys/devices/system/cpu/present")
        .map(|s| parse_cpu_list(&s))
        .unwrap_or_default();
    if present.is_empty() {
        let n = thread::available_parallelism()
            .map(|x| x.get())
            .unwrap_or(1);
        return CpuTopology {
            phys_count: n,
            ccd0_count: n,
            ccd0_vcache: false,
            ccd0_l3_bytes: 0,
            ccd1_l3_bytes: 0,
            ordered: (0..n).collect(),
        };
    }
    present.sort_unstable();
    present.dedup();

    let entries: Vec<(usize, usize, usize, usize)> = present
        .into_iter()
        .map(|cpu| {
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
            let l3_size_path = format!("/sys/devices/system/cpu/cpu{cpu}/cache/index3/size");
            let l3_kb = fs::read_to_string(&l3_size_path)
                .ok()
                .map(|s| parse_cache_size_kb(&s))
                .unwrap_or(0);
            (cpu, core_rep, cluster_id, l3_kb)
        })
        .collect();

    order_cpus_by_l3_clusters(&entries)
}

#[cfg(not(target_os = "linux"))]
fn detect_ordered_cpus() -> CpuTopology {
    let n = thread::available_parallelism()
        .map(|x| x.get())
        .unwrap_or(1);
    CpuTopology {
        phys_count: n,
        ccd0_count: n,
        ccd0_vcache: false,
        ccd0_l3_bytes: 0,
        ccd1_l3_bytes: 0,
        ordered: (0..n).collect(),
    }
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
    // SAFETY: Caller guarantees `fn_ptr` is `trampoline::<F>` and `ctx_ptr` points to a live `&F`
    // until every active worker publishes `done_epoch == epoch`.
    let func: unsafe fn(*const (), usize, usize) = unsafe { std::mem::transmute(fn_ptr) };
    unsafe { func(ctx_ptr as *const (), tid, active) };
}

struct DoneGuard {
    done: &'static WorkerDone,
    epoch: u64,
}

impl Drop for DoneGuard {
    fn drop(&mut self) {
        self.done.done_epoch.store(self.epoch, Ordering::Release);
    }
}

struct JoinGuard<'a> {
    worker_dones: &'a [WorkerDone],
    epoch: u64,
}

impl Drop for JoinGuard<'_> {
    fn drop(&mut self) {
        for done in self.worker_dones {
            while done.done_epoch.load(Ordering::Acquire) != self.epoch {
                std::hint::spin_loop();
            }
        }
        IN_POOL.set(false);
    }
}

fn worker_loop(tid: usize, state: &'static PoolState, cpu: Option<usize>) {
    if let Some(c) = cpu {
        pin_current_to_cpu(c);
    }
    IN_POOL.set(true);
    let wake = &state.worker_wakes[tid - 1];
    let done = &state.worker_dones[tid - 1];
    let mut local_epoch = 0u64;
    loop {
        let mut spins = 0usize;
        let mut start: Option<Instant> = None;
        let new_epoch = loop {
            let e = wake.start_epoch.load(Ordering::Acquire);
            if e != local_epoch {
                break e;
            }
            std::hint::spin_loop();
            spins = spins.wrapping_add(1);
            if (spins & SPIN_CHECK_MASK) == 0 {
                let s = *start.get_or_insert_with(Instant::now);
                if s.elapsed() >= SPIN_TIMEOUT {
                    let mut guard = wake.park_mu.lock().unwrap_or_else(|err| err.into_inner());
                    wake.sleeping.store(true, Ordering::Relaxed);
                    fence(Ordering::SeqCst);
                    let e = loop {
                        let cur = wake.start_epoch.load(Ordering::Acquire);
                        if cur != local_epoch {
                            break cur;
                        }
                        guard = wake
                            .park_cv
                            .wait(guard)
                            .unwrap_or_else(|err| err.into_inner());
                    };
                    wake.sleeping.store(false, Ordering::Relaxed);
                    drop(guard);
                    break e;
                }
            }
        };
        local_epoch = new_epoch;
        let _done = DoneGuard {
            done,
            epoch: new_epoch,
        };
        let active = state.job.active_threads.load(Ordering::Relaxed);
        debug_assert!(tid < active);
        let fn_ptr = state.job.fn_ptr.load(Ordering::Relaxed);
        let ctx_ptr = state.job.ctx_ptr.load(Ordering::Relaxed);
        unsafe { invoke_job(fn_ptr, ctx_ptr, tid, active) };
    }
}

impl ThreadPool {
    fn new(
        num_threads: usize,
        ordered_cpus: Vec<usize>,
        ccd0_count: usize,
        ccd0_vcache: bool,
        ccd0_l3_bytes: usize,
        ccd1_l3_bytes: usize,
    ) -> Self {
        let num_workers = num_threads.saturating_sub(1);
        let worker_wakes: Box<[WorkerWake]> = (0..num_workers)
            .map(|_| WorkerWake::new())
            .collect::<Vec<_>>()
            .into_boxed_slice();
        let worker_dones: Box<[WorkerDone]> = (0..num_workers)
            .map(|_| WorkerDone::new())
            .collect::<Vec<_>>()
            .into_boxed_slice();
        let state: &'static PoolState = Box::leak(Box::new(PoolState {
            job: DispatchJob {
                active_threads: AtomicUsize::new(0),
                fn_ptr: AtomicUsize::new(0),
                ctx_ptr: AtomicUsize::new(0),
                epoch: AtomicU64::new(0),
            },
            dispatch_mu: CacheAlignedMutex(Mutex::new(())),
            worker_wakes,
            worker_dones,
        }));
        for tid in 1..num_threads {
            let cpu = ordered_cpus.get(tid).copied();
            thread::Builder::new()
                .name(format!("droska-w{tid}"))
                .spawn(move || worker_loop(tid, state, cpu))
                .expect("failed to spawn droska-infer worker thread");
        }
        Self {
            num_threads,
            ccd0_count: ccd0_count.clamp(1, num_threads),
            ccd0_vcache,
            ccd0_l3_bytes,
            ccd1_l3_bytes,
            ordered_cpus,
            state,
        }
    }
}

fn get_pool() -> &'static ThreadPool {
    GLOBAL_POOL.get_or_init(|| {
        let topo = detect_ordered_cpus();
        let num_threads = resolve_num_threads(topo.phys_count);
        ThreadPool::new(
            num_threads,
            topo.ordered,
            topo.ccd0_count,
            topo.ccd0_vcache,
            topo.ccd0_l3_bytes,
            topo.ccd1_l3_bytes,
        )
    })
}

/// Number of threads configured in the global inference pool.
#[inline]
pub fn num_threads() -> usize {
    get_pool().num_threads
}

/// Whether the pool spans an asymmetric V-Cache CCD0 (larger L3) plus at least one other CCD,
/// so static CCD0/CCD1 state affinity via [`parallel_for_ccd_affine`] is worthwhile.
#[inline]
pub fn vcache_ccd0() -> bool {
    let pool = get_pool();
    pool.ccd0_vcache && pool.ccd0_count < pool.num_threads
}

/// Detected L3 cache size in bytes for the largest-L3 (CCD0) cluster, or `0` if unavailable.
#[inline]
pub(crate) fn ccd0_l3_bytes() -> usize {
    get_pool().ccd0_l3_bytes
}

/// Detected L3 cache size in bytes for the secondary (CCD1) cluster, or `0` if unavailable.
#[inline]
pub(crate) fn ccd1_l3_bytes() -> usize {
    get_pool().ccd1_l3_bytes
}

/// Pin the calling thread (scheduler / main thread) to logical core 0 of the pool topology.
pub fn pin_current_to_core0() {
    let pool = get_pool();
    if let Some(&cpu0) = pool.ordered_cpus.first() {
        pin_current_to_cpu(cpu0);
    }
}

unsafe fn trampoline<F: Fn(usize, usize) + Sync>(ctx: *const (), tid: usize, active: usize) {
    // SAFETY: Caller keeps the `F` reference alive until every active worker finishes.
    unsafe { (*(ctx as *const F))(tid, active) };
}

fn dispatch_static<F: Fn(usize, usize) + Sync>(pool: &ThreadPool, active: usize, f: &F) {
    debug_assert!(active >= 2 && active <= pool.num_threads);
    let active_workers = active - 1;
    let state = pool.state;
    let _dispatch_guard = state
        .dispatch_mu
        .0
        .lock()
        .unwrap_or_else(|err| err.into_inner());

    let epoch = state.job.epoch.load(Ordering::Relaxed) + 1;
    state.job.epoch.store(epoch, Ordering::Relaxed);
    state.job.active_threads.store(active, Ordering::Relaxed);
    state
        .job
        .fn_ptr
        .store(trampoline::<F> as *const () as usize, Ordering::Relaxed);
    state
        .job
        .ctx_ptr
        .store(f as *const F as usize, Ordering::Relaxed);

    let active_wakes = &state.worker_wakes[..active_workers];
    for wake in active_wakes {
        wake.start_epoch.store(epoch, Ordering::Release);
    }
    fence(Ordering::SeqCst);
    for wake in active_wakes {
        if wake.sleeping.load(Ordering::Relaxed) {
            let _guard = wake.park_mu.lock().unwrap_or_else(|err| err.into_inner());
            wake.park_cv.notify_one();
        }
    }

    IN_POOL.set(true);
    let _join = JoinGuard {
        worker_dones: &state.worker_dones[..active_workers],
        epoch,
    };
    f(0, active);
}

fn parallel_for_static_on<F: Fn(usize, usize) + Sync>(pool: &ThreadPool, n_items: usize, f: F) {
    if n_items == 0 {
        return;
    }
    let nt = pool.num_threads;
    if n_items == 1 || nt == 1 || IN_POOL.get() {
        f(0, 1);
        return;
    }
    let active = n_items.min(nt);
    dispatch_static(pool, active, &f);
}

fn parallel_for_dynamic_on<F: Fn(usize) + Sync>(pool: &ThreadPool, total_tiles: usize, f: F) {
    parallel_for_dynamic_ccd(pool, pool.ccd0_count, total_tiles, f);
}

/// Global tile index of the `k`-th tile in a per-CCD queue. Tiles `nt..total` are dealt in rounds of
/// `nt`: the first `c0` of each round belong to CCD0 (`offset = 0, width = c0`), the remaining `c1`
/// to CCD1 (`offset = c0, width = c1`), preserving descending (LPT) order within every CCD queue.
#[inline]
fn ccd_tile_index(k: usize, nt: usize, offset: usize, width: usize) -> usize {
    nt + (k / width) * nt + offset + (k % width)
}

/// Dynamic load balancing with per-CCD cache-line-padded counters: threads `0..ccd0` drain the CCD0
/// queue and threads `ccd0..nt` the CCD1 queue, stealing from the other CCD only once their own
/// queue is exhausted (eliminating cross-CCD `LOCK XADD` line bouncing on the hot path).
fn parallel_for_dynamic_ccd<F: Fn(usize) + Sync>(
    pool: &ThreadPool,
    ccd0: usize,
    total_tiles: usize,
    f: F,
) {
    if total_tiles == 0 {
        return;
    }
    let nt = pool.num_threads;
    if total_tiles == 1 || nt == 1 || IN_POOL.get() {
        for i in 0..total_tiles {
            f(i);
        }
        return;
    }
    if total_tiles <= nt {
        let runner = |tid: usize, _active: usize| f(tid);
        dispatch_static(pool, total_tiles, &runner);
        return;
    }
    let c0 = ccd0.clamp(1, nt);
    let c1 = nt - c0;
    let next0 = CacheAlignedUsize(AtomicUsize::new(0));
    let next1 = CacheAlignedUsize(AtomicUsize::new(0));
    let drain = |ctr: &CacheAlignedUsize, offset: usize, width: usize| loop {
        let k = ctr.0.fetch_add(1, Ordering::Relaxed);
        let idx = ccd_tile_index(k, nt, offset, width);
        if idx >= total_tiles {
            break;
        }
        f(idx);
    };
    let runner = |tid: usize, _active: usize| {
        f(tid);
        if tid < c0 {
            drain(&next0, 0, c0);
            if c1 > 0 {
                drain(&next1, c0, c1);
            }
        } else {
            drain(&next1, c0, c1);
            drain(&next0, 0, c0);
        }
    };
    dispatch_static(pool, nt, &runner);
}

/// Static CCD affinity: items `0..n_ccd0_items` run round-robin on CCD0 threads
/// (`tid = item % ccd0`), items `n_ccd0_items..n_items` round-robin on the remaining threads
/// (`tid = ccd0 + (item - n_ccd0_items) % (nt - ccd0)`). Calls `f(tid, item)`. When every item
/// is on CCD0 only `min(ccd0, n_items)` workers are woken.
fn parallel_for_ccd_affine_on<F: Fn(usize, usize) + Sync>(
    pool: &ThreadPool,
    ccd0: usize,
    n_items: usize,
    n_ccd0_items: usize,
    f: F,
) {
    assert!(
        n_ccd0_items <= n_items,
        "parallel_for_ccd_affine: n_ccd0_items ({n_ccd0_items}) > n_items ({n_items})"
    );
    let nt = pool.num_threads;
    if n_items <= 1 || nt == 1 || IN_POOL.get() {
        for i in 0..n_items {
            f(0, i);
        }
        return;
    }
    let c0 = ccd0.clamp(1, nt);
    let c1 = nt - c0;
    let n0 = if c1 == 0 { n_items } else { n_ccd0_items };
    let n1 = n_items - n0;
    let active = if n1 == 0 { c0.min(n0) } else { nt };
    if active <= 1 {
        for i in 0..n_items {
            f(0, i);
        }
        return;
    }
    let runner = |tid: usize, _active: usize| {
        if tid < c0 {
            let mut i = tid;
            while i < n0 {
                f(tid, i);
                i += c0;
            }
        } else {
            let mut i = n0 + (tid - c0);
            while i < n_items {
                f(tid, i);
                i += c1;
            }
        }
    };
    dispatch_static(pool, active, &runner);
}

/// Run `f(tid, active)` across `active = n_items.min(num_threads())` pinned threads.
pub fn parallel_for_static<F: Fn(usize, usize) + Sync>(n_items: usize, f: F) {
    parallel_for_static_on(get_pool(), n_items, f);
}

/// Dynamically load-balance `0..total_tiles` across pinned threads using per-CCD work queues.
pub fn parallel_for_dynamic<F: Fn(usize) + Sync>(total_tiles: usize, f: F) {
    parallel_for_dynamic_on(get_pool(), total_tiles, f);
}

/// Run `f(item)` for `0..n_items` with static CCD affinity (see [`vcache_ccd0`]): items
/// `0..n_ccd0_items` stay on CCD0 threads and the rest on CCD1 threads, with a fixed
/// item-to-thread mapping across calls so per-item state stays resident in one L3.
pub fn parallel_for_ccd_affine<F: Fn(usize) + Sync>(n_items: usize, n_ccd0_items: usize, f: F) {
    let pool = get_pool();
    parallel_for_ccd_affine_on(pool, pool.ccd0_count, n_items, n_ccd0_items, |_, i| f(i));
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
    use std::mem::{align_of, size_of};
    use std::sync::atomic::AtomicUsize;

    static TEST_POOL_16: OnceLock<ThreadPool> = OnceLock::new();
    static TEST_POOL_16_LOCK: Mutex<()> = Mutex::new(());

    fn get_test_pool_16() -> &'static ThreadPool {
        TEST_POOL_16.get_or_init(|| {
            ThreadPool::new(16, Vec::new(), 8, true, 96 * 1024 * 1024, 32 * 1024 * 1024)
        })
    }

    #[test]
    fn cache_line_alignment_prevents_false_sharing() {
        assert_eq!(align_of::<DispatchJob>(), 64);
        assert_eq!(align_of::<CacheAlignedMutex<()>>(), 64);
        assert_eq!(align_of::<WorkerWake>(), 64);
        assert_eq!(align_of::<WorkerDone>(), 64);
        assert!(size_of::<DispatchJob>() >= 64);
        assert!(size_of::<WorkerWake>() >= 64);
        assert!(size_of::<WorkerDone>() >= 64);
        assert_eq!(size_of::<WorkerWake>() & 63, 0);
        assert_eq!(size_of::<WorkerDone>() & 63, 0);

        let pool = get_test_pool_16();
        let wake_stride = (&pool.state.worker_wakes[1] as *const WorkerWake as usize)
            - (&pool.state.worker_wakes[0] as *const WorkerWake as usize);
        let done_stride = (&pool.state.worker_dones[1] as *const WorkerDone as usize)
            - (&pool.state.worker_dones[0] as *const WorkerDone as usize);
        assert!(wake_stride >= 64);
        assert!(done_stride >= 64);
    }

    #[test]
    fn active_subset_wakeups_and_sleeping_isolation() {
        let _guard = TEST_POOL_16_LOCK.lock().unwrap();
        let pool = get_test_pool_16();
        let state = pool.state;

        // Warm up all 16 threads so every worker has a baseline epoch.
        let seen = [const { AtomicUsize::new(0) }; 16];
        parallel_for_static_on(pool, 16, |tid, active| {
            assert_eq!(active, 16);
            seen[tid].fetch_add(1, Ordering::Relaxed);
        });
        assert!(seen.iter().all(|c| c.load(Ordering::Relaxed) == 1));
        let base_epoch = state.job.epoch.load(Ordering::Relaxed);
        for done in &state.worker_dones {
            assert_eq!(done.done_epoch.load(Ordering::Acquire), base_epoch);
        }

        // Test active subsets: 1, 4, 8, 16.
        for &subset in &[1usize, 4, 8, 16] {
            let before_epoch = state.job.epoch.load(Ordering::Relaxed);
            let before_start: Vec<u64> = state
                .worker_wakes
                .iter()
                .map(|w| w.start_epoch.load(Ordering::Acquire))
                .collect();
            let before_done: Vec<u64> = state
                .worker_dones
                .iter()
                .map(|d| d.done_epoch.load(Ordering::Acquire))
                .collect();

            let hits = [const { AtomicUsize::new(0) }; 16];
            parallel_for_static_on(pool, subset, |tid, active| {
                assert_eq!(active, subset);
                assert!(tid < subset);
                hits[tid].fetch_add(1, Ordering::Relaxed);
            });

            for (tid, h) in hits.iter().enumerate() {
                let expected = usize::from(tid < subset);
                assert_eq!(h.load(Ordering::Relaxed), expected, "subset={subset} tid={tid}");
            }

            let after_epoch = state.job.epoch.load(Ordering::Relaxed);
            if subset == 1 {
                assert_eq!(after_epoch, before_epoch);
                for wi in 0..15 {
                    assert_eq!(state.worker_wakes[wi].start_epoch.load(Ordering::Acquire), before_start[wi]);
                    assert_eq!(state.worker_dones[wi].done_epoch.load(Ordering::Acquire), before_done[wi]);
                }
            } else {
                assert_eq!(after_epoch, before_epoch + 1);
                for wi in 0..(subset - 1) {
                    assert_eq!(state.worker_wakes[wi].start_epoch.load(Ordering::Acquire), after_epoch);
                    assert_eq!(state.worker_dones[wi].done_epoch.load(Ordering::Acquire), after_epoch);
                }
                for wi in (subset - 1)..15 {
                    assert_eq!(
                        state.worker_wakes[wi].start_epoch.load(Ordering::Acquire),
                        before_start[wi],
                        "inactive worker {wi} should not be woken for subset={subset}"
                    );
                    assert_eq!(
                        state.worker_dones[wi].done_epoch.load(Ordering::Acquire),
                        before_done[wi],
                        "inactive worker {wi} should not publish done_epoch for subset={subset}"
                    );
                }
            }
        }

        // Wait until every worker parks after SPIN_TIMEOUT, then verify selective wakeups
        // leave inactive workers parked and waking all 16 succeeds with zero lost wakeups.
        let wait_deadline = Instant::now() + Duration::from_millis(250);
        while Instant::now() < wait_deadline {
            if state
                .worker_wakes
                .iter()
                .all(|w| w.sleeping.load(Ordering::Acquire))
            {
                break;
            }
            thread::sleep(Duration::from_millis(2));
        }
        assert!(
            state
                .worker_wakes
                .iter()
                .all(|w| w.sleeping.load(Ordering::Acquire)),
            "expected all workers to park after SPIN_TIMEOUT"
        );

        let before_done_sleep: Vec<u64> = state
            .worker_dones
            .iter()
            .map(|d| d.done_epoch.load(Ordering::Acquire))
            .collect();
        let active4_hits = [const { AtomicUsize::new(0) }; 16];
        parallel_for_static_on(pool, 4, |tid, active| {
            assert_eq!(active, 4);
            active4_hits[tid].fetch_add(1, Ordering::Relaxed);
        });
        for (tid, hit) in active4_hits.iter().enumerate() {
            assert_eq!(hit.load(Ordering::Relaxed), usize::from(tid < 4));
        }
        // Inactive workers 4..16 must still be parked and untouched.
        for wi in 3..15 {
            assert!(
                state.worker_wakes[wi].sleeping.load(Ordering::Acquire),
                "inactive worker {wi} should remain parked"
            );
            assert_eq!(
                state.worker_dones[wi].done_epoch.load(Ordering::Acquire),
                before_done_sleep[wi]
            );
        }

        // Now wake all 16 threads (mixing spinning 1..4 and parked 4..16).
        let active16_hits = [const { AtomicUsize::new(0) }; 16];
        parallel_for_static_on(pool, 16, |tid, active| {
            assert_eq!(active, 16);
            active16_hits[tid].fetch_add(1, Ordering::Relaxed);
        });
        assert!(active16_hits.iter().all(|c| c.load(Ordering::Relaxed) == 1));
    }

    #[test]
    fn repeated_barrier_epochs_have_no_races_or_deadlocks() {
        let _guard = TEST_POOL_16_LOCK.lock().unwrap();
        let pool = get_test_pool_16();
        let mut buf = vec![0usize; 64];
        let subsets = [1usize, 2, 4, 7, 8, 9, 12, 16];

        for iter in 1..=512usize {
            let subset = subsets[iter % subsets.len()];
            let base = buf.as_mut_ptr() as usize;
            parallel_for_static_on(pool, subset, |tid, active| {
                assert_eq!(active, subset);
                let mut idx = tid;
                while idx < 64 {
                    // SAFETY: `idx = tid + k * active` partitions `0..64` disjointly across threads.
                    unsafe {
                        *(base as *mut usize).add(idx) = iter * 1000 + idx;
                    }
                    idx += active;
                }
            });
            for (idx, &val) in buf.iter().enumerate() {
                assert_eq!(val, iter * 1000 + idx, "iter={iter} subset={subset} idx={idx}");
            }
        }

        // Verify dynamic dispatch for both `total_tiles <= nt` (zero-steal) and `total_tiles > nt`.
        for &tiles in &[1usize, 4, 8, 15, 16, 17, 64, 137] {
            let mut marks = vec![0usize; tiles];
            let base = marks.as_mut_ptr() as usize;
            parallel_for_dynamic_on(pool, tiles, |i| {
                // SAFETY: Each `i in 0..tiles` is executed by exactly one thread.
                unsafe {
                    *(base as *mut usize).add(i) = i + 1;
                }
            });
            for (i, &v) in marks.iter().enumerate() {
                assert_eq!(v, i + 1, "tiles={tiles} i={i}");
            }
        }
    }

    #[test]
    fn contiguous_l3_cluster_ordering_prefers_vcache_ccd0() {
        assert_eq!(parse_cache_size_kb("98304K"), 98_304);
        assert_eq!(parse_cache_size_kb("32768K"), 32_768);
        assert_eq!(parse_cache_size_kb("96M"), 98_304);
        assert_eq!(parse_cache_size_kb("1G"), 1_048_576);
        assert_eq!(parse_cache_size_kb("65536"), 64);

        // Synthetic 7950X3D topology: CCD0 (0..7, SMT 16..23) = 96 MiB, CCD1 (8..15, SMT 24..31) = 32 MiB.
        let mut x3d_entries = Vec::new();
        for cpu in 0..32usize {
            let core_rep = cpu % 16;
            let (cluster_id, l3_kb) = if core_rep < 8 {
                (0, 98_304)
            } else {
                (8, 32_768)
            };
            x3d_entries.push((cpu, core_rep, cluster_id, l3_kb));
        }
        let topo = order_cpus_by_l3_clusters(&x3d_entries);
        assert_eq!(topo.phys_count, 16);
        assert_eq!(topo.ccd0_count, 8);
        assert!(topo.ccd0_vcache);
        assert_eq!(topo.ccd0_l3_bytes, 96 * 1024 * 1024);
        assert_eq!(topo.ccd1_l3_bytes, 32 * 1024 * 1024);
        let ordered = topo.ordered;
        assert_eq!(&ordered[0..8], &[0, 1, 2, 3, 4, 5, 6, 7]);
        assert_eq!(&ordered[8..16], &[8, 9, 10, 11, 12, 13, 14, 15]);
        assert_eq!(&ordered[16..24], &[16, 17, 18, 19, 20, 21, 22, 23]);
        assert_eq!(&ordered[24..32], &[24, 25, 26, 27, 28, 29, 30, 31]);

        // Reversed asymmetric topology: CCD1 has 96 MiB V-Cache and must come first.
        let reversed: Vec<_> = x3d_entries
            .iter()
            .map(|&(cpu, core_rep, cluster_id, _)| {
                let l3_kb = if cluster_id == 8 { 98_304 } else { 32_768 };
                (cpu, core_rep, cluster_id, l3_kb)
            })
            .collect();
        let topo_r = order_cpus_by_l3_clusters(&reversed);
        assert_eq!(topo_r.phys_count, 16);
        assert_eq!(topo_r.ccd0_count, 8);
        assert!(topo_r.ccd0_vcache);
        assert_eq!(topo_r.ccd0_l3_bytes, 96 * 1024 * 1024);
        assert_eq!(topo_r.ccd1_l3_bytes, 32 * 1024 * 1024);
        let ordered_r = topo_r.ordered;
        assert_eq!(&ordered_r[0..8], &[8, 9, 10, 11, 12, 13, 14, 15]);
        assert_eq!(&ordered_r[8..16], &[0, 1, 2, 3, 4, 5, 6, 7]);
        assert_eq!(&ordered_r[16..24], &[24, 25, 26, 27, 28, 29, 30, 31]);
        assert_eq!(&ordered_r[24..32], &[16, 17, 18, 19, 20, 21, 22, 23]);

        // Symmetric topology (equal L3 size): contiguous by ascending cluster_id, no V-Cache.
        let symmetric: Vec<_> = x3d_entries
            .iter()
            .map(|&(cpu, core_rep, cluster_id, _)| (cpu, core_rep, cluster_id, 32_768))
            .collect();
        let topo_s = order_cpus_by_l3_clusters(&symmetric);
        assert_eq!(topo_s.phys_count, 16);
        assert_eq!(topo_s.ccd0_count, 8);
        assert!(!topo_s.ccd0_vcache);
        assert_eq!(topo_s.ccd0_l3_bytes, 32 * 1024 * 1024);
        assert_eq!(topo_s.ccd1_l3_bytes, 32 * 1024 * 1024);
        let ordered_s = topo_s.ordered;
        assert_eq!(&ordered_s[0..8], &[0, 1, 2, 3, 4, 5, 6, 7]);
        assert_eq!(&ordered_s[8..16], &[8, 9, 10, 11, 12, 13, 14, 15]);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn detected_linux_cpus_are_contiguous_by_l3_cluster() {
        use std::collections::BTreeSet;
        use std::fs;

        let topo = detect_ordered_cpus();
        let (phys_count, ordered) = (topo.phys_count, topo.ordered);
        assert!(phys_count >= 1);
        assert!((1..=phys_count).contains(&topo.ccd0_count));
        assert!(ordered.len() >= phys_count);
        let uniq: BTreeSet<usize> = ordered.iter().copied().collect();
        assert_eq!(uniq.len(), ordered.len());

        // Each L3 cluster must appear as a single contiguous run in `ordered[..phys_count]`.
        let mut finished_clusters = BTreeSet::new();
        let mut cur_cluster: Option<usize> = None;
        for &cpu in &ordered[..phys_count] {
            let l3_path = format!("/sys/devices/system/cpu/cpu{cpu}/cache/index3/shared_cpu_list");
            let cid = fs::read_to_string(&l3_path)
                .ok()
                .and_then(|s| parse_cpu_list(&s).into_iter().min())
                .unwrap_or(0);
            if let Some(prev) = cur_cluster
                && prev != cid
            {
                assert!(finished_clusters.insert(prev));
                assert!(
                    !finished_clusters.contains(&cid),
                    "L3 cluster {cid} appeared non-contiguously in {:?}",
                    &ordered[..phys_count]
                );
            }
            cur_cluster = Some(cid);
        }
    }

    #[test]
    fn per_ccd_tile_index_partitions_tail_exactly() {
        for nt in 1..=16usize {
            for c0 in 1..=nt {
                let c1 = nt - c0;
                for total in (nt + 1)..=(nt + 97) {
                    let mut hits = vec![0usize; total];
                    let mut prev = None;
                    for k in 0.. {
                        let idx = ccd_tile_index(k, nt, 0, c0);
                        if idx >= total {
                            break;
                        }
                        assert!(prev.is_none_or(|p| idx > p), "CCD0 queue must be monotonic");
                        prev = Some(idx);
                        hits[idx] += 1;
                    }
                    if c1 > 0 {
                        let mut prev = None;
                        for k in 0.. {
                            let idx = ccd_tile_index(k, nt, c0, c1);
                            if idx >= total {
                                break;
                            }
                            assert!(prev.is_none_or(|p| idx > p), "CCD1 queue must be monotonic");
                            prev = Some(idx);
                            hits[idx] += 1;
                        }
                    }
                    assert!(hits[..nt].iter().all(|&h| h == 0));
                    assert!(
                        hits[nt..].iter().all(|&h| h == 1),
                        "nt={nt} c0={c0} total={total}"
                    );
                }
            }
        }
    }

    #[test]
    fn per_ccd_dynamic_queues_cover_every_tile_exactly_once() {
        let _guard = TEST_POOL_16_LOCK.lock().unwrap();
        let pool = get_test_pool_16();
        for &ccd0 in &[1usize, 4, 8, 12, 15, 16] {
            for tiles in 1..=1000usize {
                let hits: Vec<AtomicUsize> = (0..tiles).map(|_| AtomicUsize::new(0)).collect();
                parallel_for_dynamic_ccd(pool, ccd0, tiles, |i| {
                    hits[i].fetch_add(1, Ordering::Relaxed);
                });
                assert!(
                    hits.iter().all(|h| h.load(Ordering::Relaxed) == 1),
                    "ccd0={ccd0} tiles={tiles}"
                );
            }
        }
    }

    #[test]
    fn ccd_affine_static_dispatch_pins_items_and_covers_once() {
        let _guard = TEST_POOL_16_LOCK.lock().unwrap();
        let pool = get_test_pool_16();
        let cases: &[(usize, usize, usize)] = &[
            (8, 32, 32),
            (8, 64, 48),
            (8, 5, 5),
            (8, 64, 0),
            (8, 1, 1),
            (8, 2, 1),
            (4, 40, 30),
            (16, 64, 48),
            (1, 17, 3),
        ];
        for &(ccd0, n_items, n_ccd0) in cases {
            for _rep in 0..3 {
                let hits: Vec<AtomicUsize> = (0..n_items).map(|_| AtomicUsize::new(0)).collect();
                let owner: Vec<AtomicUsize> =
                    (0..n_items).map(|_| AtomicUsize::new(usize::MAX)).collect();
                parallel_for_ccd_affine_on(pool, ccd0, n_items, n_ccd0, |tid, i| {
                    hits[i].fetch_add(1, Ordering::Relaxed);
                    owner[i].store(tid, Ordering::Relaxed);
                });
                assert!(hits.iter().all(|h| h.load(Ordering::Relaxed) == 1));
                if n_items <= 1 {
                    continue;
                }
                let c0 = ccd0.clamp(1, 16);
                let c1 = 16 - c0;
                let n0 = if c1 == 0 { n_items } else { n_ccd0 };
                if n0 == n_items && c0.min(n0) <= 1 {
                    assert!(owner.iter().all(|o| o.load(Ordering::Relaxed) == 0));
                    continue;
                }
                for (i, o) in owner.iter().enumerate() {
                    let expected = if i < n0 { i % c0 } else { c0 + (i - n0) % c1 };
                    assert_eq!(
                        o.load(Ordering::Relaxed),
                        expected,
                        "ccd0={ccd0} n_items={n_items} n_ccd0={n_ccd0} item={i}"
                    );
                }
            }
        }
    }

    #[test]
    #[should_panic(expected = "n_ccd0_items (5) > n_items (4)")]
    fn ccd_affine_rejects_n_ccd0_items_exceeding_n_items() {
        // Asserts before dispatching on `pool`, so do not hold (and poison) `TEST_POOL_16_LOCK`.
        let pool = get_test_pool_16();
        parallel_for_ccd_affine_on(pool, 8, 4, 5, |_, _| {});
    }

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
