//! 8-row dot products. The caller checks AVX2 and, separately, AVX-VNNI.
//! We keep the signed query separate and unpack the two unsigned nibbles
//! without expanding the database into an intermediate byte matrix.
use super::{Block, Candidate, Codes, Packed, offer};
use parking_lot::Mutex;
use std::arch::x86_64::*;
use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::ops::Range;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock, Weak, mpsc};
use std::thread;

fn max_workers() -> usize {
    static LIMIT: OnceLock<usize> = OnceLock::new();
    *LIMIT.get_or_init(|| {
        let cores = thread::available_parallelism().map_or(1, usize::from);
        std::env::var("MEMORYBATTER_SQ4_THREADS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(cores / 2)
            .clamp(1, 4)
            .min(cores)
    })
}

type Pair = (__m256i, __m256i);

#[target_feature(enable = "avx2")]
fn coefficients(query: &[[i8; 8]]) -> Vec<Pair> {
    query
        .iter()
        .map(|q| {
            let q = q.map(|v| v as u8);
            let lo = i32::from_le_bytes(q[..4].try_into().unwrap());
            let hi = i32::from_le_bytes(q[4..].try_into().unwrap());
            (_mm256_set1_epi32(lo), _mm256_set1_epi32(hi))
        })
        .collect()
}

#[inline]
#[target_feature(enable = "avx2")]
fn unpack(block: &Block) -> Pair {
    let mask = _mm256_set1_epi8(15);
    // SAFETY: Block is exactly 32 bytes with 32-byte alignment.
    let code = unsafe { _mm256_load_si256(block.0.as_ptr().cast()) };
    (
        _mm256_and_si256(code, mask),
        _mm256_and_si256(_mm256_srli_epi16::<4>(code), mask),
    )
}

struct Top<'a> {
    best: &'a mut BinaryHeap<Reverse<Candidate>>,
    n: usize,
    count: usize,
    floor: __m256,
}

impl Top<'_> {
    #[inline]
    #[target_feature(enable = "avx2")]
    fn update(&mut self, group: usize, dots: __m256i, scales: &[f32; 8]) {
        // SAFETY: scales is [f32; 8]. Each lane corresponds to one row.
        let scale = unsafe { _mm256_loadu_ps(scales.as_ptr()) };
        let scores = _mm256_mul_ps(_mm256_cvtepi32_ps(dots), scale);
        let mut bits = _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_GT_OQ>(scores, self.floor)) as u32;
        if bits != 0 {
            let mut tmp = [0_f32; 8];
            // SAFETY: tmp contains exactly eight writable f32s.
            unsafe { _mm256_storeu_ps(tmp.as_mut_ptr(), scores) };
            while bits != 0 {
                let lane = bits.trailing_zeros() as usize;
                let row = group * 8 + lane;
                if row >= self.n {
                    break;
                }
                offer(self.best, self.count, row, tmp[lane]);
                bits &= bits - 1;
            }
            if self.best.len() == self.count {
                self.floor = _mm256_set1_ps(self.best.peek().unwrap().0.score);
            }
        }
    }
}

struct Job {
    query: Vec<Pair>,
    correction: i32,
    count: usize,
    best: BinaryHeap<Reverse<Candidate>>,
}

impl Job {
    #[target_feature(enable = "avx2")]
    fn top(&mut self, n: usize) -> (Top<'_>, &[Pair]) {
        // Earlier tiles contain the smaller row numbers and win score ties.
        let floor = if self.best.len() == self.count {
            self.best.peek().unwrap().0.score
        } else {
            f32::NEG_INFINITY
        };
        (
            Top {
                best: &mut self.best,
                n,
                count: self.count,
                floor: _mm256_set1_ps(floor),
            },
            &self.query,
        )
    }
}

// Workers own a read-only snapshot only for the duration of one scan.
// No borrowed pointers cross thread boundaries or outlive an FFI call.
struct Work {
    data: Arc<Packed>,
    queries: Arc<[(Vec<f32>, usize)]>,
    cursor: Arc<AtomicUsize>,
    n: usize,
    vnni: bool,
    reply: mpsc::Sender<Vec<Job>>,
}

#[derive(Debug)]
pub(super) struct Pool {
    owner: u32,
    active: Mutex<()>,
    queues: Vec<mpsc::Sender<Work>>,
    handles: Vec<thread::JoinHandle<()>>,
}

impl Pool {
    // Multiple open indexes share a bounded number of helper threads. The
    // last index using this pool joins its workers when it closes.
    fn acquire() -> Arc<Self> {
        static SHARED: Mutex<Weak<Pool>> = Mutex::new(Weak::new());
        let mut weak = SHARED.lock();
        if let Some(pool) = weak.upgrade()
            && pool.owner == std::process::id()
        {
            return pool;
        }
        let pool = Arc::new(Self::new(max_workers()));
        *weak = Arc::downgrade(&pool);
        pool
    }

    fn new(size: usize) -> Self {
        let mut pool = Self {
            owner: std::process::id(),
            active: Mutex::new(()),
            queues: vec![],
            handles: vec![],
        };
        for _ in 1..size {
            let (tx, rx) = mpsc::channel::<Work>();
            let run = move || {
                while let Ok(work) = rx.recv() {
                    let requests: Vec<_> = work
                        .queries
                        .iter()
                        .map(|(v, c)| (v.as_slice(), *c))
                        .collect();
                    // SAFETY: only created from the feature-checked dispatch.
                    let jobs = unsafe {
                        work.data
                            .scan_range(&requests, work.n, work.vnni, Some(&work.cursor))
                    };
                    // Release the snapshot before replying so that a following
                    // append never copies the whole index for an idle worker.
                    drop(work.data);
                    let _ = work.reply.send(jobs);
                }
            };
            match thread::Builder::new().name("mb-sq4".into()).spawn(run) {
                Ok(handle) => {
                    pool.queues.push(tx);
                    pool.handles.push(handle);
                }
                Err(_) => break,
            }
        }
        pool
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        if self.owner != std::process::id() {
            return;
        }
        self.queues.clear();
        for handle in self.handles.drain(..) {
            let _ = handle.join();
        }
    }
}

impl Codes {
    /// Stream a tile through all queries while it is still hot in private cache.
    /// Each worker visits rows in increasing order. Final merging uses the same tie rule.
    #[target_feature(enable = "avx2")]
    pub(super) fn scan_queries(
        &self,
        requests: &[(&[f32], usize)],
        n: usize,
        vnni: bool,
    ) -> Vec<Vec<u32>> {
        let stripes = self.data.scales.len();
        let vnni = vnni && is_x86_feature_detected!("avxvnni");
        // Only split large scans. A local top-k on each disjoint range
        // contains every entry needed for the global top-k of the same scores.
        let work = self
            .data
            .blocks
            .len()
            .saturating_mul(32)
            .saturating_mul(requests.len());
        let workers = if work >= (12 << 20) {
            (work / (6 << 20)).min(max_workers()).min(stripes)
        } else {
            1
        };
        let pool = (workers > 1 && requests.iter().all(|&(_, count)| count <= 1024))
            .then(|| self.workers.get_or_init(Pool::acquire));
        // Concurrent callers can scan locally rather than queueing behind
        // another large request or creating an unbounded number of workers.
        let jobs = if let Some(pool) = pool
            && pool.owner == std::process::id()
            && let Some(_lease) = pool.active.try_lock()
        {
            self.parallel_scan(
                requests,
                n,
                vnni,
                &pool.queues[..pool.queues.len().min(workers - 1)],
            )
        } else {
            self.data.scan_range(requests, n, vnni, None)
        };
        jobs.into_iter()
            .map(|job| job.best.into_iter().map(|Reverse(c)| c.row).collect())
            .collect()
    }

    #[target_feature(enable = "avx2")]
    fn parallel_scan(
        &self,
        requests: &[(&[f32], usize)],
        n: usize,
        vnni: bool,
        queues: &[mpsc::Sender<Work>],
    ) -> Vec<Job> {
        // Each worker gets increasing stripe numbers. A preempted worker
        // holds at most one tile while the other cores continue scanning.
        let cursor = Arc::new(AtomicUsize::new(0));
        let queries: Arc<[(Vec<f32>, usize)]> =
            requests.iter().map(|&(v, c)| (v.to_vec(), c)).collect();
        let mut replies = Vec::with_capacity(queues.len());
        for queue in queues {
            let (tx, rx) = mpsc::channel();
            let _ = queue.send(Work {
                data: Arc::clone(&self.data),
                queries: Arc::clone(&queries),
                cursor: Arc::clone(&cursor),
                n,
                vnni,
                reply: tx,
            });
            replies.push(rx);
        }
        let mut results = self.data.scan_range(requests, n, vnni, Some(&cursor));
        let mut failed = false;
        for rx in replies {
            let Ok(local) = rx.recv() else {
                failed = true;
                continue;
            };
            for (top, part) in results.iter_mut().zip(local) {
                for Reverse(hit) in part.best {
                    offer(&mut top.best, top.count, hit.row as usize, hit.score);
                }
            }
        }
        if failed {
            // A worker might have exited after claiming a tile.
            return self.data.scan_range(requests, n, vnni, None);
        }
        results
    }
}

impl Packed {
    #[target_feature(enable = "avx2")]
    fn scan_range(
        &self,
        requests: &[(&[f32], usize)],
        n: usize,
        vnni: bool,
        cursor: Option<&AtomicUsize>,
    ) -> Vec<Job> {
        let mut jobs: Vec<_> = requests
            .iter()
            .map(|&(q, count)| {
                let (packed, correction) = self.query(q);
                Job {
                    query: coefficients(&packed),
                    correction,
                    count,
                    best: BinaryHeap::with_capacity(count),
                }
            })
            .collect();
        let stripes = self.scales.len();
        let tile = if jobs.len() > 1 {
            (192 * 1024 / (32 * (self.width + 1))).max(1)
        } else if cursor.is_some() {
            (1024 * 1024 / (32 * (self.width + 1))).max(1)
        } else {
            stripes.max(1)
        };
        let mut local = 0;
        loop {
            let start = cursor.map_or(local, |atomic| atomic.fetch_add(tile, Ordering::Relaxed));
            if start >= stripes {
                break;
            }
            let end = (start + tile).min(stripes);
            local = end;
            for job in &mut jobs {
                if vnni {
                    // SAFETY: AVX2 is guaranteed by this function's target
                    // feature, and AVX-VNNI was checked at runtime.
                    unsafe { self.scan_vnni(job, n, start..end) }
                } else {
                    self.scan_avx2(job, n, start..end);
                }
            }
        }
        jobs
    }

    #[target_feature(enable = "avx2")]
    fn scan_avx2(&self, job: &mut Job, n: usize, range: Range<usize>) {
        let ones = _mm256_set1_epi16(1);
        let neg = _mm256_set1_epi32(-job.correction);
        let (mut top, query) = job.top(n);
        let (groups, tail) = query.as_chunks::<4>();
        let blocks = &self.blocks[range.start * self.width..range.end * self.width];
        for (index, (stripe, scales)) in blocks
            .chunks_exact(self.width)
            .zip(&self.scales[range.clone()])
            .enumerate()
        {
            let group = range.start + index;
            let (data, extra) = stripe.as_chunks::<4>();
            let mut acc = neg;
            for (blocks, coefs) in data.iter().zip(groups) {
                // At most 4 blocks x 4 components x 15 x 127 = 30480
                // per signed i16 lane, then widen before the next group.
                let mut partial = _mm256_setzero_si256();
                for i in 0..4 {
                    let (a, b) = unpack(&blocks[i]);
                    let x = _mm256_maddubs_epi16(a, coefs[i].0);
                    let y = _mm256_maddubs_epi16(b, coefs[i].1);
                    partial = _mm256_add_epi16(partial, _mm256_add_epi16(x, y));
                }
                acc = _mm256_add_epi32(acc, _mm256_madd_epi16(partial, ones));
            }
            for (block, &(lo, hi)) in extra.iter().zip(tail) {
                let (a, b) = unpack(block);
                let partial =
                    _mm256_add_epi16(_mm256_maddubs_epi16(a, lo), _mm256_maddubs_epi16(b, hi));
                acc = _mm256_add_epi32(acc, _mm256_madd_epi16(partial, ones));
            }
            top.update(group, acc, scales);
        }
    }

    #[target_feature(enable = "avx2,avxvnni")]
    fn scan_vnni(&self, job: &mut Job, n: usize, range: Range<usize>) {
        let neg = _mm256_set1_epi32(-job.correction);
        let zero = _mm256_setzero_si256();
        let (mut top, query) = job.top(n);
        let (groups, tail) = query.as_chunks::<2>();
        let blocks = &self.blocks[range.start * self.width..range.end * self.width];
        for (index, (stripe, scales)) in blocks
            .chunks_exact(self.width)
            .zip(&self.scales[range.clone()])
            .enumerate()
        {
            let group = range.start + index;
            // Four independent accumulators keep the dot-product units busy.
            let (data, extra) = stripe.as_chunks::<2>();
            let (mut a, mut b, mut c, mut d) = (neg, zero, zero, zero);
            for (blocks, coefs) in data.iter().zip(groups) {
                let (lo, hi) = unpack(&blocks[0]);
                a = _mm256_dpbusd_avx_epi32(a, lo, coefs[0].0);
                b = _mm256_dpbusd_avx_epi32(b, hi, coefs[0].1);
                let (lo, hi) = unpack(&blocks[1]);
                c = _mm256_dpbusd_avx_epi32(c, lo, coefs[1].0);
                d = _mm256_dpbusd_avx_epi32(d, hi, coefs[1].1);
            }
            if let (Some(block), Some(&(low, high))) = (extra.first(), tail.first()) {
                let (lo, hi) = unpack(block);
                a = _mm256_dpbusd_avx_epi32(a, lo, low);
                b = _mm256_dpbusd_avx_epi32(b, hi, high);
            }
            let dot = _mm256_add_epi32(_mm256_add_epi32(a, b), _mm256_add_epi32(c, d));
            top.update(group, dot, scales);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vector::{VectorIndex, normalize};

    fn ids(jobs: Vec<Job>) -> Vec<Vec<u32>> {
        jobs.into_iter()
            .map(|j| {
                let mut rows: Vec<_> = j.best.into_iter().map(|Reverse(c)| c.row).collect();
                rows.sort_unstable();
                rows
            })
            .collect()
    }

    #[test]
    fn tiled_parallel_and_serial_scans_agree_on_ties_tails_and_worker_exit() {
        if !is_x86_feature_detected!("avx2") {
            return;
        }
        let mut index = VectorIndex::with_params(207, 0, 0);
        for i in 0..23457 {
            let mut row: Vec<_> = (0..207)
                .map(|j| {
                    let x = i % 433;
                    ((x * 157 + j * 17 + j * x * 13) % 113) as f32 - 56.25
                })
                .collect();
            assert!(normalize(&mut row));
            index.insert(i as u32, &row);
        }
        let codes = Codes::build(&index);
        let pool = Pool::new(4);
        let (dead, receiver) = mpsc::channel::<Work>();
        drop(receiver);
        let batch: Vec<_> = (1..=8)
            .map(|i| (index.vector(i), i as usize * 25))
            .collect();
        let n = index.len();
        for reqs in [&batch[..1], &batch[..]] {
            for vnni in [false, is_x86_feature_detected!("avxvnni")] {
                // SAFETY: AVX2 and optional AVX-VNNI checked above.
                let expected = ids(unsafe { codes.data.scan_range(reqs, n, vnni, None) });
                for queues in [&pool.queues[..], std::slice::from_ref(&dead)] {
                    // SAFETY: same CPU features and padded storage as the serial scan.
                    let jobs = unsafe { codes.parallel_scan(reqs, n, vnni, queues) };
                    assert_eq!(ids(jobs), expected);
                    assert_eq!(Arc::strong_count(&codes.data), 1);
                }
            }
        }
        let mut copy = codes.clone();
        copy.push(n, index.vector(0));
        assert!(!Arc::ptr_eq(&copy.data, &codes.data));
        assert_eq!(codes.data.scales.len(), n.div_ceil(8));
    }

    #[test]
    fn large_indexes_share_workers_and_concurrent_readers_get_consistent_results() {
        if !is_x86_feature_detected!("avx2") {
            return;
        }
        let mut index = VectorIndex::with_params(129, 0, 0);
        for i in 0..13503 {
            let mut row: Vec<_> = (0..129)
                .map(|j| ((i * 317 + j * 97) % 101) as f32 - 50.)
                .collect();
            assert!(normalize(&mut row));
            index.insert(i as u32, &row);
        }
        let a = Codes::build(&index);
        let b = a.clone();
        let reqs: Vec<_> = (0..16).map(|i| (index.vector(i), 16)).collect();
        let sorted = |mut values: Vec<Vec<u32>>| {
            for row in &mut values {
                row.sort_unstable();
            }
            values
        };
        let n = index.len();
        let reference = sorted(a.shortlists(&reqs, n));
        thread::scope(|scope| {
            for db in [&a, &b, &a, &b] {
                let reqs = &reqs;
                let reference = &reference;
                scope.spawn(move || {
                    for _ in 0..5 {
                        assert_eq!(&sorted(db.shortlists(reqs, n)), reference);
                    }
                });
            }
        });
        if max_workers() > 1 {
            assert!(Arc::ptr_eq(
                a.workers.get().unwrap(),
                b.workers.get().unwrap()
            ));
        }
        assert_eq!(Arc::strong_count(&a.data), 2);
    }
}
