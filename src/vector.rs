//! Incremental cosine index with exact scans and hierarchical navigable small-world search.
//!
//! Public document ids may have gaps. Graph edges are dense *vector* row numbers,
//! so missing vectors and large external ids do not consume graph or scratch space.
//! All graph data is owned by the index. Read-only searches share no mutable state.

mod sq4;
use serde::{Deserialize, Serialize};
use std::cell::RefCell;
use std::cmp::{Ordering, Reverse};
use std::collections::BinaryHeap;
use std::mem::size_of;

const NONE: u32 = u32::MAX;
const MAX_M: usize = 64;
const MAX_HEIGHT: usize = 24;

/// L2-normalize a finite, nonzero vector. An invalid vector is left unchanged.
pub fn normalize(v: &mut [f32]) -> bool {
    // A finite f32 can overflow or underflow if squared in f32.
    let norm2: f64 = v.iter().map(|&x| f64::from(x) * f64::from(x)).sum();
    if !norm2.is_finite() || norm2 == 0.0 {
        return false;
    }
    let inv = norm2.sqrt().recip();
    for x in v {
        *x = (f64::from(*x) * inv) as f32;
    }
    true
}

/// Dot product of equal-length slices. Uses AVX/FMA where available.
#[inline]
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "vector dimension mismatch");
    #[cfg(target_arch = "x86_64")]
    if use_avx(a.len()) {
        // SAFETY: both features are checked here and the input lengths match.
        return unsafe { dot_avx(a, b) };
    }
    portable_dot(a, b)
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn use_avx(dim: usize) -> bool {
    dim >= 16 && is_x86_feature_detected!("avx") && is_x86_feature_detected!("fma")
}

#[inline]
fn portable_dot(a: &[f32], b: &[f32]) -> f32 {
    let (a8, tail_a) = a.as_chunks::<8>();
    let (b8, tail_b) = b.as_chunks::<8>();
    let mut sum = [0.0; 8];
    for (x, y) in a8.iter().zip(b8) {
        for i in 0..8 {
            sum[i] += x[i] * y[i];
        }
    }
    sum.into_iter().sum::<f32>() + tail_a.iter().zip(tail_b).map(|(a, b)| a * b).sum::<f32>()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx,fma")]
#[inline]
unsafe fn dot_avx(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let (blocks_a, tail_a) = a.as_chunks::<32>();
    let (blocks_b, tail_b) = b.as_chunks::<32>();
    let mut s0 = _mm256_setzero_ps();
    let mut s1 = s0;
    let mut s2 = s0;
    let mut s3 = s0;
    for (x, y) in blocks_a.iter().zip(blocks_b) {
        // SAFETY: each block contains exactly 32 f32s and loadu permits any alignment.
        unsafe {
            s0 = _mm256_fmadd_ps(_mm256_loadu_ps(x.as_ptr()), _mm256_loadu_ps(y.as_ptr()), s0);
            s1 = _mm256_fmadd_ps(
                _mm256_loadu_ps(x.as_ptr().add(8)),
                _mm256_loadu_ps(y.as_ptr().add(8)),
                s1,
            );
            s2 = _mm256_fmadd_ps(
                _mm256_loadu_ps(x.as_ptr().add(16)),
                _mm256_loadu_ps(y.as_ptr().add(16)),
                s2,
            );
            s3 = _mm256_fmadd_ps(
                _mm256_loadu_ps(x.as_ptr().add(24)),
                _mm256_loadu_ps(y.as_ptr().add(24)),
                s3,
            );
        }
    }
    let mut sum = _mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3));
    let (a8, rem_a) = tail_a.as_chunks::<8>();
    let (b8, rem_b) = tail_b.as_chunks::<8>();
    for (x, y) in a8.iter().zip(b8) {
        // SAFETY: each array contains eight f32s.
        unsafe {
            sum = _mm256_fmadd_ps(
                _mm256_loadu_ps(x.as_ptr()),
                _mm256_loadu_ps(y.as_ptr()),
                sum,
            );
        }
    }
    let halves = _mm_add_ps(_mm256_castps256_ps128(sum), _mm256_extractf128_ps::<1>(sum));
    let pairs = _mm_add_ps(halves, _mm_movehl_ps(halves, halves));
    let all = _mm_add_ss(pairs, _mm_shuffle_ps::<0x55>(pairs, pairs));
    _mm_cvtss_f32(all) + rem_a.iter().zip(rem_b).map(|(x, y)| x * y).sum::<f32>()
}

#[derive(Debug, Copy, Clone)]
struct Candidate {
    row: u32,
    score: f32,
}

impl Ord for Candidate {
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        self.score
            .total_cmp(&other.score)
            .then_with(|| other.row.cmp(&self.row))
    }
}

impl PartialOrd for Candidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl PartialEq for Candidate {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for Candidate {}

#[derive(Default)]
struct Visited {
    // One generation counter and a mask per 64 rows. No per-query O(n) clear.
    blocks: Vec<(u64, u64)>,
    generation: u64,
}

impl Visited {
    fn start(&mut self, n: usize) {
        let required = n.div_ceil(64);
        if self.blocks.len() < required {
            self.blocks.resize(required, (0, 0));
        }
        self.generation = self.generation.wrapping_add(1);
        if self.generation == 0 {
            self.blocks.fill((0, 0));
            self.generation = 1;
        }
    }

    #[inline]
    fn first_visit(&mut self, row: u32) -> bool {
        let (epoch, mask) = &mut self.blocks[row as usize / 64];
        let bit = 1u64 << (row % 64);
        if *epoch != self.generation {
            *epoch = self.generation;
            *mask = bit;
            return true;
        }
        let was_new = *mask & bit == 0;
        *mask |= bit;
        was_new
    }
}

#[derive(Default)]
struct Scratch {
    visited: Visited,
    frontier: BinaryHeap<Candidate>,
    best: BinaryHeap<Reverse<Candidate>>,
    ordered: Vec<Candidate>,
    selected: Vec<u32>,
    reverse: Vec<Candidate>,
    pruned: Vec<u32>,
}

thread_local! {
    static SCRATCH: RefCell<Scratch> = RefCell::new(Scratch::default());
}

// A single growable Vec temporarily needs space for both the old and the new
// allocation. Bound relocation to one page for the two largest index arrays.
// Whole rows stay contiguous and power-of-two row counts keep lookup cheap.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct Pages<T> {
    shift: u32,
    blocks: Vec<Vec<T>>,
    #[serde(skip)]
    planned: usize,
}

impl<T> Pages<T> {
    fn shift(width: usize) -> u32 {
        const PAGE_BYTES: usize = 4 * 1024 * 1024;
        (PAGE_BYTES / size_of::<T>() / width.max(1)).max(1).ilog2()
    }

    fn new(width: usize) -> Self {
        Self {
            shift: Self::shift(width),
            blocks: Vec::new(),
            planned: 0,
        }
    }

    fn reserve(&mut self, rows: usize, width: usize, additional: usize) {
        let cap = 1usize << self.shift;
        let end = rows.checked_add(additional).expect("row capacity overflow");
        self.planned = self.planned.max(end);
        self.blocks.reserve(end.div_ceil(cap) - self.blocks.len());
        let used = rows % cap;
        if used != 0 {
            let count = additional.min(cap - used);
            self.blocks.last_mut().unwrap().reserve_exact(count * width);
        }
    }

    fn append_block(&mut self, row: u32, width: usize) -> &mut Vec<T> {
        let cap = 1usize << self.shift;
        let block = (row as usize) >> self.shift;
        if block == self.blocks.len() {
            let count = self.planned.saturating_sub(row as usize).min(cap);
            self.blocks.push(Vec::with_capacity(count * width));
        }
        let page = &mut self.blocks[block];
        // A partial last page restored from disk may have a non-power-of-two
        // capacity. Prevent its next geometric allocation from passing the cap.
        if page.len() + width > page.capacity() && page.capacity() > cap * width / 2 {
            page.reserve_exact(cap * width - page.len());
        }
        page
    }

    #[inline]
    fn get(&self, row: u32, width: usize) -> &[T] {
        let block = (row as usize) >> self.shift;
        let start = (row as usize & ((1usize << self.shift) - 1)) * width;
        &self.blocks[block][start..start + width]
    }

    fn get_mut(&mut self, row: u32, width: usize) -> &mut [T] {
        let block = (row as usize) >> self.shift;
        let start = (row as usize & ((1usize << self.shift) - 1)) * width;
        &mut self.blocks[block][start..start + width]
    }

    fn valid_shape(&self, rows: usize, width: usize) -> bool {
        if self.shift != Self::shift(width) {
            return false;
        }
        let cap = 1usize << self.shift;
        self.blocks.len() == rows.div_ceil(cap)
            && self.blocks.iter().enumerate().all(|(i, block)| {
                let count = (rows - i * cap).min(cap);
                count.checked_mul(width) == Some(block.len())
            })
    }

    fn bytes(&self) -> usize {
        self.blocks.capacity() * size_of::<Vec<T>>()
            + self.blocks.iter().map(Vec::capacity).sum::<usize>() * size_of::<T>()
    }
}

/// An append-only HNSW, flat or SQ4 index. Store unit vectors and use unit queries.
///
/// Document ids must be strictly increasing. An id can be skipped when a document has
/// no embedding. Build under exclusive access, then search using shared references.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VectorIndex {
    dim: usize,
    m: usize,
    ef_construction: usize,
    ids: Vec<u32>,
    data: Pages<f32>,
    // Fixed 2*m slots per row at level 0. Upper levels have m slots and are
    // present only on promoted rows. Unused slots contain NONE.
    base: Pages<u32>,
    upper: Vec<u32>,
    // Prefix sums of promoted levels, in units of whole m-slot lists.
    offsets: Vec<u32>,
    entry: u32,
    // Derived acceleration data. No format change to existing WALs or snapshots.
    #[serde(skip)]
    codes: Option<Box<sq4::Codes>>,
}

impl VectorIndex {
    pub fn new(dim: usize) -> Self {
        Self::with_params(dim, 16, 100)
    }

    /// Larger m increases graph density and memory. ef_construction is the
    /// number of neighbors considered during insertion and must be at least m.
    /// With both values zero no graph is built and every vector search is exact.
    pub fn with_params(dim: usize, m: usize, ef_construction: usize) -> Self {
        assert!(
            (m == 0 && matches!(ef_construction, 0 | 4)) || (2..=MAX_M).contains(&m),
            "expected m in 2..=64, flat (0,0) or SQ4 (0,4)"
        );
        assert!(ef_construction >= m, "ef_construction must be at least m");
        Self {
            dim,
            m,
            ef_construction,
            ids: vec![],
            data: Pages::new(dim),
            base: Pages::new(m * 2),
            upper: vec![],
            offsets: vec![0],
            entry: NONE,
            codes: None,
        }
    }

    pub(crate) fn warm_codes(&mut self) {
        if self.m == 0
            && self.ef_construction == 4
            && self.len() >= sq4::TRAIN
            && self.codes.is_none()
            && sq4::supported()
        {
            self.codes = Some(Box::new(sq4::Codes::build(self)));
        }
    }

    pub fn len(&self) -> usize {
        self.ids.len()
    }

    pub fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Reserve storage for an upcoming batch. New pages are allocated on first use.
    pub fn reserve(&mut self, additional: usize) {
        self.ids.reserve(additional);
        self.data.reserve(self.len(), self.dim, additional);
        if self.m != 0 {
            self.base.reserve(self.len(), 2 * self.m, additional);
            self.offsets.reserve(additional);
        }
    }

    /// Heap allocation of this index. Excludes per-thread search scratch buffers.
    pub fn estimated_bytes(&self) -> usize {
        self.data.bytes()
            + self.base.bytes()
            + self.codes.as_ref().map_or(0, |c| c.bytes())
            + (self.ids.capacity() + self.offsets.capacity() + self.upper.capacity())
                * size_of::<u32>()
    }

    fn row_for(&self, id: u32) -> Option<u32> {
        let relative = id.checked_sub(*self.ids.first()?)? as usize;
        let row = if self.ids.get(relative) == Some(&id) {
            relative
        } else {
            self.ids.binary_search(&id).ok()?
        };
        Some(row as u32)
    }

    pub fn get(&self, id: u32) -> Option<&[f32]> {
        self.row_for(id).map(|row| self.vector(row))
    }

    pub fn similarity(&self, id: u32, normalized: &[f32]) -> Option<f32> {
        self.get(id).map(|v| cosine(v, normalized))
    }

    /// Append one unit vector. The id must exceed all previous ids in this index.
    pub fn insert(&mut self, id: u32, normalized: &[f32]) {
        assert!(
            self.dim > 0 && normalized.len() == self.dim,
            "vector dimension mismatch"
        );
        assert!(
            self.ids.last().is_none_or(|&last| id > last),
            "ids must increase"
        );
        assert!(self.len() < NONE as usize, "vector row capacity exceeded");
        let row = self.len() as u32;
        if self.m == 0 {
            self.data
                .append_block(row, self.dim)
                .extend_from_slice(normalized);
            self.ids.push(id);
            if let Some(codes) = &mut self.codes {
                codes.push(row as usize, normalized);
            } else if self.ef_construction == 4 {
                self.warm_codes();
            }
            return;
        }
        let height = self.sample_height(row);
        let next = self.offsets[row as usize]
            .checked_add(height as u32)
            .expect("upper graph overflow");
        self.data
            .append_block(row, self.dim)
            .extend_from_slice(normalized);
        self.ids.push(id);
        self.offsets.push(next);
        let base = self.base.append_block(row, self.m * 2);
        base.resize(base.len() + self.m * 2, NONE);
        self.upper.resize(next as usize * self.m, NONE);
        if self.entry == NONE {
            self.entry = row;
            return;
        }
        let top = self.height(self.entry);
        let mut seed = self.score(self.entry, normalized);
        for level in (height + 1..=top).rev() {
            seed = self.descend(normalized, seed, level);
        }
        SCRATCH.with_borrow_mut(|scratch| {
            for level in (0..=height.min(top)).rev() {
                self.search_layer(normalized, seed, level, self.ef_construction, &[], scratch);
                scratch.ordered.clear();
                while let Some(Reverse(candidate)) = scratch.best.pop() {
                    scratch.ordered.push(candidate);
                }
                scratch.ordered.reverse();
                seed = scratch.ordered[0];
                self.select(&scratch.ordered, self.m, &mut scratch.selected);
                let selected = &scratch.selected;
                self.links_mut(row, level)[..selected.len()].copy_from_slice(selected);
                for &neighbor in selected {
                    self.connect_back(
                        neighbor,
                        row,
                        level,
                        &mut scratch.reverse,
                        &mut scratch.pruned,
                    );
                }
            }
        });
        if height > top {
            self.entry = row;
        }
    }

    /// Whether this search will use the contiguous exact scan instead of HNSW.
    /// The conservative crossover depends on vector width and graph fan-out.
    pub fn prefers_exact(&self, k: usize, ef: usize) -> bool {
        if self.m == 0 {
            return self.codes.is_none() || self.len() <= ef.max(k).saturating_mul(8);
        }
        let factor = match self.dim {
            0..=64 => 6,
            65..=128 => 5,
            129..=256 => 3,
            _ => 2,
        };
        let ratio = (self.m * factor).clamp(8, 96);
        self.len() <= ef.max(k).saturating_mul(ratio).max(256)
    }

    /// Approximate top-k. ef controls search breadth and is raised to k if needed.
    /// A wide search over a small graph uses an exact, contiguous scan.
    pub fn search(&self, normalized: &[f32], k: usize, ef: usize) -> Vec<(u32, f32)> {
        self.search_with_seeds(normalized, k, ef, &[])
    }

    /// Also start graph traversal from document ids supplied by lexical, clue,
    /// link or time retrieval. Missing or repeated ids are ignored. Seeds earn
    /// no score bonus and compete on exactly the same cosine as all other rows.
    pub fn search_with_seeds(
        &self,
        normalized: &[f32],
        k: usize,
        ef: usize,
        seeds: &[u32],
    ) -> Vec<(u32, f32)> {
        if k == 0 || self.is_empty() {
            return Vec::new();
        }
        assert_eq!(normalized.len(), self.dim, "vector dimension mismatch");
        let ef = ef.max(k).min(self.len());
        if self.prefers_exact(k, ef) {
            return self.exact(normalized, k);
        }
        if let Some(codes) = &self.codes {
            let mut rows = codes.shortlist(normalized, self.len(), ef);
            if !seeds.is_empty() {
                rows.extend(seeds.iter().filter_map(|&id| self.row_for(id)));
                rows.sort_unstable();
                rows.dedup();
            }
            return self.rerank(normalized, k, rows);
        }
        let mut seed = self.score(self.entry, normalized);
        for level in (1..=self.height(self.entry)).rev() {
            seed = self.descend(normalized, seed, level);
        }
        SCRATCH.with_borrow_mut(|scratch| {
            self.search_layer(normalized, seed, 0, ef, seeds, scratch);
            // Identical vectors can collapse the reachable part of the graph.
            // Never return a short page if a contiguous scan can fill it.
            if scratch.best.len() < k {
                return self.exact(normalized, k);
            }
            self.results(&mut scratch.best, k)
        })
    }

    pub(crate) fn shortlists(&self, queries: &[(&[f32], usize)]) -> Option<Vec<Vec<u32>>> {
        self.codes
            .as_ref()
            .map(|codes| codes.shortlists(queries, self.len()))
    }

    pub(crate) fn rerank(&self, normalized: &[f32], k: usize, rows: Vec<u32>) -> Vec<(u32, f32)> {
        let mut best = BinaryHeap::with_capacity(k);
        for row in rows {
            let c = self.score(row, normalized);
            if best.len() < k {
                best.push(Reverse(c));
            } else if c > best.peek().unwrap().0 {
                *best.peek_mut().unwrap() = Reverse(c);
            }
        }
        self.results(&mut best, k)
    }

    /// Exact exhaustive top-k, ordered by decreasing cosine then increasing id.
    pub fn exact(&self, normalized: &[f32], k: usize) -> Vec<(u32, f32)> {
        if k == 0 || self.is_empty() {
            return Vec::new();
        }
        assert_eq!(normalized.len(), self.dim, "vector dimension mismatch");
        let k = k.min(self.len());
        #[cfg(target_arch = "x86_64")]
        if use_avx(self.dim) {
            // SAFETY: features are checked once per scan and every row has dim elements.
            return unsafe { self.exact_avx(normalized, k) };
        }
        self.exact_kernel(normalized, k, portable_dot)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx,fma")]
    unsafe fn exact_avx(&self, query: &[f32], k: usize) -> Vec<(u32, f32)> {
        // SAFETY: this whole kernel runs with AVX/FMA enabled on equal-length slices.
        self.exact_kernel(query, k, |a, b| unsafe { dot_avx(a, b) })
    }

    #[inline(always)]
    fn exact_kernel(
        &self,
        normalized: &[f32],
        k: usize,
        product: impl Fn(&[f32], &[f32]) -> f32,
    ) -> Vec<(u32, f32)> {
        let mut best: BinaryHeap<Reverse<Candidate>> = BinaryHeap::with_capacity(k);
        let mut row = 0;
        for page in &self.data.blocks {
            for vector in page.chunks_exact(self.dim) {
                let c = Candidate {
                    row,
                    score: product(normalized, vector).clamp(-1.0, 1.0),
                };
                row += 1;
                if best.len() < k {
                    best.push(Reverse(c));
                } else if c > best.peek().unwrap().0 {
                    *best.peek_mut().unwrap() = Reverse(c);
                }
            }
        }
        self.results(&mut best, k)
    }

    fn results(&self, best: &mut BinaryHeap<Reverse<Candidate>>, k: usize) -> Vec<(u32, f32)> {
        while best.len() > k {
            best.pop();
        }
        let mut results = Vec::with_capacity(best.len());
        while let Some(Reverse(c)) = best.pop() {
            results.push((self.ids[c.row as usize], c.score));
        }
        results.reverse();
        results
    }

    #[inline]
    fn vector(&self, row: u32) -> &[f32] {
        self.data.get(row, self.dim)
    }

    #[inline]
    fn score(&self, row: u32, query: &[f32]) -> Candidate {
        Candidate {
            row,
            score: cosine(self.vector(row), query),
        }
    }

    // Stateless SplitMix64 makes layer placement independent of insertion batches,
    // snapshot boundaries, and external document ids.
    fn sample_height(&self, row: u32) -> usize {
        let mut x = u64::from(row).wrapping_add(0x9e3779b97f4a7c15);
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
        x ^= x >> 31;
        let mut height = 0;
        while height < MAX_HEIGHT && x.is_multiple_of(self.m as u64) {
            height += 1;
            x /= self.m as u64;
        }
        height
    }

    fn height(&self, row: u32) -> usize {
        let i = row as usize;
        (self.offsets[i + 1] - self.offsets[i]) as usize
    }

    #[inline]
    fn links(&self, row: u32, level: usize) -> &[u32] {
        if level == 0 {
            self.base.get(row, self.m * 2)
        } else {
            let start = (self.offsets[row as usize] as usize + level - 1) * self.m;
            &self.upper[start..start + self.m]
        }
    }

    fn links_mut(&mut self, row: u32, level: usize) -> &mut [u32] {
        if level == 0 {
            self.base.get_mut(row, self.m * 2)
        } else {
            let start = (self.offsets[row as usize] as usize + level - 1) * self.m;
            &mut self.upper[start..start + self.m]
        }
    }

    fn descend(&self, query: &[f32], mut seed: Candidate, level: usize) -> Candidate {
        loop {
            let current = seed;
            for &neighbor in self.links(current.row, level) {
                if neighbor == NONE {
                    break;
                }
                seed = seed.max(self.score(neighbor, query));
            }
            if seed == current {
                return seed;
            }
        }
    }

    fn search_layer(
        &self,
        query: &[f32],
        seed: Candidate,
        level: usize,
        ef: usize,
        seeds: &[u32],
        scratch: &mut Scratch,
    ) {
        let Scratch {
            visited,
            frontier,
            best,
            ..
        } = scratch;
        visited.start(self.len());
        visited.first_visit(seed.row);
        frontier.clear();
        frontier.push(seed);
        best.clear();
        best.push(Reverse(seed));
        for &id in seeds {
            if let Some(row) = self.row_for(id)
                && visited.first_visit(row)
            {
                offer(frontier, best, ef, self.score(row, query));
            }
        }
        let mut pending = [(0u32, &[][..]); MAX_M * 2];
        while let Some(current) = frontier.pop() {
            if best.len() == ef && current < best.peek().unwrap().0 {
                break;
            }
            let mut count = 0;
            for &neighbor in self.links(current.row, level) {
                if neighbor == NONE {
                    break;
                }
                if visited.first_visit(neighbor) {
                    let v = self.vector(neighbor);
                    pending[count] = (neighbor, v);
                    count += 1;
                    #[cfg(target_arch = "x86_64")]
                    {
                        use std::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
                        let ptr = v.as_ptr();
                        // SAFETY: vector() returned an in-bounds, nonempty slice.
                        unsafe {
                            _mm_prefetch::<_MM_HINT_T0>(ptr.cast());
                            if v.len() > 32 {
                                _mm_prefetch::<_MM_HINT_T0>(ptr.add(32).cast());
                            }
                        }
                    }
                }
            }
            for &(row, vector) in &pending[..count] {
                offer(
                    frontier,
                    best,
                    ef,
                    Candidate {
                        row,
                        score: cosine(vector, query),
                    },
                );
            }
        }
    }

    // Diversify links: if an already selected point is closer to a candidate
    // than the center, that point can usually route us to the candidate.
    fn select(&self, ordered: &[Candidate], limit: usize, selected: &mut Vec<u32>) {
        selected.clear();
        if ordered.len() <= limit {
            selected.extend(ordered.iter().map(|c| c.row));
            return;
        }
        for candidate in ordered {
            let v = self.vector(candidate.row);
            // Do not spend every slot on duplicates of a single neighbor. A
            // later, distinct cluster must be able to create a reverse edge.
            if selected.iter().all(|&row| {
                let sim = cosine(v, self.vector(row));
                sim <= candidate.score && sim < 0.999_999_5
            }) {
                selected.push(candidate.row);
                if selected.len() == limit {
                    return;
                }
            }
        }
        // Preserve local connectivity on nearly collinear data or tight clusters.
        let minimum = limit / 2;
        if selected.len() < minimum {
            for candidate in ordered {
                if !selected.contains(&candidate.row) {
                    selected.push(candidate.row);
                    if selected.len() == minimum {
                        return;
                    }
                }
            }
        }
    }

    fn connect_back(
        &mut self,
        center: u32,
        row: u32,
        level: usize,
        candidates: &mut Vec<Candidate>,
        pruned: &mut Vec<u32>,
    ) {
        let links = self.links(center, level);
        if let Some(slot) = links.iter().position(|&r| r == NONE) {
            self.links_mut(center, level)[slot] = row;
            return;
        }
        let limit = links.len();
        let query = self.vector(center);
        candidates.clear();
        candidates.extend(links.iter().map(|&r| self.score(r, query)));
        candidates.push(self.score(row, query));
        candidates.sort_unstable_by(|a, b| b.cmp(a));
        self.select(candidates, limit, pruned);
        let links = self.links_mut(center, level);
        links[..pruned.len()].copy_from_slice(pruned);
        links[pruned.len()..].fill(NONE);
    }

    /// Validate graph layout, connection bounds, id order and numeric data after loading.
    pub fn is_valid(&self) -> bool {
        let n = self.len();
        if (n != 0 && self.dim == 0)
            || !self.data.valid_shape(n, self.dim)
            || self.ids.windows(2).any(|w| w[0] >= w[1])
            || self.data.blocks.iter().any(|page| {
                page.chunks_exact(self.dim).any(|v| {
                    // A range test also rejects NaN and infinite components.
                    !(0.999..=1.001).contains(&dot(v, v))
                })
            })
        {
            return false;
        }
        if self.m == 0 {
            return matches!(self.ef_construction, 0 | 4)
                && self.entry == NONE
                && self.base.valid_shape(0, 0)
                && self.upper.is_empty()
                && self.offsets == [0];
        }
        if !(2..=MAX_M).contains(&self.m)
            || self.ef_construction < self.m
            || (n > 0 && self.entry as usize >= n)
            || (n == 0 && self.entry != NONE)
            || !self.base.valid_shape(n, self.m * 2)
            || self.offsets.len() != n + 1
            || self.offsets[0] != 0
            || (self.offsets[n] as usize).checked_mul(self.m) != Some(self.upper.len())
            || self
                .offsets
                .windows(2)
                .any(|w| w[0] > w[1] || (w[1] - w[0]) as usize > MAX_HEIGHT)
        {
            return false;
        }
        for i in 0..n {
            let row = i as u32;
            let height = self.height(row);
            if height > self.height(self.entry) {
                return false;
            }
            for level in 0..=height {
                let mut ended = false;
                for &neighbor in self.links(row, level) {
                    if neighbor == NONE {
                        ended = true;
                    } else if ended
                        || neighbor == row
                        || neighbor as usize >= n
                        || (level > 0 && self.height(neighbor) < level)
                    {
                        return false;
                    }
                }
            }
        }
        true
    }
}

#[inline]
fn offer(
    frontier: &mut BinaryHeap<Candidate>,
    best: &mut BinaryHeap<Reverse<Candidate>>,
    ef: usize,
    candidate: Candidate,
) {
    if best.len() < ef {
        best.push(Reverse(candidate));
        frontier.push(candidate);
    } else if candidate > best.peek().unwrap().0 {
        *best.peek_mut().unwrap() = Reverse(candidate);
        frontier.push(candidate);
    }
}

#[inline]
fn cosine(a: &[f32], b: &[f32]) -> f32 {
    dot(a, b).clamp(-1.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn paged_store_can_resume_from_a_partial_last_page() {
        let width = 4096;
        let mut pages = Pages::<u32>::new(width);
        let cap = 1usize << pages.shift;
        pages.reserve(0, width, cap - 7);
        for row in 0..cap - 7 {
            let data = pages.append_block(row as u32, width);
            data.resize(data.len() + width, row as u32);
        }
        let mut loaded: Pages<u32> =
            bincode::deserialize(&bincode::serialize(&pages).unwrap()).unwrap();
        assert!(loaded.valid_shape(cap - 7, width));
        for row in cap - 7..=cap {
            let data = loaded.append_block(row as u32, width);
            data.resize(data.len() + width, row as u32);
        }
        assert!(loaded.valid_shape(cap + 1, width));
        assert_eq!(loaded.blocks.len(), 2);
        assert_eq!(loaded.blocks[0].capacity(), cap * width);
        assert_eq!(loaded.get((cap - 1) as u32, width)[0], (cap - 1) as u32);
        loaded.get_mut(cap as u32, width)[0] = 42;
        assert_eq!(loaded.get(cap as u32, width)[0], 42);
        loaded.blocks[0].pop();
        assert!(!loaded.valid_shape(cap + 1, width));
    }

    #[test]
    fn reject_invalid_snapshot_shape_and_edges() {
        let mut idx = VectorIndex::new(2);
        idx.insert(0, &[1., 0.]);
        idx.insert(1, &[0., 1.]);
        assert!(idx.is_valid());
        idx.base.get_mut(0, idx.m * 2)[0] = 42;
        assert!(!idx.is_valid());
        idx.base.get_mut(0, idx.m * 2)[0] = 1;
        idx.data.get_mut(0, 2)[0] = f32::NAN;
        assert!(!idx.is_valid());
        idx.data.get_mut(0, 2)[0] = 1.;
        idx.data.shift = u32::MAX;
        assert!(!idx.is_valid());
    }
}
