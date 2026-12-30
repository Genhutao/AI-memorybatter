//! 8-row dot products. The caller checks AVX2 and, separately, AVX-VNNI.
//! We keep the signed query separate and unpack the two unsigned nibbles
//! without expanding the database into an intermediate byte matrix.
use super::{Block, Candidate, Codes, offer};
use std::arch::x86_64::*;
use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::ops::Range;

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

impl Codes {
    /// Stream a tile through all queries while it is still hot in private cache.
    /// This uses the same arithmetic and global row order as a single scan.
    #[target_feature(enable = "avx2")]
    pub(super) fn scan_queries(
        &self,
        requests: &[(&[f32], usize)],
        n: usize,
        vnni: bool,
    ) -> Vec<Vec<u32>> {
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
        let tile = if jobs.len() == 1 {
            stripes.max(1)
        } else {
            (192 * 1024 / (32 * (self.width + 1))).max(1)
        };
        let vnni = vnni && is_x86_feature_detected!("avxvnni");
        for start in (0..stripes).step_by(tile) {
            let end = (start + tile).min(stripes);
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
        jobs.into_iter()
            .map(|job| job.best.into_iter().map(|Reverse(c)| c.row).collect())
            .collect()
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
