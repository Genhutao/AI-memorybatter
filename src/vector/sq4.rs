//! Centered 4-bit scalar quantization for broad visual neighborhoods.
//! Eight rows share a stripe. Each 32-byte block contains eight features in
//! four bytes per row. The float vectors remain authoritative for reranking.
use super::{Candidate, VectorIndex};
use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::sync::Arc;

pub(super) const TRAIN: usize = 1024;

#[cfg(target_arch = "x86_64")]
mod x86;

#[derive(Debug, Clone, Copy)]
#[repr(C, align(32))]
struct Block([u8; 32]);

#[derive(Debug)]
pub(super) struct Codes {
    data: Arc<Packed>,
    #[cfg(target_arch = "x86_64")]
    workers: std::sync::OnceLock<Arc<x86::Pool>>,
}

impl Clone for Codes {
    fn clone(&self) -> Self {
        Self::from_packed(Arc::clone(&self.data))
    }
}

#[derive(Debug, Clone)]
struct Packed {
    mean: Vec<f32>,
    blocks: Vec<Block>,
    scales: Vec<[f32; 8]>,
    width: usize,
}

pub(super) fn supported() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        is_x86_feature_detected!("avx2")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

impl Codes {
    fn from_packed(data: Arc<Packed>) -> Self {
        Self {
            data,
            #[cfg(target_arch = "x86_64")]
            workers: std::sync::OnceLock::new(),
        }
    }

    pub(super) fn build(index: &VectorIndex) -> Self {
        // Use a bounded, reproducible sample. No fit on the query set. Centering
        // database vectors only subtracts a query-dependent constant from scores.
        let count = index.len().min(TRAIN);
        let mut mean = vec![0.; index.dim];
        for i in 0..count {
            for (s, &x) in mean.iter_mut().zip(index.vector(i as u32)) {
                *s += x;
            }
        }
        for x in &mut mean {
            *x /= count as f32;
        }
        let width = index.dim.div_ceil(8);
        let stripes = index.len().div_ceil(8);
        let mut result = Packed {
            mean,
            blocks: Vec::with_capacity(stripes * width),
            scales: Vec::with_capacity(stripes),
            width,
        };
        for i in 0..index.len() {
            result.push(i, index.vector(i as u32));
        }
        Self::from_packed(Arc::new(result))
    }

    pub(super) fn bytes(&self) -> usize {
        self.data.mean.capacity() * 4
            + self.data.blocks.capacity() * 32
            + self.data.scales.capacity() * 32
    }

    pub(super) fn push(&mut self, row: usize, source: &[f32]) {
        Arc::make_mut(&mut self.data).push(row, source);
    }

    pub(super) fn shortlist(&self, query: &[f32], n: usize, count: usize) -> Vec<u32> {
        self.shortlists(&[(query, count)], n).pop().unwrap()
    }

    pub(super) fn shortlists(&self, requests: &[(&[f32], usize)], n: usize) -> Vec<Vec<u32>> {
        #[cfg(target_arch = "x86_64")]
        if supported() {
            // SAFETY: AVX2 was checked above. Only private padded data is scanned.
            return unsafe { self.scan_queries(requests, n, true) };
        }
        requests
            .iter()
            .map(|&(query, count)| {
                let (packed, correction) = self.data.query(query);
                let mut best = BinaryHeap::with_capacity(count);
                self.data.scalar(&packed, correction, n, count, &mut best);
                best.into_iter().map(|Reverse(c)| c.row).collect()
            })
            .collect()
    }
}

impl Packed {
    fn push(&mut self, row: usize, source: &[f32]) {
        let lane = row % 8;
        if lane == 0 {
            self.scales.push([0.0; 8]);
            self.blocks
                .resize(self.blocks.len() + self.width, Block([0x88; 32]));
        }
        let max = source
            .iter()
            .zip(&self.mean)
            .fold(0.0_f32, |a, (&x, &m)| a.max((x - m).abs()));
        if max < f32::MIN_POSITIVE * 8.0 {
            return;
        }
        self.scales[row / 8][lane] = max / 7.0;
        let inv = 7.0 / max;
        let stripe = &mut self.blocks[row / 8 * self.width..][..self.width];
        for (i, (&x, &m)) in source.iter().zip(&self.mean).enumerate() {
            let nibble = (((x - m) * inv).round().clamp(-7., 7.) as i8 + 8) as u8;
            let b = &mut stripe[i / 8].0[4 * lane + i % 4];
            *b = if i % 8 < 4 {
                (*b & 0xf0) | nibble
            } else {
                (*b & 0x0f) | (nibble << 4)
            };
        }
    }

    fn query(&self, query: &[f32]) -> (Vec<[i8; 8]>, i32) {
        let mut packed = vec![[0; 8]; self.width];
        let peak = query.iter().fold(0.0_f32, |a, &b| a.max(b.abs()));
        let factor = if peak > 0. { 127. / peak } else { 0. };
        let mut correction = 0_i32;
        for (i, &q) in query.iter().enumerate() {
            let value = (q * factor).round().clamp(-127., 127.) as i8;
            packed[i / 8][i % 8] = value;
            correction += 8 * i32::from(value);
        }
        (packed, correction)
    }

    fn scalar(
        &self,
        query: &[[i8; 8]],
        correction: i32,
        n: usize,
        count: usize,
        best: &mut BinaryHeap<Reverse<Candidate>>,
    ) {
        for (group, (blocks, scales)) in self
            .blocks
            .chunks_exact(self.width)
            .zip(&self.scales)
            .enumerate()
        {
            for (lane, &scale) in scales.iter().enumerate() {
                let row = group * 8 + lane;
                if row >= n {
                    return;
                }
                let mut dot = -correction;
                for (block, q) in blocks.iter().zip(query) {
                    for i in 0..4 {
                        let b = block.0[lane * 4 + i];
                        dot += i32::from(b & 15) * i32::from(q[i])
                            + i32::from(b >> 4) * i32::from(q[i + 4]);
                    }
                }
                offer(best, count, row, dot as f32 * scale)
            }
        }
    }
}

#[inline]
fn offer(best: &mut BinaryHeap<Reverse<Candidate>>, count: usize, row: usize, score: f32) {
    let value = Candidate {
        row: row as u32,
        score,
    };
    if best.len() < count {
        best.push(Reverse(value))
    } else if value > best.peek().unwrap().0 {
        *best.peek_mut().unwrap() = Reverse(value)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vector::normalize;

    #[test]
    fn avx2_and_scalar_agree_on_odd_widths_and_partial_stripes() {
        for d in [1, 3, 7, 8, 9, 30, 127, 192, 207, 256, 527, 16384] {
            let mut index = VectorIndex::with_params(d, 0, 0);
            for row in 0..39 {
                let mut vector: Vec<_> = (0..d)
                    .map(|j| (((row * 457 + j * 17 + j * row * 13) % 113) as f32) - 56.25)
                    .collect();
                assert!(normalize(&mut vector));
                index.insert(row as u32, &vector);
            }
            let codes = Codes::build(&index);
            for v in [&vec![1.0; d][..], &vec![-1.0; d][..], index.vector(23)] {
                let (packed, correction) = codes.data.query(v);
                for count in [1, 5, 32, 39] {
                    let mut heap = BinaryHeap::new();
                    codes
                        .data
                        .scalar(&packed, correction, index.len(), count, &mut heap);
                    let mut reference: Vec<_> = heap.into_iter().map(|Reverse(c)| c.row).collect();
                    let mut got = codes.shortlist(v, index.len(), count);
                    reference.sort_unstable();
                    got.sort_unstable();
                    assert_eq!(reference, got, "width={d}");
                    // Test AVX2 independently on machines which dispatch to VNNI.
                    #[cfg(target_arch = "x86_64")]
                    if supported() {
                        // SAFETY: runtime AVX2 check above, private padded storage.
                        let mut rows =
                            unsafe { codes.scan_queries(&[(v, count)], index.len(), false) }
                                .pop()
                                .unwrap();
                        rows.sort_unstable();
                        assert_eq!(rows, reference, "width={d}");
                    }
                }
            }
        }
    }
}
