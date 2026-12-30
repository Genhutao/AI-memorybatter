//! Optional acceleration for ordered intersections of frequent, dense clues.
//! The original sorted postings remain authoritative when a bitmap is absent.

use ahash::AHashMap;
use serde::{Deserialize, Serialize};

const MIN_POSTINGS: usize = 128;
const PROMOTE_PER_WORD: usize = 4;
const RETAIN_PER_WORD: usize = 3;

#[derive(Default, Serialize, Deserialize)]
pub(crate) struct ClueBitmaps {
    dense: AHashMap<u32, Bitmap>,
}

#[derive(Serialize, Deserialize)]
struct Bitmap {
    // No leading words for records written before a clue's first occurrence.
    first: u32,
    words: Vec<u64>,
}

impl Bitmap {
    fn end(&self) -> u32 {
        self.first + self.words.len() as u32
    }

    fn range(&self, start: u32, end: u32) -> &[u64] {
        &self.words[(start - self.first) as usize..(end - self.first) as usize]
    }

    fn mark(&mut self, row: u32) {
        let at = ((row >> 6) - self.first) as usize;
        if at >= self.words.len() {
            let cap = self.words.capacity();
            if at >= cap {
                // At least 3 posting IDs per required word. A 1.5x growth
                // factor keeps the requested word capacity within 4 bytes/ID.
                let target = (cap + cap / 2).max(at + 1);
                self.words.reserve_exact(target - self.words.len());
            }
            self.words.resize(at + 1, 0);
        }
        self.words[at] |= 1 << (row & 63);
    }
}

#[inline]
fn emit(block: u32, mut bits: u64, visit: &mut impl FnMut(u32) -> bool) -> bool {
    while bits != 0 {
        let bit = 63 - bits.leading_zeros();
        if !visit((block << 6) | bit) {
            return false;
        }
        bits ^= 1 << bit;
    }
    true
}

impl ClueBitmaps {
    /// Called after appending one row to a strictly increasing posting list.
    pub(crate) fn update(&mut self, term: u32, posting: &[u32]) {
        if posting.len() < MIN_POSTINGS {
            return;
        }
        let last = posting[posting.len() - 1];
        let first = posting[0] >> 6;
        let words = ((last >> 6) - first) as usize + 1;
        // Test the span before growing a bitmap, even after a large ID gap.
        // Re-promotion after eviction needs at least 1/3 more occurrences.
        if words * RETAIN_PER_WORD > posting.len() {
            self.dense.remove(&term);
        } else if let Some(bitmap) = self.dense.get_mut(&term) {
            bitmap.mark(last);
        } else if words * PROMOTE_PER_WORD <= posting.len() {
            let mut bitmap = Bitmap {
                first,
                words: vec![0; words],
            };
            for &row in posting {
                bitmap.mark(row);
            }
            self.dense.insert(term, bitmap);
        }
    }

    /// Visit the exact intersection in descending row order. A false result
    /// requests a postings fallback and guarantees that no callback ran.
    /// A false callback stops the scan and still counts as a successful plan.
    pub(crate) fn intersection(&self, terms: &[u32], mut visit: impl FnMut(u32) -> bool) -> bool {
        let Some(first) = terms.first().and_then(|term| self.dense.get(term)) else {
            return false;
        };
        let mut stack = [first; 8];
        let mut heap;
        let lists = if terms.len() <= stack.len() {
            &mut stack[..terms.len()]
        } else {
            heap = vec![first; terms.len()];
            &mut heap[..]
        };
        let mut start = first.first;
        let mut end = first.end();
        for (slot, term) in lists[1..].iter_mut().zip(&terms[1..]) {
            let Some(bitmap) = self.dense.get(term) else {
                return false;
            };
            start = start.max(bitmap.first);
            end = end.min(bitmap.end());
            *slot = bitmap;
        }
        if start >= end {
            return true;
        }

        // The two-clue hot path can zip aligned slices without index checks.
        if let [left, right] = &*lists {
            let a = left.range(start, end);
            let b = right.range(start, end);
            for (i, (&x, &y)) in a.iter().zip(b).enumerate().rev() {
                if !emit(start + i as u32, x & y, &mut visit) {
                    break;
                }
            }
        } else {
            for block in (start..end).rev() {
                let mut mask = u64::MAX;
                for list in &*lists {
                    mask &= list.words[(block - list.first) as usize];
                    if mask == 0 {
                        break;
                    }
                }
                if !emit(block, mask, &mut visit) {
                    break;
                }
            }
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn index(bits: &mut ClueBitmaps, term: u32, ids: &[u32]) {
        for n in 1..=ids.len() {
            bits.update(term, &ids[..n]);
            if let Some(b) = bits.dense.get(&term) {
                assert!(b.words.capacity() * 8 <= n * 4);
            }
        }
    }

    fn collect(bits: &ClueBitmaps, terms: &[u32], limit: usize) -> Option<Vec<u32>> {
        let mut rows = Vec::new();
        let used = bits.intersection(terms, |id| {
            rows.push(id);
            rows.len() < limit
        });
        assert!(used || rows.is_empty());
        used.then_some(rows)
    }

    #[test]
    fn missing_or_sparse_terms_do_not_allocate_or_visit() {
        let mut bits = ClueBitmaps::default();
        index(
            &mut bits,
            0,
            &(0..MIN_POSTINGS as u32 - 1).collect::<Vec<_>>(),
        );
        index(
            &mut bits,
            1,
            &(0..1_000_000).step_by(1000).collect::<Vec<_>>(),
        );
        assert_eq!(bits.dense.capacity(), 0);
        assert_eq!(collect(&bits, &[], 10), None);
        assert_eq!(collect(&bits, &[0, 1], 10), None);
        index(&mut bits, 2, &(0..500).collect::<Vec<_>>());
        index(&mut bits, 3, &(1000..1400).collect::<Vec<_>>());
        assert_eq!(collect(&bits, &[2, 3], 10), Some(Vec::new()));
        assert_eq!(collect(&bits, &[2, 3, 1], 10), None);
        assert_eq!(collect(&bits, &[2, 0], 10), None);
    }

    #[test]
    fn descending_offsets_boundaries_duplicates_and_early_stop() {
        let mut bits = ClueBitmaps::default();
        let a = (3..4000).step_by(2).collect::<Vec<_>>();
        let b = (268..3011).step_by(3).collect::<Vec<_>>();
        let c = (471..5000).step_by(5).collect::<Vec<_>>();
        index(&mut bits, 1, &a);
        index(&mut bits, 2, &b);
        index(&mut bits, 3, &c);
        for terms in [
            &[1][..],
            &[1, 2],
            &[2, 1],
            &[2, 3],
            &[1, 2, 3],
            &[3, 2, 1, 2, 3, 1, 3, 3, 2, 1],
        ] {
            let lists = [&a, &b, &c];
            let expected: Vec<_> = (0..5000)
                .rev()
                .filter(|id| {
                    terms
                        .iter()
                        .all(|term| lists[*term as usize - 1].binary_search(id).is_ok())
                })
                .collect();
            assert_eq!(collect(&bits, terms, usize::MAX), Some(expected.clone()));
            assert_eq!(collect(&bits, terms, 7), Some(expected[..7].to_owned()));
        }
        let mut called = 0;
        assert!(bits.intersection(&[1, 2], |_| {
            called += 1;
            false
        }));
        assert_eq!(called, 1);
    }

    #[test]
    fn large_gap_evicts_then_rebuilds_without_losing_old_ids() {
        let mut bits = ClueBitmaps::default();
        let mut ids = (0..256).collect::<Vec<_>>();
        index(&mut bits, 1, &ids);
        assert!(bits.dense.contains_key(&1));
        ids.push(100_000);
        bits.update(1, &ids);
        assert!(!bits.dense.contains_key(&1));
        for row in 100_001..110_000 {
            ids.push(row);
            bits.update(1, &ids);
        }
        ids.reverse();
        assert_eq!(collect(&bits, &[1], usize::MAX), Some(ids));
    }

    #[test]
    fn snapshot_and_append_near_maximum_row_id() {
        let mut bits = ClueBitmaps::default();
        let mut ids = (u32::MAX - 1000..u32::MAX).collect::<Vec<_>>();
        index(&mut bits, 1, &ids);
        assert!(bits.dense[&1].words.len() <= 16);
        let bytes = bincode::serialize(&bits).unwrap();
        let mut bits: ClueBitmaps = bincode::deserialize(&bytes).unwrap();
        ids.push(u32::MAX);
        bits.update(1, &ids);
        ids.reverse();
        assert_eq!(collect(&bits, &[1, 1], usize::MAX), Some(ids));
    }

    #[test]
    fn timed_two_term_probe() {
        use std::{hint::black_box, time::Instant};
        let mut bits = ClueBitmaps::default();
        index(&mut bits, 1, &(0..100_000).step_by(7).collect::<Vec<_>>());
        index(&mut bits, 2, &(0..100_000).step_by(11).collect::<Vec<_>>());
        let started = Instant::now();
        for _ in 0..2_000 {
            let mut count = 0;
            assert!(bits.intersection(black_box(&[1, 2]), |row| {
                black_box(row);
                count += 1;
                count < 10
            }));
            assert_eq!(count, 10);
        }
        eprintln!(
            "clue bitmap mean {:.3} us/query",
            started.elapsed().as_secs_f64() * 500.0
        );
    }
}
