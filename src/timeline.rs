//! An append-only event clock. In-order events need just one contiguous i64.
//! A backfilled event goes into an ordered spill, without rebuilding history.
use serde::{Deserialize, Serialize};
use std::{
    cmp::Reverse,
    collections::BTreeMap,
    ops::{
        Bound::{Excluded, Included, Unbounded},
        Range,
    },
};

#[derive(Default, Serialize, Deserialize)]
pub(crate) struct Timeline {
    times: Vec<i64>,
    // Before the first late event, an offset into times is already a row ID.
    // Store explicit IDs only for the ordered suffix after that event.
    suffix: Vec<u32>,
    late: BTreeMap<i64, Vec<u32>>,
}

fn merge<T>(
    left: impl Iterator<Item = T>,
    right: impl Iterator<Item = T>,
    take_left: impl Fn(&T, &T) -> bool,
) -> impl Iterator<Item = T> {
    let mut left = left.peekable();
    let mut right = right.peekable();
    std::iter::from_fn(move || match (left.peek(), right.peek()) {
        (Some(x), Some(y)) if take_left(x, y) => left.next(),
        (Some(_), None) => left.next(),
        _ => right.next(),
    })
}

impl Timeline {
    pub(crate) fn push(&mut self, time: i64, row: u32) {
        if self.times.last().is_some_and(|&last| time < last) {
            self.late.entry(time).or_default().push(row);
        } else {
            if !self.late.is_empty() {
                self.suffix.push(row);
            }
            self.times.push(time);
        }
    }

    pub(crate) fn is_ordered(&self) -> bool {
        self.late.is_empty()
    }

    fn row(&self, i: usize) -> u32 {
        let first = self.times.len() - self.suffix.len();
        if i < first {
            i as u32
        } else {
            self.suffix[i - first]
        }
    }

    fn lower(&self, time: i64) -> usize {
        self.times.partition_point(|&t| t < time)
    }

    fn window(&self, from: Option<i64>, until: Option<i64>) -> Range<usize> {
        from.map_or(0, |t| self.lower(t))..until.map_or(self.times.len(), |t| self.lower(t))
    }

    pub(crate) fn ordered_rows(&self, from: Option<i64>, until: Option<i64>) -> Option<Range<u32>> {
        self.is_ordered().then(|| {
            let r = self.window(from, until);
            r.start as u32..r.end as u32
        })
    }

    pub(crate) fn ordered_before(&self, time: i64) -> Option<u32> {
        debug_assert!(self.is_ordered());
        (self.lower(time) as u32).checked_sub(1)
    }

    /// Timestamp ascending, but row descending within a run of equal timestamps.
    /// Find the end of even a million-row run without walking it to return Top-1.
    fn forward(&self, mut range: Range<usize>) -> impl Iterator<Item = (i64, u32)> {
        let mut run = 0..0;
        std::iter::from_fn(move || {
            if run.is_empty() {
                if range.is_empty() {
                    return None;
                }
                let start = range.start;
                let time = self.times[start];
                range.start += 1;
                if range.start < range.end && self.times[range.start] == time {
                    range.start += self.times[range.clone()].partition_point(|&t| t == time);
                }
                run = start..range.start;
            }
            let i = run.next_back()?;
            Some((self.times[i], self.row(i)))
        })
    }

    /// Latest first, or nearest to an anchor, then later timestamp, then newest row.
    pub(crate) fn visit(
        &self,
        from: Option<i64>,
        until: Option<i64>,
        near: Option<i64>,
        mut visit: impl FnMut(u32) -> bool,
    ) {
        let span = self.window(from, until);
        let low = from.unwrap_or(i64::MIN);
        let high = until.map_or(Unbounded, Excluded);
        let backwards = |r: Range<usize>| r.rev().map(|i| (self.times[i], self.row(i)));
        fn unpack<'a>((&time, ids): (&i64, &'a Vec<u32>)) -> impl Iterator<Item = (i64, u32)> + 'a {
            ids.iter().rev().map(move |&id| (time, id))
        }
        let Some(at) = near else {
            let mut main = backwards(span);
            if self.is_ordered() {
                main.all(|(_, id)| visit(id));
                return;
            }
            let spill = self
                .late
                .range((Included(low), high))
                .rev()
                .flat_map(unpack);
            merge(main, spill, |a, b| a > b).all(|(_, id)| visit(id));
            return;
        };
        let anchor = at.clamp(low, until.unwrap_or(i64::MAX));
        let pivot = self.lower(anchor);
        let better = |a: &(i64, u32), b: &(i64, u32)| {
            (a.0.abs_diff(at), Reverse(a)) < (b.0.abs_diff(at), Reverse(b))
        };
        let mut main = merge(
            backwards(span.start..pivot),
            self.forward(pivot..span.end),
            better,
        );
        if self.is_ordered() {
            main.all(|(_, id)| visit(id));
            return;
        }
        let left = self.late.range(low..anchor).rev().flat_map(unpack);
        let right = self.late.range((Included(anchor), high)).flat_map(unpack);
        let spill = merge(left, right, better);
        merge(main, spill, better).all(|(_, id)| visit(id));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check(times: &[i64]) {
        let mut index = Timeline::default();
        for (i, &time) in times.iter().enumerate() {
            index.push(time, i as u32);
        }
        assert_eq!(index.is_ordered(), times.is_sorted());
        let probes = [
            None,
            Some(i64::MIN),
            Some(-9),
            Some(0),
            Some(7),
            Some(i64::MAX),
        ];
        for from in probes {
            for until in probes {
                if matches!((from,until), (Some(l), Some(r)) if l >= r) {
                    continue;
                }
                for near in probes {
                    let mut expected: Vec<_> = times
                        .iter()
                        .enumerate()
                        .filter(|&(_, &t)| {
                            from.is_none_or(|l| l <= t) && until.is_none_or(|r| t < r)
                        })
                        .map(|(i, &t)| (t, i as u32))
                        .collect();
                    expected.sort_unstable_by_key(|&(t, i)| {
                        (near.map_or(0, |v| v.abs_diff(t)), Reverse(t), Reverse(i))
                    });
                    let expected: Vec<_> = expected.iter().map(|&(_, i)| i).collect();
                    for cap in [1, 7, usize::MAX] {
                        let mut got = Vec::new();
                        index.visit(from, until, near, |id| {
                            got.push(id);
                            got.len() < cap
                        });
                        assert_eq!(
                            got,
                            &expected[..expected.len().min(cap)],
                            "{from:?}..{until:?} near {near:?}"
                        );
                    }
                }
            }
        }
        let decoded: Timeline = bincode::deserialize(&bincode::serialize(&index).unwrap()).unwrap();
        assert_eq!(decoded.times, index.times);
        assert_eq!(decoded.suffix, index.suffix);
        assert_eq!(decoded.late, index.late);
    }

    #[test]
    fn ordered_and_backfilled_windows_match_independent_sort() {
        check(&[]);
        check(&[i64::MIN, i64::MIN, -7, -2, -2, 0, 1, 2, 2, 7, i64::MAX]);
        check(&[1, 1, 6, 1, 4, 6, 2, 7, 6, i64::MIN, 7, 8, 8, i64::MAX, 8]);
        let random = (0..531)
            .map(|i| ((i * 171 + 3) % 83) - 42)
            .collect::<Vec<_>>();
        check(&random);
    }

    #[test]
    fn monotonically_appended_rows_need_no_tree_or_row_id_array() {
        let mut index = Timeline::default();
        for row in 0..100_000 {
            index.push(5, row);
        }
        assert!(index.late.is_empty() && index.suffix.is_empty());
        assert_eq!(index.ordered_rows(Some(5), Some(6)), Some(0..100_000));
        assert_eq!(index.ordered_before(5), None);
        assert_eq!(index.ordered_before(6), Some(99_999));
        index.visit(None, None, Some(0), |row| {
            assert_eq!(row, 99_999);
            false
        });
        index.push(0, 100_000);
        index.push(5, 100_001);
        assert!(index.ordered_rows(None, None).is_none());
        assert_eq!(index.suffix, [100_001]);
    }
}
