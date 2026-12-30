use crate::{index::*, model::*};
use std::ops::Range;

#[derive(Default)]
struct Predicate {
    all: Vec<u32>,
    any: Vec<u32>,
    excluded: Vec<u32>,
}

impl Predicate {
    fn accepts(&self, values: &[u32]) -> bool {
        self.all.iter().all(|v| values.binary_search(v).is_ok())
            && (self.any.is_empty() || self.any.iter().any(|v| values.binary_search(v).is_ok()))
            && !self
                .excluded
                .iter()
                .any(|v| values.binary_search(v).is_ok())
    }
}

enum Driver<'a> {
    All,
    Empty,
    Rows(Range<u32>),
    Ids(Vec<u32>),
    List(&'a [u32]),
    Union(Vec<&'a [u32]>, usize),
}

impl Driver<'_> {
    fn bound(&self) -> usize {
        match self {
            Self::All => usize::MAX,
            Self::Empty => 0,
            Self::Rows(range) => range.len(),
            Self::Ids(v) => v.len(),
            Self::List(v) => v.len(),
            Self::Union(_, n) => *n,
        }
    }
    fn consider(&mut self, candidate: Self) {
        if candidate.bound() < self.bound() {
            *self = candidate
        }
    }

    /// On chronological data, a half-open time window maps directly to a
    /// contiguous range of row IDs. Clip each sorted posting before probing.
    fn restrict(&mut self, span: Range<u32>) {
        fn clip<'a>(rows: &'a [u32], window: &Range<u32>) -> &'a [u32] {
            let lo = rows.partition_point(|&row| row < window.start);
            let hi = rows.partition_point(|&row| row < window.end);
            &rows[lo..hi]
        }
        match self {
            Self::All => *self = Self::Rows(span),
            Self::Ids(rows) => rows.retain(|id| span.contains(id)),
            Self::List(rows) => *rows = clip(rows, &span),
            Self::Union(lists, count) => {
                *count = 0;
                for list in lists.iter_mut() {
                    *list = clip(list, &span);
                    *count += list.len();
                }
                lists.retain(|list| !list.is_empty());
                if *count > span.len() {
                    *self = Self::Rows(span);
                }
            }
            Self::Empty | Self::Rows(_) => {}
        }
    }
}

fn compile<'a>(
    driver: &mut Driver<'a>,
    terms: &'a Terms,
    all: &[String],
    any: &[String],
    excluded: &[String],
) -> Predicate {
    let mut rule = Predicate::default();
    for key in all {
        let Some(t) = terms.find(key) else {
            *driver = Driver::Empty;
            return rule;
        };
        driver.consider(Driver::List(terms.posting(t)));
        rule.all.push(t);
    }
    if !any.is_empty() {
        rule.any = any.iter().filter_map(|key| terms.find(key)).collect();
        let lists: Vec<_> = rule.any.iter().map(|&t| terms.posting(t)).collect();
        let n = lists.iter().map(|v| v.len()).sum();
        if lists.is_empty() {
            *driver = Driver::Empty
        } else {
            driver.consider(Driver::Union(lists, n))
        }
    }
    rule.excluded = excluded.iter().filter_map(|key| terms.find(key)).collect();
    rule
}

pub(crate) struct Hard<'a> {
    index: &'a Index,
    filter: &'a Filter,
    clues: Predicate,
    tags: Predicate,
    attrs: Predicate,
    driver: Driver<'a>,
}

impl Filter {
    pub(crate) fn prepare(&mut self) -> Result<()> {
        if let (Some(from), Some(until)) = (self.from, self.until)
            && from >= until
        {
            return invalid("from must be less than until");
        }
        for terms in [
            &mut self.all_clues,
            &mut self.any_clues,
            &mut self.exclude_clues,
            &mut self.all_tags,
            &mut self.any_tags,
            &mut self.exclude_tags,
        ] {
            prepare_keys(terms, true)?;
        }
        for terms in [&mut self.ids, &mut self.exclude_ids, &mut self.contains] {
            prepare_keys(terms, false)?
        }
        if self.ranges.len() > MAX_FIELDS {
            return invalid("too many attribute ranges");
        }
        for (key, range) in &self.ranges {
            check_key(key)?;
            match (range.gte, range.lt) {
                (None, None) => return invalid("attribute range requires gte or lt"),
                (Some(lo), Some(hi)) if lo >= hi => return invalid("gte must be less than lt"),
                _ => {}
            }
        }
        check_attrs(&self.attrs)
    }
}

impl<'a> Hard<'a> {
    pub(crate) fn new(index: &'a Index, f: &'a Filter) -> Self {
        let mut driver = if f.ids.is_empty() {
            Driver::All
        } else {
            Driver::Ids(
                f.ids
                    .iter()
                    .filter_map(|id| index.live.get(id.as_str()).copied())
                    .collect(),
            )
        };
        let clues = compile(
            &mut driver,
            &index.clues,
            &f.all_clues,
            &f.any_clues,
            &f.exclude_clues,
        );
        let tags = compile(
            &mut driver,
            &index.tags,
            &f.all_tags,
            &f.any_tags,
            &f.exclude_tags,
        );
        let fields: Vec<_> = f.attrs.iter().map(|(k, v)| attr_name(k, v)).collect();
        let attrs = compile(&mut driver, &index.attrs, &fields, &[], &[]);
        if (f.from.is_some() || f.until.is_some())
            && let Some(span) = index.time.ordered_rows(f.from, f.until)
        {
            driver.restrict(span);
        }
        Self {
            index,
            filter: f,
            clues,
            tags,
            attrs,
            driver,
        }
    }
    pub(crate) fn empty(&self) -> bool {
        self.driver.bound() == 0
    }
    pub(crate) fn bound(&self) -> usize {
        self.driver.bound().min(self.index.rows.len())
    }
    pub(crate) fn time_bound(&self) -> bool {
        self.filter.from.is_some() || self.filter.until.is_some()
    }
    pub(crate) fn time_driver(&self) -> bool {
        matches!(self.driver, Driver::Rows(_))
    }

    pub(crate) fn accepts(&self, r: &Row) -> bool {
        // An absent required term short-circuits compilation. This check also
        // applies when testing individual feedback seeds outside the driver.
        if matches!(self.driver, Driver::Empty) {
            return false;
        }
        let f = self.filter;
        f.from.is_none_or(|start| r.timestamp >= start)
            && f.until.is_none_or(|end| r.timestamp < end)
            && self.clues.accepts(&r.clues)
            && self.tags.accepts(&r.tags)
            && self.attrs.accepts(&r.attrs)
            && (f.ranges.is_empty()
                || f.ranges.iter().all(|(key, range)| {
                    r.attrs.iter().any(|&term| {
                        self.index
                            .attrs
                            .name(term)
                            .strip_prefix(key.as_str())
                            .and_then(|tail| tail.strip_prefix('\0'))
                            .and_then(|value| value.parse::<i64>().ok())
                            .is_some_and(|n| {
                                range.gte.is_none_or(|lo| n >= lo)
                                    && range.lt.is_none_or(|hi| n < hi)
                            })
                    })
                }))
            && (f.ids.is_empty() || f.ids.binary_search_by(|s| s.as_str().cmp(&r.id)).is_ok())
            && (f.exclude_ids.is_empty()
                || f.exclude_ids
                    .binary_search_by(|s| s.as_str().cmp(&r.id))
                    .is_err())
            && f.contains.iter().all(|needle| r.text.contains(needle))
    }

    /// Visit source rows once. The callback may terminate early by returning false.
    pub(crate) fn walk(&self, mut visit: impl FnMut(u32) -> bool) {
        match &self.driver {
            Driver::Empty => {}
            Driver::Rows(span) => {
                span.clone().all(visit);
            }
            Driver::Ids(ids) => {
                for &id in ids {
                    if !visit(id) {
                        break;
                    }
                }
            }
            Driver::List(list) => {
                for &id in *list {
                    if !visit(id) {
                        break;
                    }
                }
            }
            Driver::Union(lists, _) => {
                // Merge sorted postings without building a bitmap the size of the corpus.
                use std::{cmp::Reverse, collections::BinaryHeap};
                let mut heap = BinaryHeap::new();
                for (n, list) in lists.iter().enumerate() {
                    if let Some(&id) = list.first() {
                        heap.push(Reverse((id, n, 0usize)))
                    }
                }
                let mut previous = None;
                while let Some(Reverse((id, n, pos))) = heap.pop() {
                    if previous != Some(id) && !visit(id) {
                        break;
                    }
                    previous = Some(id);
                    if let Some(&next) = lists[n].get(pos + 1) {
                        heap.push(Reverse((next, n, pos + 1)))
                    }
                }
            }
            Driver::All if self.time_bound() => self.by_time(None, visit),
            Driver::All => {
                for id in 0..self.index.rows.len() as u32 {
                    if !visit(id) {
                        break;
                    }
                }
            }
        }
    }

    /// Most recent first, or ascending distance to a reference time. Within equal
    /// distance prefer the later event, then the most recently inserted row.
    pub(crate) fn by_time(&self, near: Option<i64>, visit: impl FnMut(u32) -> bool) {
        self.index
            .time
            .visit(self.filter.from, self.filter.until, near, visit);
    }
}
