//! Bilingual inverted index with bounded candidate generation and exact row scoring.
//! Token frequencies and document lengths live in compact, sorted forward rows.

mod tokenize;
use ahash::AHashMap;
use serde::{Deserialize, Serialize};
use std::{cmp::Reverse, collections::BinaryHeap, mem::size_of};
pub use tokenize::canonical;
use tokenize::{Key, Kind, visit};

const HOT: usize = 1024;
const CHAMPIONS: usize = 128;
const K1: f32 = 1.2;
const B: f32 = 0.65;

/// Singleton terms, especially identifiers and rare phrases, need no allocation.
#[derive(Default, Serialize, Deserialize)]
enum Posting {
    #[default]
    Empty,
    One(u32),
    Many(Box<List>),
}

#[derive(Default, Serialize, Deserialize)]
struct List {
    ids: Vec<u32>,
    hot: Option<Box<Hot>>,
}

#[derive(Default, Serialize, Deserialize)]
struct Hot {
    // A cheap, query-independent approximation to BM25 term saturation.
    best: BinaryHeap<Reverse<(u32, u32)>>,
    // Only dense lists have a bitmap. Offset zero is the block of the first row.
    bits: Vec<u64>,
    fingerprint: u64,
    repeated: bool,
}

impl Hot {
    fn promote(&mut self, row: u32, freq: u8, len: u32) {
        self.repeated |= freq > 1;
        self.fingerprint = self
            .fingerprint
            .wrapping_mul(0x9e37_79b9_7f4a_7c15)
            .wrapping_add((u64::from(row) << 8) | u64::from(freq));
        let quality = (f32::from(freq) / (len as f32 + 12.0)).to_bits();
        let key = Reverse((quality, row));
        if self.best.len() < CHAMPIONS {
            self.best.push(key);
        } else if self.best.peek().is_some_and(|v| key < *v) {
            *self.best.peek_mut().unwrap() = key;
        }
    }

    fn mark(&mut self, ids: &[u32], row: u32) {
        let first = ids[0] >> 6;
        let block = ((row >> 6) - first) as usize;
        // Never allocate a large span on an isolated occurrence. Retest sparse
        // lists at powers of two so a formerly rare term may become dense.
        if self.bits.is_empty() {
            if !ids.len().is_power_of_two() || block >= ids.len() {
                return;
            }
            self.bits.resize(block + 1, 0);
            for &id in ids {
                self.bits[((id >> 6) - first) as usize] |= 1 << (id & 63);
            }
        } else if block >= 2 * ids.len() {
            self.bits = Vec::new();
            return;
        } else if self.bits.len() <= block {
            self.bits.resize(block + 1, 0);
        }
        self.bits[block] |= 1 << (row & 63);
    }
}

impl Posting {
    fn ids(&self) -> &[u32] {
        match self {
            Self::Empty => &[],
            Self::One(id) => std::slice::from_ref(id),
            Self::Many(list) => &list.ids,
        }
    }

    fn add(&mut self, row: u32, slot: u32, freq: u8, len: u32, forward: &Forward) {
        match self {
            Self::Empty => *self = Self::One(row),
            Self::One(first) => {
                *self = Self::Many(Box::new(List {
                    ids: vec![*first, row],
                    ..List::default()
                }));
            }
            Self::Many(list) => {
                if list.ids.len() == HOT {
                    let mut hot = Box::<Hot>::default();
                    for &id in &list.ids {
                        let (terms, freq, len) = forward.row(id as usize);
                        hot.promote(id, freq[terms.binary_search(&slot).unwrap()], len);
                    }
                    list.hot = Some(hot);
                }
                if let Some(hot) = &mut list.hot {
                    hot.promote(row, freq, len);
                    hot.mark(&list.ids, row);
                }
                list.ids.push(row);
            }
        }
    }

    fn hot(&self) -> Option<&Hot> {
        match self {
            Self::Many(list) => list.hot.as_deref(),
            _ => None,
        }
    }

    fn bitmap(&self) -> Option<(usize, &[u64])> {
        let bits = &self.hot()?.bits;
        (!bits.is_empty()).then(|| ((self.ids()[0] >> 6) as usize, bits.as_slice()))
    }

    /// Prefer strong term hits plus a window of fresh IDs when we cannot
    /// afford to read the whole posting list. The caller deduplicates rows.
    fn sample(&self, take: usize, out: &mut Vec<u32>) {
        let ids = self.ids();
        if ids.len() <= take {
            out.extend_from_slice(ids);
        } else {
            let mut tail = take;
            if let Some(hot) = self.hot()
                && hot.best.len() <= take
            {
                out.extend(hot.best.iter().map(|v| v.0.1));
                tail -= hot.best.len();
            }
            out.extend_from_slice(&ids[ids.len() - tail..]);
        }
    }
}

#[derive(Default, Serialize, Deserialize)]
struct Forward {
    starts: Vec<usize>,
    lengths: Vec<u32>,
    total: u64,
    terms: Vec<u32>,
    freqs: Vec<u8>,
}

impl Forward {
    fn row(&self, id: usize) -> (&[u32], &[u8], u32) {
        let start = self.starts[id];
        let end = self.starts.get(id + 1).copied().unwrap_or(self.terms.len());
        (
            &self.terms[start..end],
            &self.freqs[start..end],
            self.lengths[id],
        )
    }
}

#[derive(Clone, Copy, Debug)]
struct QueryTerm {
    slot: u32,
    weight: f32,
    weak: bool,
}

/// An owned query tied to its source index. Re-prepare after updating the index
/// to refresh the corpus statistics. A query contains no mutable search state.
#[derive(Clone, Debug, Default)]
pub struct LexicalQuery {
    terms: Vec<QueryTerm>,
    identifiers: Vec<u32>,
    // Includes identifiers absent from this shard. Every shard must agree on
    // the query's intent and the denominator for identifier coverage.
    identifier_count: usize,
    events: Vec<u32>,
    event_count: usize,
    // Rare postings are visited first. Keep the scoring terms sorted by ID.
    order: Vec<u32>,
    secondary: Vec<u32>,
    length_scale: f32,
}

impl LexicalQuery {
    pub(crate) fn has_identifier(&self) -> bool {
        self.identifier_count != 0
    }
    pub(crate) fn has_event(&self) -> bool {
        self.event_count != 0
    }
    pub fn is_empty(&self) -> bool {
        self.terms.is_empty()
    }
}

#[derive(Default, Serialize, Deserialize)]
pub struct LexicalIndex {
    words: AHashMap<Box<str>, u32>,
    pairs: AHashMap<(u32, u32), u32>,
    concepts: AHashMap<u16, u32>,
    postings: Vec<Posting>,
    forward: Forward,
}

impl LexicalIndex {
    pub fn new() -> Self {
        Self::default()
    }

    fn lookup(&self, key: Key<'_>) -> Option<u32> {
        match key {
            Key::Word(word) => self.words.get(word),
            Key::Pair(a, b) => self.pairs.get(&(a, b)),
            Key::Concept(id) => self.concepts.get(&id),
        }
        .copied()
    }

    fn intern(&mut self, key: Key<'_>) -> u32 {
        if let Some(id) = self.lookup(key) {
            return id;
        }
        let id = u32::try_from(self.postings.len()).expect("term limit reached");
        self.postings.push(Posting::Empty);
        match key {
            Key::Word(word) => self.words.insert(word.into(), id),
            Key::Pair(a, b) => self.pairs.insert((a, b), id),
            Key::Concept(value) => self.concepts.insert(value, id),
        };
        id
    }

    /// Append one row. Row IDs must be dense and start at zero, even for
    /// empty documents. Replaced and deleted records are filtered by the owner.
    pub fn insert(&mut self, id: u32, text: &str) {
        assert_eq!(self.forward.starts.len(), id as usize, "out of order row");
        let text = canonical(text);
        let mut slots = Vec::with_capacity(text.len().min(1024));
        let len = visit(&text, true, |key, _| {
            let slot = self.intern(key);
            slots.push(slot);
            Some(slot)
        });
        let forward = &mut self.forward;
        forward.starts.push(forward.terms.len());
        forward.lengths.push(len);
        forward.total += u64::from(len);
        slots.sort_unstable();
        for chunk in slots.chunk_by(|a, b| a == b) {
            let slot = chunk[0];
            let freq = chunk.len().min(255) as u8;
            self.postings[slot as usize].add(id, slot, freq, len, forward);
            forward.terms.push(slot);
            forward.freqs.push(freq);
        }
    }

    pub fn prepare(&self, text: &str) -> LexicalQuery {
        self.prepare_with_expansion(text, true)
    }

    /// Expand only the explicit bilingual concept list, never arbitrary
    /// substrings. Direct words and adjacent phrases remain separate evidence.
    pub fn prepare_with_expansion(&self, text: &str, expand: bool) -> LexicalQuery {
        let text = canonical(text);
        let mut slots = Vec::new();
        let mut identifiers = Vec::new();
        let mut absent_ids = Vec::new();
        let mut event_codes = Vec::new();
        let mut missed = 0.0;
        let mut meaningful = false;
        visit(&text, expand, |key, kind| {
            let id = self.lookup(key);
            if let Key::Concept(code) = key
                && tokenize::event(code)
            {
                event_codes.push(code);
            }
            if !matches!(kind, Kind::Common | Kind::Part | Kind::Particle) {
                meaningful = true;
            }
            if let Key::Word(word) = key
                && matches!(kind, Kind::Word | Kind::Compound)
                && word.len() >= 3
                && word.bytes().any(|b| b.is_ascii_digit())
                && (word.bytes().any(|b| b.is_ascii_alphabetic())
                    || word.bytes().filter(u8::is_ascii_digit).count() >= 5)
            {
                if let Some(slot) = id {
                    identifiers.push(slot);
                } else {
                    absent_ids.push(word);
                }
            }
            if let Some(slot) = id {
                // Parts are index-only: querying LT-27 must not return every
                // LT-* ticket. Retain single characters as weak corroboration.
                if !matches!(kind, Kind::Part | Kind::Particle) {
                    slots.push((slot, kind.boost(), matches!(kind, Kind::Char)));
                }
            } else if matches!(kind, Kind::Word | Kind::Char | Kind::Compound) {
                missed += kind.boost();
            }
            id
        });
        if meaningful && (missed > 0.0 || slots.iter().any(|v| !v.2 && v.1 > Kind::Common.boost()))
        {
            slots.retain(|v| v.1 > Kind::Common.boost());
        }
        identifiers.sort_unstable();
        identifiers.dedup();
        absent_ids.sort_unstable();
        absent_ids.dedup();
        let identifier_count = identifiers.len() + absent_ids.len();
        event_codes.sort_unstable();
        event_codes.dedup();
        let event_count = event_codes.len();
        if slots.is_empty() {
            return LexicalQuery {
                identifier_count,
                event_count,
                ..Default::default()
            };
        }
        slots.sort_unstable_by_key(|v| v.0);
        let mut events: Vec<_> = event_codes
            .into_iter()
            .filter_map(|code| self.lookup(Key::Concept(code)))
            .collect();
        events.sort_unstable();
        let n = self.forward.starts.len() as f32;
        let mut query = LexicalQuery {
            identifiers,
            identifier_count,
            event_count,
            events,
            length_scale: K1 * B * n / (self.forward.total as f32).max(1.0),
            ..LexicalQuery::default()
        };
        let mut sum = 0.0;
        let mut covered = 0.0;
        for chunk in slots.chunk_by(|a, b| a.0 == b.0) {
            let slot = chunk[0].0;
            let tf = chunk.iter().map(|v| v.1).fold(0.0, f32::max);
            let df = self.postings[slot as usize].ids().len() as f32;
            let idf = ((n + 1.0) / (df + 0.5)).ln() + 0.35;
            let weight = tf * idf;
            sum += weight;
            covered += tf;
            let weak = chunk.iter().all(|v| v.2);
            query.terms.push(QueryTerm { slot, weight, weak });
            if weak {
                query.secondary.push(slot);
            } else {
                query.order.push(slot);
            }
        }
        if query.terms.len() == 1 && query.terms[0].weak {
            return LexicalQuery {
                identifier_count,
                event_count,
                ..Default::default()
            };
        }
        // Unseen surface tokens reduce confidence even if a synonym matched.
        let factor = covered / (covered + 0.60 * missed) / sum;
        for term in &mut query.terms {
            term.weight *= factor;
        }
        // Adjacent CJK characters, pairs and bilingual aliases often share
        // their entire posting list. Deduplicate hot candidate sources only;
        // every feature remains in the exact scoring equation.
        let priority = |slot: u32| {
            let p = &self.postings[slot as usize];
            (p.ids().len(), p.hot().map(|hot| hot.fingerprint))
        };
        // Weak characters can recover paraphrases but must not consume the
        // intersection budget of distinct phrase, alias and identifier lists.
        if query.order.is_empty() {
            std::mem::swap(&mut query.order, &mut query.secondary);
        }
        for order in [&mut query.order, &mut query.secondary] {
            order.sort_unstable_by_key(|&slot| priority(slot));
            order.dedup_by(|a, b| {
                let ka = priority(*a);
                ka.1.is_some() && ka == priority(*b)
            });
        }
        query.secondary.retain(|&slot| {
            let key = priority(slot);
            key.1.is_none()
                || query
                    .order
                    .binary_search_by_key(&key, |&id| priority(id))
                    .is_err()
        });
        query
    }

    pub(crate) fn coverage(&self, row: u32, q: &LexicalQuery) -> (f32, f32) {
        if !q.has_identifier() && !q.has_event() {
            return (0.0, 0.0);
        }
        let (terms, _, _) = self.forward.row(row as usize);
        let ratio = |slots: &[u32], total: usize| {
            slots
                .iter()
                .filter(|id| terms.binary_search(id).is_ok())
                .count() as f32
                / total.max(1) as f32
        };
        (
            ratio(&q.identifiers, q.identifier_count),
            ratio(&q.events, q.event_count),
        )
    }

    /// Upper bounds for rows outside a sorted posting already being scored.
    /// A term cannot contribute there if every row containing it is covered.
    /// Use the actual IDs, never fingerprints, for this correctness decision.
    pub(crate) fn outside_bounds(&self, q: &LexicalQuery, covered: &[u32]) -> (f32, f32, f32) {
        if q.terms.len() > 32 {
            return (1.0, 1.0, 1.0);
        }
        let mut lexical = 0.0_f32;
        let mut identifiers = q.identifiers.len();
        let mut events = q.events.len();
        for term in &q.terms {
            let ids = self.postings[term.slot as usize].ids();
            let contained = match ids.len().cmp(&covered.len()) {
                std::cmp::Ordering::Greater => false,
                std::cmp::Ordering::Equal => ids == covered,
                std::cmp::Ordering::Less => {
                    let mut left = covered;
                    ids.iter().all(|id| {
                        left = &left[left.partition_point(|v| v < id)..];
                        left.first() == Some(id)
                    })
                }
            };
            if contained {
                if q.identifiers.binary_search(&term.slot).is_ok() {
                    identifiers -= 1;
                }
                if q.events.binary_search(&term.slot).is_ok() {
                    events -= 1;
                }
            } else {
                // Same order as score(), with the TF saturation bounded by 1.
                lexical += term.weight;
            }
        }
        let coverage = identifiers as f32 / q.identifier_count.max(1) as f32;
        (
            lexical.min(1.0),
            coverage,
            events as f32 / q.event_count.max(1) as f32,
        )
    }

    /// Exact per-row score. BM25 saturation is divided by its upper bound,
    /// then blended with IDF-weighted coverage. Missing terms contribute zero.
    pub fn score(&self, id: u32, q: &LexicalQuery) -> f32 {
        if id as usize >= self.forward.starts.len() || q.is_empty() {
            return 0.0;
        }
        if q.terms.len() == 1
            && let Some(posting) = self.postings.get(q.terms[0].slot as usize)
        {
            let ids = posting.ids();
            if ids.is_empty() || id < ids[0] || id > ids[ids.len() - 1] {
                return 0.0;
            }
        }
        let (terms, freq, len) = self.forward.row(id as usize);
        let norm = K1 * (1.0 - B) + len as f32 * q.length_scale;
        let mut result = 0.0;
        let mut i = 0;
        let mut evidence = 0;
        for &QueryTerm { slot, weight, weak } in &q.terms {
            if terms.len() - i > q.terms.len().saturating_mul(10) {
                i += terms[i..].partition_point(|&id| id < slot);
            } else {
                while i < terms.len() && terms[i] < slot {
                    i += 1;
                }
            }
            if i == terms.len() {
                break;
            }
            if terms[i] == slot {
                evidence += if weak { 1 } else { 2 };
                let tf = f32::from(freq[i]);
                result += weight * (0.62 + 0.38 * tf / (tf + norm));
                i += 1;
            }
        }
        if evidence < 2 { 0.0 } else { result.min(1.0) }
    }

    /// Return every row with a positive lexical score, sorted by row ID, if
    /// the postings fit the caller's budget. Unlike approximate retrieval this
    /// examines every scoring term, including those with identical statistics.
    pub fn exact_candidates(&self, q: &LexicalQuery, max_postings: usize) -> Option<Vec<u32>> {
        let mut count = 0usize;
        for term in &q.terms {
            let ids = self.postings.get(term.slot as usize)?.ids();
            count = count.checked_add(ids.len())?;
            if count > max_postings {
                return None;
            }
        }
        let mut rows = Vec::with_capacity(count);
        for term in &q.terms {
            rows.extend_from_slice(self.postings[term.slot as usize].ids());
        }
        if q.terms.len() > 1 {
            rows.sort_unstable();
            rows.dedup();
            if q.terms.iter().any(|v| v.weak) {
                rows.retain(|&row| self.score(row, q) > 0.0);
            }
        }
        Some(rows)
    }

    /// Probe the intersection first: a row matching several common terms can
    /// be rare even when no individual posting is selective. Cap block reads
    /// independent of corpus size. OR probes below cover partial matches.
    fn intersect(&self, q: &LexicalQuery, k: usize, budget: usize, out: &mut Vec<u32>) {
        if q.order.len() < 2 {
            return;
        }
        let mut lists = Vec::with_capacity(q.order.len().min(16));
        let mut start = 0;
        let mut end = usize::MAX;
        for &slot in q.order.iter().take(16) {
            let Some(posting) = self.postings.get(slot as usize) else {
                return;
            };
            let Some((base, bits)) = posting.bitmap() else {
                if lists.is_empty() {
                    return;
                }
                continue;
            };
            start = start.max(base);
            end = end.min(base + bits.len());
            lists.push((base, bits));
        }
        if lists.len() < 2 || start >= end {
            return;
        }
        let mut partial = Vec::new();
        start = start.max(end.saturating_sub(budget.saturating_mul(8)));
        'blocks: for block in (start..end).rev() {
            let mut mask = u64::MAX;
            let mut almost = 0;
            let relax = lists.len() >= 3 && out.len() < k && partial.len() < budget;
            for &(base, bits) in &lists {
                let next = bits[block - base];
                if relax {
                    almost = (almost & next) | (mask & !next);
                }
                mask &= next;
                if mask | almost == 0 {
                    break;
                }
            }
            // If no row covers every term, keep strong near-intersections
            // available, e.g. two mutually exclusive options plus a location.
            while almost != 0 && partial.len() < budget {
                let bit = 63 - almost.leading_zeros();
                partial.push(((block as u32) << 6) | bit);
                almost ^= 1 << bit;
            }
            while mask != 0 {
                let bit = 63 - mask.leading_zeros();
                out.push(((block as u32) << 6) | bit);
                if out.len() == budget {
                    break 'blocks;
                }
                mask ^= 1 << bit;
            }
        }
        if out.len() < k {
            out.extend(partial);
            return;
        }
        // When all matching term frequencies are one, the best complete
        // matches are exactly the shortest rows, with latest ID as tie-breaker.
        if out.len() > k
            && q.secondary.is_empty()
            && lists.len() == q.order.len()
            && q.order.iter().all(|&slot| {
                self.postings[slot as usize]
                    .hot()
                    .is_some_and(|hot| !hot.repeated)
            })
        {
            out.select_nth_unstable_by_key(k, |&row| {
                (self.forward.lengths[row as usize], Reverse(row))
            });
            out.truncate(k);
        }
    }

    fn approximate_candidates(&self, q: &LexicalQuery, k: usize) -> Vec<u32> {
        let budget = k.saturating_mul(8).max(512);
        let mut seeds = Vec::new();
        self.intersect(q, k, budget, &mut seeds);
        let mut remaining = if q.order.len() == 1 && k <= CHAMPIONS {
            CHAMPIONS
        } else {
            k.saturating_mul(6).max(q.order.len().min(4) * CHAMPIONS)
        };
        for (i, &slot) in q.order.iter().enumerate() {
            let Some(posting) = self.postings.get(slot as usize) else {
                continue;
            };
            if i == 0 && posting.ids().len() <= HOT {
                seeds.extend_from_slice(posting.ids());
                continue;
            }
            let take = (remaining / (q.order.len() - i))
                .max(CHAMPIONS)
                .min(remaining);
            let count = posting.ids().len().min(take);
            posting.sample(count, &mut seeds);
            remaining = remaining.saturating_sub(count);
            if remaining == 0 {
                break;
            }
        }
        // A separate soft budget keeps non-adjacent evidence available
        // without admitting a single character as a match by itself.
        for &slot in q.secondary.iter().take(2) {
            if let Some(posting) = self.postings.get(slot as usize) {
                posting.sample(CHAMPIONS, &mut seeds);
            }
        }
        seeds.sort_unstable();
        seeds.dedup();
        if seeds.len() < k
            && let Some(ids) = q
                .order
                .iter()
                .rev()
                .filter_map(|&slot| self.postings.get(slot as usize))
                .map(Posting::ids)
                .find(|ids| ids.len() >= k)
        {
            seeds.extend_from_slice(&ids[ids.len() - k..]);
            seeds.sort_unstable();
            seeds.dedup();
        }
        seeds
    }

    /// Bounded retrieval for use as a hybrid candidate source. Exact ranking
    /// within the selected rows, approximate candidate recall on long lists.
    pub fn search(&self, q: &LexicalQuery, k: usize) -> Vec<(u32, f32)> {
        if k == 0 || q.is_empty() {
            return Vec::new();
        }
        let k = k.min(self.forward.starts.len());
        let seeds = self
            .exact_candidates(q, HOT)
            .unwrap_or_else(|| self.approximate_candidates(q, k));
        let mut hits = Vec::with_capacity(seeds.len());
        for row in seeds {
            let score = self.score(row, q);
            if score > 0.0 {
                hits.push((row, score));
            }
        }
        let rank = |a: &(u32, f32), b: &(u32, f32)| b.1.total_cmp(&a.1).then_with(|| b.0.cmp(&a.0));
        if hits.len() > k {
            hits.select_nth_unstable_by(k, rank);
            hits.truncate(k);
        }
        hits.sort_unstable_by(rank);
        hits
    }

    /// Approximate allocation sizes, excluding allocator bookkeeping.
    pub fn estimated_bytes(&self) -> usize {
        let forward = &self.forward;
        let mut total = size_of::<Self>()
            + self.words.capacity() * (size_of::<(Box<str>, u32)>() + 1)
            + self.words.keys().map(|s| s.len()).sum::<usize>()
            + self.pairs.capacity() * (size_of::<((u32, u32), u32)>() + 1)
            + self.concepts.capacity() * (size_of::<(u16, u32)>() + 1)
            + self.postings.capacity() * size_of::<Posting>()
            + forward.starts.capacity() * size_of::<usize>()
            + forward.lengths.capacity() * size_of::<u32>()
            + forward.terms.capacity() * size_of::<u32>()
            + forward.freqs.capacity();
        for posting in &self.postings {
            if let Posting::Many(list) = posting {
                total += size_of::<List>() + list.ids.capacity() * size_of::<u32>();
                if let Some(hot) = &list.hot {
                    total += size_of::<Hot>()
                        + hot.best.capacity() * size_of::<(u32, u32)>()
                        + hot.bits.capacity() * size_of::<u64>();
                }
            }
        }
        total
    }
}
