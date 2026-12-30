use crate::{filter::Hard, index::*, lexical::LexicalQuery, model::*};
use ahash::{AHashMap as Map, AHashSet as Set};
use std::{
    cmp::{Ordering, Reverse},
    collections::BinaryHeap,
    time::Instant,
};

const EXACT_ROWS: usize = 2048;
const PROBE_ROWS: usize = 8192;
const MAX_PAGE: usize = 10_000;
const MAX_BUDGET: usize = 65_536;

impl Query {
    fn prepare(&mut self, dim: usize) -> Result<()> {
        if self.limit == 0 || self.limit.saturating_add(self.offset) > MAX_PAGE {
            return invalid("limit must be positive and offset + limit <= 10000");
        }
        if self.ef > MAX_BUDGET || !(1..=MAX_BUDGET).contains(&self.candidates) {
            return invalid("ef must be in 0..=65536 and candidates in 1..=65536");
        }
        if self.text.len() > 16_384 {
            return invalid("query text exceeds 16 KiB");
        }
        if !(0.0..=1.0).contains(&self.min_score) {
            return invalid("min_score must be in 0..=1");
        }
        if let Some(t) = self.near
            && (!t.half_life.is_finite() || t.half_life <= 0.0)
        {
            return invalid("half_life must be finite and positive");
        }
        let w = self.weights;
        if [
            w.semantic,
            w.lexical,
            w.clues,
            w.links,
            w.time,
            w.importance,
        ]
        .iter()
        .any(|&v| !(0.0..=1e6).contains(&v))
        {
            return invalid("weights must be finite and within 0..=1000000");
        }
        if let Some(v) = &mut self.vector {
            prepare_vector(v, dim)?
        }
        prepare_keys(&mut self.clues, true)?;
        prepare_keys(&mut self.related_to, false)?;
        self.filter.prepare()
    }
}

#[derive(Clone, Copy, Debug)]
struct Ranked {
    row: u32,
    score: f32,
    timestamp: i64,
    distance: u64,
}

impl PartialEq for Ranked {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}
impl Eq for Ranked {}
impl Ord for Ranked {
    fn cmp(&self, other: &Self) -> Ordering {
        self.score
            .total_cmp(&other.score)
            .then(other.distance.cmp(&self.distance))
            .then(self.timestamp.cmp(&other.timestamp))
            .then(self.row.cmp(&other.row))
    }
}
impl PartialOrd for Ranked {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

struct Top {
    heap: BinaryHeap<Reverse<Ranked>>,
    capacity: usize,
}
impl Top {
    fn new(capacity: usize) -> Self {
        Self {
            heap: BinaryHeap::with_capacity(capacity),
            capacity,
        }
    }
    fn add(&mut self, value: Ranked) {
        if self.heap.len() < self.capacity {
            self.heap.push(Reverse(value))
        } else if value > self.heap.peek().unwrap().0 {
            *self.heap.peek_mut().unwrap() = Reverse(value)
        }
    }
    fn sorted(self) -> Vec<Ranked> {
        self.heap
            .into_sorted_vec()
            .into_iter()
            .map(|v| v.0)
            .collect()
    }
}

#[derive(Clone, Copy, Default)]
struct Features {
    semantic: Option<f32>,
    lexical: f32,
    lexical_used: f32,
    identifier: f32,
    events: f32,
    clues: f32,
    links: f32,
    time: f32,
    agreement: f32,
    score: f32,
    matched: bool,
}

struct VectorPlan {
    name: &'static str,
    exhaustive: bool,
    rows: Option<Vec<(u32, f32)>>,
}

struct CluePass {
    top: Top,
    term: u32,
    eligible: usize,
    proven: bool,
}

struct Signals<'a> {
    index: &'a Index,
    q: &'a Query,
    lexical: LexicalQuery,
    clue_terms: Vec<(u32, f32)>,
    clue_mass: f32,
    // Resolved target ID as an inbound term, plus the outgoing links on the target itself.
    related: Vec<(Option<u32>, Option<&'a [u32]>)>,
    weight: Weights,
    total: f32,
    content: bool,
}

impl<'a> Signals<'a> {
    /// ef=0 selects an automatic traversal width. Explicit positive widths
    /// remain reproducible for calibration and latency-sensitive callers.
    fn width(&self, filtered: bool) -> usize {
        if self.q.ef > 0 {
            return self.q.ef;
        }
        if self.q.mode != Mode::Auto || self.weight.clues > 0.0 || self.weight.links > 0.0 {
            return 96;
        }
        match (self.index.vectors.len(), self.index.dim) {
            (500_000.., 0..=64) if filtered => 640,
            (500_000.., 0..=64) => 512,
            (250_000.., 0..=64) => 256,
            (500_000.., _) => 192,
            (250_000.., _) => 160,
            _ => 96,
        }
    }

    fn vector_led(&self) -> bool {
        let w = self.weight;
        w.semantic > 0.0 && w.lexical + w.clues + w.time + w.links + w.importance == 0.0
    }

    fn budget(&self, hard: &Hard, needed: usize) -> usize {
        let base = self.q.candidates.max(needed * 2);
        if self.q.mode != Mode::Auto || !self.vector_led() || hard.bound() >= self.index.rows.len()
        {
            return base;
        }
        // Overfetch for hard predicates based on the narrowest posting. If
        // correlated filters still empty a page, auto falls back to exact.
        let expected = needed
            .saturating_mul(self.index.rows.len())
            .div_ceil(hard.bound().max(1));
        base.max(expected.saturating_mul(3).min(512))
    }
    fn new(index: &'a Index, q: &'a Query) -> Result<Self> {
        let lexical = index.lexical.prepare_with_expansion(&q.text, q.expand);
        let mut w = q.weights;
        if q.vector.is_none() {
            w.semantic = 0.0
        }
        if q.text.trim().is_empty() {
            w.lexical = 0.0
        }
        if q.clues.is_empty() {
            w.clues = 0.0
        }
        if q.related_to.is_empty() {
            w.links = 0.0
        }
        if q.near.is_none() {
            w.time = 0.0
        }
        if w.semantic > 0.0 && q.fusion == Fusion::Adaptive {
            if lexical.has_identifier() {
                w.lexical *= 5.0;
            } else if lexical.has_event() {
                w.lexical *= 2.0;
            }
        }
        let content = w.semantic + w.lexical + w.clues + w.links > 0.0;
        let total = w.semantic + w.lexical + w.clues + w.links + w.time + w.importance;
        if total == 0.0
            && (q.vector.is_some()
                || !q.text.trim().is_empty()
                || !q.clues.is_empty()
                || !q.related_to.is_empty()
                || q.near.is_some())
        {
            return invalid("all requested signals have zero weight");
        }
        let n = index.rows.len() as f32;
        let mut clue_mass = 0.0;
        let mut clue_terms = Vec::new();
        for s in &q.clues {
            if let Some(t) = index.clues.find(s) {
                // Dampen ubiquitous clues without making rare tokens dominate.
                let rarity = (1.0 + (n + 1.0) / (1.0 + index.clues.posting(t).len() as f32))
                    .ln()
                    .sqrt();
                clue_terms.push((t, rarity));
            } else {
                clue_mass += (2.0 + n).ln().sqrt()
            }
        }
        clue_terms.sort_unstable_by_key(|&(t, _)| index.clues.posting(t).len());
        // Summing known terms in the same order as the numerator keeps exact
        // coverage at 1.0 even for a clause with many unequal IDF weights.
        clue_mass += clue_terms.iter().map(|(_, w)| *w).sum::<f32>();
        let related = q
            .related_to
            .iter()
            .map(|id| {
                let links = index
                    .live
                    .get(id.as_str())
                    .and_then(|&row| index.rows[row as usize].as_ref())
                    .map(|r| r.links.as_ref());
                (index.links.find(id), links)
            })
            .collect();
        Ok(Self {
            index,
            q,
            lexical,
            clue_terms,
            clue_mass,
            related,
            weight: w,
            total,
            content,
        })
    }

    fn link_matches(
        r: &Row,
        own: Option<u32>,
        (t, reverse): &(Option<u32>, Option<&[u32]>),
    ) -> bool {
        t.is_some_and(|id| r.links.binary_search(&id).is_ok())
            || reverse.is_some_and(|list| own.is_some_and(|id| list.binary_search(&id).is_ok()))
    }

    #[inline]
    fn features(&self, row: u32, r: &Row) -> Features {
        let w = self.weight;
        let mut f = Features::default();
        if w.semantic > 0.0 {
            f.semantic = self
                .index
                .vectors
                .similarity(row, self.q.vector.as_ref().unwrap())
                .map(|x| x.clamp(-1.0, 1.0));
        }
        if w.lexical > 0.0 && !self.lexical.is_empty() {
            f.lexical = self.index.lexical.score(row, &self.lexical);
            (f.identifier, f.events) = self.index.lexical.coverage(row, &self.lexical);
        }
        if w.clues > 0.0 {
            f.clues = self
                .clue_terms
                .iter()
                .filter(|(id, _)| r.clues.binary_search(id).is_ok())
                .map(|(_, v)| v)
                .sum::<f32>()
                / self.clue_mass;
            f.clues = f.clues.min(1.0);
        }
        if w.links > 0.0 {
            let own = self.index.links.find(&r.id);
            f.links = self
                .related
                .iter()
                .filter(|item| Self::link_matches(r, own, item))
                .count() as f32
                / self.related.len() as f32;
        }
        if let Some(t) = self.q.near {
            f.time = (-(r.timestamp.abs_diff(t.at) as f64) / t.half_life).exp2() as f32;
        }
        f.matched = !self.content
            || f.semantic.is_some()
            || f.lexical > 0.0
            || f.clues > 0.0
            || f.links > 0.0;
        if self.total == 0.0 {
            f.score = 1.0;
            return f;
        }
        self.combine(f, r.importance)
    }

    // This function is monotone in every nonnegative input. In particular the
    // capped bonus is min(base + agreement, (1 + base)/2) after adding base.
    #[inline]
    fn combine(&self, mut f: Features, importance: f32) -> Features {
        let w = self.weight;
        f.lexical_used = if self.q.fusion == Fusion::Adaptive && w.semantic > 0.0 {
            if self.lexical.has_identifier() {
                0.7 * f.identifier + 0.3 * f.lexical
            } else if self.lexical.has_event() {
                0.65 * f.events + 0.35 * f.lexical
            } else {
                f.lexical * f.lexical
            }
        } else {
            f.lexical
        };
        let semantic = f.semantic.map_or(0.0, |cos| 0.5 * (1.0 + cos));
        let base = (w.semantic * semantic
            + w.lexical * f.lexical_used
            + w.clues * f.clues
            + w.links * f.links
            + w.time * f.time
            + w.importance * importance)
            / self.total;
        // Agreement is intentionally bounded, and disabled for single-channel retrieval.
        let positive_cos = f.semantic.unwrap_or_default().max(0.0);
        let lexical_pair = (positive_cos * f.lexical_used).sqrt() * w.semantic.min(w.lexical);
        let clue_pair = (positive_cos.max(f.lexical_used) * f.clues).sqrt()
            * w.clues.min(w.semantic.max(w.lexical));
        let link_pair = (positive_cos.max(f.lexical_used).max(f.clues) * f.links).sqrt()
            * w.links.min(w.semantic.max(w.lexical).max(w.clues));
        f.agreement = ((lexical_pair + clue_pair + link_pair) * 0.15 / self.total)
            .min((1.0 - base).max(0.0) * 0.5);
        f.score = (base + f.agreement).clamp(0.0, 1.0);
        f
    }

    /// Every row outside the shortest clue posting is missing at least that
    /// clue and any lexical terms whose postings are contained in that clue.
    /// If the best possible outsider still loses, the top results and expansion
    /// seeds are exact.
    fn bounded_clue(&self, hard: &Hard, needed: usize, probes: &mut usize) -> Option<CluePass> {
        if self.q.mode != Mode::Auto
            || self.weight.clues == 0.0
            || self.index.rows.len() <= EXACT_ROWS
            || self.weight.lexical
                + self.weight.semantic
                + self.weight.time
                + self.weight.links
                + self.weight.importance
                == 0.0
        {
            return None;
        }
        let &(term, _) = self.clue_terms.first()?;
        let list = self.index.clues.posting(term);
        let max_probe = (self.q.candidates * 16).clamp(1024, 4096);
        if list.len() < needed || list.len() > max_probe || list.len() >= hard.bound() {
            return None;
        }
        let best_remaining =
            self.clue_terms.iter().skip(1).map(|&(_, v)| v).sum::<f32>() / self.clue_mass;
        let (lexical, identifier, events) = if self.weight.lexical > 0.0 {
            self.index.lexical.outside_bounds(&self.lexical, list)
        } else {
            (0.0, 0.0, 0.0)
        };
        let ceiling = self
            .combine(
                Features {
                    semantic: Some(1.0),
                    lexical,
                    identifier,
                    events,
                    clues: best_remaining,
                    links: 1.,
                    time: 1.,
                    ..Default::default()
                },
                1.,
            )
            .score;
        if ceiling >= 1.0 {
            return None;
        }
        let mut top = Top::new(needed);
        let mut eligible = 0;
        for &row in list {
            let Some(r) = self.index.rows[row as usize]
                .as_ref()
                .filter(|r| hard.accepts(r))
            else {
                continue;
            };
            let f = self.features(row, r);
            *probes += 1;
            if f.matched {
                eligible += 1;
                let distance = self
                    .q
                    .near
                    .filter(|_| self.weight.time > 0.0)
                    .map_or(0, |t| r.timestamp.abs_diff(t.at));
                top.add(Ranked {
                    row,
                    score: f.score,
                    timestamp: r.timestamp,
                    distance,
                });
            }
        }
        let proven =
            top.heap.len() == needed && top.heap.peek()?.0.score > ceiling + 4.0 * f32::EPSILON;
        Some(CluePass {
            top,
            term,
            eligible,
            proven,
        })
    }

    fn hit(&self, rank: Ranked, via: Option<u32>) -> Hit {
        let r = self.index.rows[rank.row as usize].as_ref().unwrap();
        let evidence = self.q.explain.then(|| {
            let f = self.features(rank.row, r);
            let own = self.index.links.find(&r.id);
            Evidence {
                direct_match: f.matched,
                semantic: f.semantic,
                lexical: f.lexical,
                lexical_used: f.lexical_used,
                identifier_coverage: f.identifier,
                event_coverage: f.events,
                clue_coverage: f.clues,
                link_coverage: f.links,
                time: f.time,
                importance: r.importance,
                agreement_bonus: f.agreement,
                expansion_bonus: if f.matched {
                    (rank.score - f.score).max(0.0)
                } else {
                    rank.score
                },
                matched_clues: self
                    .clue_terms
                    .iter()
                    .filter(|(t, _)| r.clues.binary_search(t).is_ok())
                    .map(|&(t, _)| self.index.clues.name(t).to_owned())
                    .collect(),
                matched_links: self
                    .related
                    .iter()
                    .zip(&self.q.related_to)
                    .filter(|(item, _)| Self::link_matches(r, own, item))
                    .map(|(_, id)| id.clone())
                    .collect(),
                via: via
                    .and_then(|row| self.index.rows[row as usize].as_ref())
                    .map(|s| s.id.to_string()),
            }
        });
        Hit {
            id: r.id.to_string(),
            score: rank.score,
            timestamp: r.timestamp,
            text: self.q.include_text.then(|| r.text.to_string()),
            clues: self.index.clues.strings(&r.clues),
            tags: self.index.tags.strings(&r.tags),
            attrs: self.index.fields(r),
            links: self.index.links.strings(&r.links),
            evidence,
        }
    }

    /// A pure cosine query can scan vector pages directly without chasing every
    /// record's strings. The extra result detects ties at the page boundary.
    fn vector_spec(&self, needed: usize) -> Option<(&[f32], usize, usize, bool)> {
        let w = self.weight;
        let index = self.index;
        if w.semantic <= 0.0
            || w.lexical + w.clues + w.links + w.time + w.importance > 0.0
            || self.q.filter != Filter::default()
            || index.rows.len() != index.live.len()
        {
            return None;
        }
        let vector = self.q.vector.as_ref()?;
        let k = needed + 1;
        let ef = self.width(false).max(self.q.candidates).max(k);
        let ann = &index.vectors;
        let exact =
            self.q.mode == Mode::Exact || ann.len() <= EXACT_ROWS || ann.prefers_exact(k, ef);
        Some((vector, k, ef, exact))
    }

    fn vector_only(&self, needed: usize, shortlisted: Option<Vec<u32>>) -> Option<VectorPlan> {
        let (vector, k, ef, exact) = self.vector_spec(needed)?;
        let index = self.index;
        let ann = &index.vectors;
        let w = self.weight;
        let mut plan = if exact {
            "vector_exact"
        } else if shortlisted.is_some() {
            "vector_sq4_batch"
        } else if index.graph.is_sq4() {
            "vector_sq4"
        } else {
            "vector_ann"
        };
        let mut hits = if exact {
            ann.exact(vector, k)
        } else if let Some(rows) = shortlisted {
            ann.rerank(vector, k, rows)
        } else {
            ann.search(vector, k, ef)
        };
        // Low-cosine queries in a small, diffuse cloud have little local graph
        // structure. Spend a bounded sequential scan on ambiguous neighborhoods.
        let ambiguous = !exact
            && !index.graph.is_sq4()
            && self.q.mode == Mode::Auto
            && ann.len().saturating_mul(index.dim) <= 16_777_216
            && hits.first().is_some_and(|&(_, s)| s < 0.5);
        if ambiguous {
            hits = ann.exact(vector, k);
            plan = "vector_rescan";
        }
        if hits.len() == k {
            let score = |v: f32| w.semantic * (0.5 * (1.0 + v.clamp(-1.0, 1.0))) / w.semantic;
            if score(hits[needed].1) == score(hits[needed - 1].1) {
                // Vector graph ties use row ID, whereas database ties use latest
                // event time. Resolve all equal scores against record metadata.
                return Some(VectorPlan {
                    name: "vector_tie_exact",
                    exhaustive: true,
                    rows: None,
                });
            }
            hits.pop();
        }
        Some(VectorPlan {
            name: plan,
            exhaustive: exact || ambiguous,
            rows: Some(hits),
        })
    }

    /// Visit joint matches before truncation. Dense postings use word-wise
    /// intersections. Sparse postings start with the shortest list.
    fn joint_clues(&self, hard: &Hard, limit: usize, probe: usize) -> Vec<u32> {
        let mut rows = Vec::new();
        let Some(&(first, _)) = self.clue_terms.first() else {
            return rows;
        };
        let dense = self.clue_terms.len() > 1
            && self.index.clue_bitmaps.intersection(
                &self
                    .clue_terms
                    .iter()
                    .map(|&(term, _)| term)
                    .collect::<Vec<_>>(),
                |id| {
                    if self.index.rows[id as usize]
                        .as_ref()
                        .is_some_and(|r| hard.accepts(r))
                    {
                        rows.push(id)
                    }
                    rows.len() < limit
                },
            );
        if !dense {
            for &id in self.index.clues.posting(first).iter().rev().take(probe) {
                let Some(r) = self.index.rows[id as usize].as_ref() else {
                    continue;
                };
                if self
                    .clue_terms
                    .iter()
                    .skip(1)
                    .all(|(t, _)| r.clues.binary_search(t).is_ok())
                    && hard.accepts(r)
                {
                    rows.push(id);
                    if rows.len() >= limit {
                        break;
                    }
                }
            }
        }
        rows
    }

    /// Return a provably sufficient candidate set when a sparse signal is the
    /// only source of direct matches. Never truncate a posting before intersecting.
    fn sparse_exact(&self, hard: &Hard, needed: usize) -> Option<(&'static str, Vec<u32>)> {
        let w = self.weight;
        if w.semantic > 0.0 || w.links > 0.0 || !self.content || self.q.mode == Mode::Exact {
            return None;
        }
        if w.clues == 0.0 {
            return self
                .index
                .lexical
                .exact_candidates(&self.lexical, EXACT_ROWS)
                .map(|rows| ("lexical_exact", rows));
        }
        if w.lexical > 0.0 {
            return None;
        }
        let terms = &self.index.clues;
        let Some(&(first, _)) = self.clue_terms.first() else {
            return Some(("empty", Vec::new()));
        };
        let mut rows = Vec::new();
        let shortest = terms.posting(first);
        if w.time == 0.0 && w.importance == 0.0 {
            // A full intersection attains the maximal possible clue score.
            // On chronological input, reverse insertion order also breaks all ties.
            let cap = if self.q.mode == Mode::Fast && self.index.time.is_ordered() {
                PROBE_ROWS.max(needed)
            } else {
                shortest.len()
            };
            if self.index.time.is_ordered() || shortest.len() <= PROBE_ROWS {
                let count = if self.index.time.is_ordered() {
                    needed
                } else {
                    shortest.len()
                };
                rows = self.joint_clues(hard, count, cap);
                if rows.len() >= needed || (self.clue_terms.len() == 1 && shortest.len() <= cap) {
                    return Some(("clue_intersection", rows));
                }
                if self.clue_terms.len() == 2
                    && self.index.time.is_ordered()
                    && shortest.len() <= cap
                {
                    // Every partial match belongs to exactly one of the two
                    // lists. Each list is in descending time order here.
                    for &(term, _) in &self.clue_terms {
                        rows.extend(
                            terms
                                .posting(term)
                                .iter()
                                .rev()
                                .copied()
                                .filter(|&id| {
                                    self.index.rows[id as usize]
                                        .as_ref()
                                        .is_some_and(|r| hard.accepts(r))
                                })
                                .take(needed),
                        );
                    }
                    rows.sort_unstable();
                    rows.dedup();
                    return Some(("clue_intersection", rows));
                }
            }
        }
        let n: usize = self
            .clue_terms
            .iter()
            .map(|&(t, _)| terms.posting(t).len())
            .sum();
        if n > PROBE_ROWS {
            return None;
        }
        rows.clear();
        for &(t, _) in &self.clue_terms {
            rows.extend_from_slice(terms.posting(t))
        }
        rows.sort_unstable();
        rows.dedup();
        Some(("clue_union", rows))
    }

    fn collect(&self, hard: &Hard, budget: usize, prior: Option<&[u32]>) -> Set<u32> {
        let mut pool = Set::with_capacity(budget * 3);
        let w = self.weight;
        let index = self.index;
        let mut seeds = Vec::with_capacity(12);
        if let Some(rows) = prior {
            seeds.extend_from_slice(rows);
        }
        if w.lexical > 0.0 && !self.lexical.is_empty() {
            for (row, _) in index.lexical.search(&self.lexical, budget) {
                if seeds.len() < 8 {
                    seeds.push(row)
                }
                pool.insert(row);
            }
        }
        if w.clues > 0.0 {
            let per = budget.min((budget * 8 / self.clue_terms.len().max(1)).max(2));
            if self.clue_terms.len() > 1 && prior.is_none() {
                let joint = self.joint_clues(hard, budget, budget.saturating_mul(32).max(512));
                seeds.extend(joint.iter().take(3).copied());
                pool.extend(joint);
            }
            // The time anchor and the posting lists share row order whenever
            // events were inserted chronologically, even with tombstones.
            let pivot = self
                .q
                .near
                .filter(|_| index.time.is_ordered() && w.time > 0.0)
                .map(|near| index.time.ordered_before(near.at));
            for (i, &(t, _)) in self.clue_terms.iter().enumerate() {
                if i == 0 && prior.is_some() {
                    continue;
                }
                let list = index.clues.posting(t);
                if seeds.len() < 10 {
                    seeds.extend(list.iter().rev().take(2).copied());
                }
                if self.q.mode == Mode::Auto
                    && i == 0
                    && list.len() <= (budget * 16).clamp(1024, 4096)
                {
                    pool.extend(list.iter().copied());
                } else {
                    pool.extend(list.iter().rev().take(per).copied());
                    if let Some(anchor) = pivot
                        && i < 4
                    {
                        let pos = anchor.map_or(0, |last| list.partition_point(|&id| id <= last));
                        let span = if prior.is_some() {
                            per.div_ceil(2)
                        } else {
                            per * 2
                        };
                        pool.extend(
                            list[pos.saturating_sub(span)..(pos + span).min(list.len())]
                                .iter()
                                .copied(),
                        );
                    }
                }
            }
        }
        if w.links > 0.0 {
            let per = budget.min((budget * 8 / self.related.len().max(1)).max(2));
            for &(incoming, outgoing) in &self.related {
                if let Some(t) = incoming {
                    pool.extend(index.links.posting(t).iter().rev().take(per).copied())
                }
                if let Some(links) = outgoing {
                    pool.extend(
                        links
                            .iter()
                            .filter_map(|&id| index.live.get(index.links.name(id)))
                            .copied(),
                    );
                }
            }
        }
        if !self.vector_led()
            && (w.time > 0.0 || hard.time_bound() || hard.bound() < index.rows.len())
        {
            let mut remaining = budget;
            let mut probes = budget * 8;
            hard.by_time(self.q.near.map(|v| v.at), |row| {
                if index.rows[row as usize]
                    .as_ref()
                    .is_some_and(|r| hard.accepts(r))
                {
                    pool.insert(row);
                    if seeds.len() < 12 {
                        seeds.push(row)
                    }
                    remaining -= 1;
                }
                probes -= 1;
                remaining > 0 && probes > 0
            });
        }
        if w.semantic > 0.0 {
            seeds.retain(|&row| {
                index.rows[row as usize]
                    .as_ref()
                    .is_some_and(|r| hard.accepts(r))
            });
            for (row, _) in index.vectors.search_with_seeds(
                self.q.vector.as_ref().unwrap(),
                budget,
                self.width(self.q.filter != Filter::default()).max(budget),
                &seeds,
            ) {
                pool.insert(row);
            }
        }
        pool
    }

    /// Expand only from direct evidence. A weak, unrelated neighbor cannot
    /// recursively promote other neighbors or override hard conditions.
    fn expand(&self, base: &[Ranked], hard: &Hard) -> Map<u32, (f32, u32)> {
        let mut extra = Map::default();
        if !self.q.expand || self.weight.lexical + self.weight.clues + self.weight.links == 0.0 {
            return extra;
        }
        let index = self.index;
        let mut remaining = 512usize;
        for &seed in base.iter().take(4) {
            if seed.score < 0.35 || remaining == 0 {
                break;
            }
            let r = index.rows[seed.row as usize].as_ref().unwrap();
            let mut offer = |id: u32, factor: f32| {
                if id == seed.row || remaining == 0 {
                    return;
                }
                remaining -= 1;
                let Some(row) = index.rows[id as usize].as_ref() else {
                    return;
                };
                if !hard.accepts(row) {
                    return;
                }
                let bonus = seed.score * factor;
                let slot = extra.entry(id).or_insert((bonus, seed.row));
                if bonus > slot.0 {
                    *slot = (bonus, seed.row)
                }
            };
            for &t in r.links.iter().take(48) {
                if let Some(&id) = index.live.get(index.links.name(t)) {
                    offer(id, 0.085)
                }
            }
            if let Some(t) = index.links.find(&r.id) {
                for &id in index.links.posting(t).iter().rev().take(48) {
                    offer(id, 0.085)
                }
            }
            for &t in r.clues.iter().take(16) {
                let posting = index.clues.posting(t);
                if posting.len() > 32 || posting.len() * 8 > index.rows.len() {
                    continue;
                }
                for &id in posting {
                    offer(id, 0.035)
                }
            }
        }
        extra
    }
}

impl Index {
    /// Preserve the caller's order and generation, sharing a compressed scan
    /// only between eligible pure-vector queries. Bound all scratch by a tile.
    pub(crate) fn search_many(&self, queries: Vec<Query>) -> Result<Vec<SearchResult>> {
        if !self.graph.is_sq4() || queries.len() < 2 || self.vectors.len() <= EXACT_ROWS {
            return queries.into_iter().map(|q| self.search(q)).collect();
        }
        let mut out = Vec::with_capacity(queries.len());
        let mut it = queries.into_iter();
        while it.len() > 0 {
            let mut batch: Vec<_> = it.by_ref().take(16).collect();
            let started = Instant::now();
            for q in &mut batch {
                q.prepare(self.dim)?;
            }
            let mut ready: Vec<_> = (0..batch.len()).map(|_| None).collect();
            let prep_us = started.elapsed().as_secs_f64() * 1e6 / batch.len() as f64;
            let shared = Instant::now();
            let mut requests = Vec::new();
            let mut slots = Vec::new();
            for (i, q) in batch.iter().enumerate() {
                if q.feedback.is_some()
                    || q.vector.is_none()
                    || !q.text.is_empty()
                    || q.mode == Mode::Exact
                    || q.filter != Filter::default()
                {
                    continue;
                }
                let signals = Signals::new(self, q)?;
                if let Some((_, _, ef, false)) = signals.vector_spec(q.limit + q.offset) {
                    requests.push((q.vector.as_deref().unwrap(), ef));
                    slots.push(i);
                }
            }
            let mut shared_us = 0.;
            if requests.len() > 1
                && let Some(rows) = self.vectors.shortlists(&requests)
            {
                for (slot, ids) in slots.into_iter().zip(rows) {
                    ready[slot] = Some(ids);
                }
                shared_us = shared.elapsed().as_secs_f64() * 1e6 / requests.len() as f64;
            }
            for (q, rows) in batch.into_iter().zip(ready) {
                let cost = prep_us + if rows.is_some() { shared_us } else { 0. };
                out.push(self.prepared_search(q, rows, Instant::now(), cost)?);
            }
        }
        Ok(out)
    }

    pub(crate) fn search(&self, mut q: Query) -> Result<SearchResult> {
        let start = Instant::now();
        q.prepare(self.dim)?;
        self.prepared_search(q, None, start, 0.)
    }

    fn prepared_search(
        &self,
        mut q: Query,
        shortlisted: Option<Vec<u32>>,
        start: Instant,
        share_us: f64,
    ) -> Result<SearchResult> {
        let feedback = self.apply_feedback(&mut q)?;
        let signals = Signals::new(self, &q)?;
        let hard = Hard::new(self, &q.filter);
        let needed = q.offset + q.limit;
        let mut stats = SearchStats {
            active_weights: signals.weight,
            feedback,
            version: self.version,
            live: self.live.len(),
            exhaustive: true,
            ..Default::default()
        };
        let seed_count = if q.expand { needed.max(4) } else { needed };
        let probe = signals.bounded_clue(&hard, seed_count, &mut stats.scored);
        let proven = probe.as_ref().is_some_and(|p| p.proven);
        let prior = probe.as_ref().map(|p| p.term);
        // If the bound could not certify the answer, reuse the exact partial
        // top-k for reranking and as entry points to graph search.
        let seeds = probe.as_ref().filter(|p| !p.proven).map(|p| {
            let mut best: Vec<_> = p.top.heap.iter().map(|v| v.0).collect();
            best.sort_unstable_by(|a, b| b.cmp(a));
            best.iter().take(3).map(|v| v.row).collect::<Vec<_>>()
        });
        let mut top = if let Some(p) = probe {
            stats.eligible_scored = p.eligible;
            p.top
        } else {
            Top::new(seed_count)
        };
        let distance = |t: i64| {
            q.near
                .filter(|_| signals.weight.time > 0.0)
                .map_or(0, |v| t.abs_diff(v.at))
        };
        let mut consider = |row: u32| {
            let Some(r) = self.rows[row as usize].as_ref() else {
                return;
            };
            if prior.is_some_and(|term| r.clues.binary_search(&term).is_ok()) {
                return;
            }
            if !hard.accepts(r) {
                return;
            }
            stats.scored += 1;
            let f = signals.features(row, r);
            if f.matched {
                stats.eligible_scored += 1;
                top.add(Ranked {
                    row,
                    score: f.score,
                    timestamp: r.timestamp,
                    distance: distance(r.timestamp),
                });
            }
        };
        if hard.empty() || self.live.is_empty() {
            stats.plan = "empty".into();
        } else if let Some(plan) = signals.vector_only(needed, shortlisted) {
            stats.plan = plan.name.into();
            stats.exhaustive = plan.exhaustive;
            if !plan.exhaustive || plan.name == "vector_rescan" {
                stats.candidate_budget = needed + 1;
                stats.ef_used = signals.width(false).max(q.candidates).max(needed + 1);
            }
            if let Some(hits) = plan.rows {
                for (row, _) in hits {
                    consider(row)
                }
            } else {
                hard.walk(|row| {
                    consider(row);
                    true
                });
            }
        } else if proven {
            stats.plan = "clue_bound".into();
        } else if let Some((plan, rows)) = signals.sparse_exact(&hard, seed_count) {
            stats.plan = plan.into();
            for row in rows {
                consider(row)
            }
        } else if !signals.content
            && signals.weight.importance == 0.0
            && (hard.time_driver()
                || hard.bound()
                    > needed
                        .saturating_mul(8)
                        .max((self.rows.len() / 32).min(PROBE_ROWS)))
        {
            stats.plan = "time_order".into();
            let mut remaining = needed;
            hard.by_time(
                q.near.filter(|_| signals.weight.time > 0.0).map(|v| v.at),
                |row| {
                    let Some(r) = self.rows[row as usize].as_ref() else {
                        return true;
                    };
                    if hard.accepts(r) {
                        consider(row);
                        remaining -= 1
                    }
                    remaining > 0
                },
            );
        } else if q.mode == Mode::Exact
            || (q.mode == Mode::Auto && self.graph.is_flat() && signals.weight.semantic > 0.0)
            || !signals.content
            || hard.bound() <= EXACT_ROWS
            || (q.mode == Mode::Auto
                && hard.bound() <= PROBE_ROWS
                && hard.bound() < self.rows.len())
        {
            stats.plan = if hard.bound() < self.rows.len() {
                "filtered_exact"
            } else {
                "exact"
            }
            .into();
            hard.walk(|row| {
                consider(row);
                true
            });
        } else {
            let mut narrow = Vec::new();
            if hard.time_bound() && q.mode == Mode::Auto {
                hard.by_time(None, |row| {
                    narrow.push(row);
                    narrow.len() <= EXACT_ROWS
                });
            }
            if hard.time_bound() && q.mode == Mode::Auto && narrow.len() <= EXACT_ROWS {
                stats.plan = "time_exact".into();
                for row in narrow {
                    consider(row)
                }
            } else {
                stats.plan = "hybrid".into();
                stats.exhaustive = false;
                let budget = signals.budget(&hard, needed);
                stats.candidate_budget = budget;
                if signals.weight.semantic > 0.0 && !self.graph.is_flat() {
                    stats.ef_used = signals.width(q.filter != Filter::default()).max(budget);
                }
                let pool = signals.collect(&hard, budget, seeds.as_deref());
                for row in pool {
                    consider(row)
                }
                if q.mode == Mode::Auto
                    && (top.heap.len() < needed
                        || (q.min_score > 0.0
                            && top.heap.iter().filter(|r| r.0.score >= q.min_score).count()
                                < needed))
                {
                    // A selective post-filter or many tombstones must not silently
                    // turn an ANN miss into an empty result in automatic mode.
                    stats.plan = "fallback_exact".into();
                    stats.exhaustive = true;
                    top = Top::new(needed.max(4));
                    stats.eligible_scored = 0;
                    hard.walk(|row| {
                        if let Some(r) =
                            self.rows[row as usize].as_ref().filter(|r| hard.accepts(r))
                        {
                            stats.scored += 1;
                            let f = signals.features(row, r);
                            if f.matched {
                                stats.eligible_scored += 1;
                                top.add(Ranked {
                                    row,
                                    score: f.score,
                                    timestamp: r.timestamp,
                                    distance: distance(r.timestamp),
                                });
                            }
                        }
                        true
                    });
                }
            }
        }
        let mut final_rows = top.sorted();
        let extra = signals.expand(&final_rows, &hard);
        if !extra.is_empty() {
            stats.expanded = extra.len();
            final_rows.retain(|rank| !extra.contains_key(&rank.row));
            for (&row, &(bonus, _)) in &extra {
                let r = self.rows[row as usize].as_ref().unwrap();
                let f = signals.features(row, r);
                // A graph-only match has no time/importance boost of its own.
                let score = if f.matched {
                    f.score + (1.0 - f.score) * bonus
                } else {
                    bonus
                };
                final_rows.push(Ranked {
                    row,
                    score,
                    timestamp: r.timestamp,
                    distance: distance(r.timestamp),
                });
            }
            final_rows.sort_unstable_by(|a, b| b.cmp(a));
        }
        let hits = final_rows
            .into_iter()
            .filter(|r| r.score >= q.min_score)
            .skip(q.offset)
            .take(q.limit)
            .map(|r| signals.hit(r, extra.get(&r.row).map(|v| v.1)))
            .collect();
        stats.elapsed_us = share_us + start.elapsed().as_secs_f64() * 1e6;
        Ok(SearchResult { hits, stats })
    }
}
