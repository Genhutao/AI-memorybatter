use crate::timeline::Timeline;
use crate::{
    lexical::{LexicalIndex, canonical},
    model::*,
    vector::{VectorIndex, normalize},
};
use ahash::{AHashMap as Map, AHashSet as Set};
use serde::{Deserialize, Serialize};
use std::sync::{Arc, OnceLock};

pub(crate) const MAX_DIM: usize = 16_384;
pub(crate) const MAX_TEXT: usize = 4 * 1024 * 1024;
pub(crate) const MAX_FIELDS: usize = 1024;
const MAX_KEY: usize = 4096;

#[derive(Default, Serialize, Deserialize)]
pub(crate) struct Terms {
    pub(crate) ids: Map<Arc<str>, u32>,
    pub(crate) names: Vec<Arc<str>>,
    pub(crate) postings: Vec<Vec<u32>>,
}

impl Terms {
    fn add(&mut self, key: String, row: u32) -> u32 {
        let term = if let Some(&term) = self.ids.get(key.as_str()) {
            term
        } else {
            let term = self.names.len() as u32;
            let value = Arc::<str>::from(key);
            self.ids.insert(value.clone(), term);
            self.names.push(value);
            self.postings.push(Vec::new());
            term
        };
        self.postings[term as usize].push(row);
        term
    }
    fn add_all(&mut self, keys: impl IntoIterator<Item = String>, row: u32) -> Box<[u32]> {
        let mut terms: Vec<_> = keys.into_iter().map(|key| self.add(key, row)).collect();
        terms.sort_unstable();
        terms.into_boxed_slice()
    }
    pub(crate) fn find(&self, s: &str) -> Option<u32> {
        self.ids.get(s).copied()
    }
    pub(crate) fn posting(&self, term: u32) -> &[u32] {
        &self.postings[term as usize]
    }
    pub(crate) fn name(&self, term: u32) -> &str {
        &self.names[term as usize]
    }
    pub(crate) fn strings(&self, ids: &[u32]) -> Vec<String> {
        ids.iter().map(|&id| self.name(id).to_owned()).collect()
    }
}

#[derive(Serialize, Deserialize)]
pub(crate) struct Row {
    pub(crate) id: Arc<str>,
    pub(crate) text: Box<str>,
    pub(crate) timestamp: i64,
    pub(crate) clues: Box<[u32]>,
    pub(crate) tags: Box<[u32]>,
    pub(crate) attrs: Box<[u32]>,
    pub(crate) links: Box<[u32]>,
    pub(crate) importance: f32,
}

#[derive(Serialize, Deserialize)]
pub(crate) struct Index {
    pub(crate) dim: usize,
    pub(crate) graph: GraphConfig,
    pub(crate) version: u64,
    pub(crate) rows: Vec<Option<Row>>,
    pub(crate) live: Map<Arc<str>, u32>,
    pub(crate) time: Timeline,
    pub(crate) clues: Terms,
    pub(crate) clue_bitmaps: crate::clue_bitmap::ClueBitmaps,
    pub(crate) tags: Terms,
    pub(crate) attrs: Terms,
    pub(crate) links: Terms,
    pub(crate) vectors: VectorIndex,
    pub(crate) lexical: LexicalIndex,
    // Derived only when used. Old snapshots keep their original layout.
    #[serde(skip)]
    vector_sum: OnceLock<VectorSum>,
}

struct VectorSum {
    sum: Vec<f64>,
    count: usize,
}

impl VectorSum {
    fn add(&mut self, vector: &[f32]) {
        for (v, &x) in self.sum.iter_mut().zip(vector) {
            *v += f64::from(x);
        }
        self.count += 1;
    }

    fn remove(&mut self, vector: &[f32]) {
        self.count -= 1;
        if self.count == 0 {
            self.sum.fill(0.);
        } else {
            for (v, &x) in self.sum.iter_mut().zip(vector) {
                *v -= f64::from(x);
            }
        }
    }
}

pub(crate) fn check_key(s: &str) -> Result<()> {
    if s.trim().is_empty() || s.len() > MAX_KEY || s.contains('\0') {
        return invalid("IDs, keys and terms must contain 1..4096 UTF-8 bytes, without NUL");
    }
    Ok(())
}

pub(crate) fn prepare_keys(keys: &mut Vec<String>, canonicalize: bool) -> Result<()> {
    if keys.len() > MAX_FIELDS {
        return invalid("too many terms in a field");
    }
    for v in &mut *keys {
        check_key(v)?;
        if canonicalize {
            *v = canonical(v);
            check_key(v)?;
        }
    }
    keys.sort_unstable();
    keys.dedup();
    Ok(())
}

pub(crate) fn check_attrs(attrs: &Fields) -> Result<()> {
    if attrs.len() > MAX_FIELDS {
        return invalid("too many attributes");
    }
    for (k, v) in attrs {
        check_key(k)?;
        check_attr_value(v)?;
    }
    Ok(())
}

pub(crate) fn check_attr_value(value: &str) -> Result<()> {
    if value.len() > MAX_KEY || value.contains('\0') {
        return invalid("invalid attribute value");
    }
    Ok(())
}

pub(crate) fn prepare_vector(v: &mut [f32], dim: usize) -> Result<()> {
    if dim == 0 || v.len() != dim {
        return invalid(format!(
            "expected a nonzero vector dimension of {dim}, got {}",
            v.len()
        ));
    }
    if !normalize(v) {
        return invalid("vector must be finite and nonzero");
    }
    Ok(())
}

pub(crate) fn attr_name(k: &str, v: &str) -> String {
    format!("{k}\0{v}")
}

impl Index {
    pub(crate) fn new(dim: usize, graph: GraphConfig) -> Result<Self> {
        if !graph.is_flat()
            && !graph.is_sq4()
            && (!(2..=64).contains(&graph.m) || !(graph.m..=4096).contains(&graph.ef_construction))
        {
            return invalid(
                "graph requires 2 <= m <= 64 and m <= ef_construction <= 4096, (0,0) for flat, or (0,4) for SQ4",
            );
        }
        if dim > MAX_DIM {
            return invalid(format!("dimension exceeds {MAX_DIM}"));
        }
        Ok(Self {
            dim,
            graph,
            version: 0,
            rows: Vec::new(),
            live: Map::default(),
            time: Timeline::default(),
            clues: Terms::default(),
            clue_bitmaps: Default::default(),
            tags: Terms::default(),
            attrs: Terms::default(),
            links: Terms::default(),
            vectors: VectorIndex::with_params(dim.max(1), graph.m, graph.ef_construction),
            lexical: LexicalIndex::new(),
            vector_sum: OnceLock::new(),
        })
    }

    pub(crate) fn prepare(&self, batch: &mut Batch) -> Result<()> {
        if batch.upsert.is_empty() && batch.delete.is_empty() {
            return invalid("empty batch");
        }
        if self.rows.len().saturating_add(batch.upsert.len()) >= u32::MAX as usize {
            return invalid("row limit reached; compact or start a new shard");
        }
        self.version
            .checked_add(1)
            .ok_or_else(|| Error::Invalid("version overflow".into()))?;
        let mut keys = Set::with_capacity(batch.delete.len() + batch.upsert.len());
        for key in &batch.delete {
            check_key(key)?;
            if !keys.insert(key.as_str()) {
                return invalid("repeated ID in batch");
            }
        }
        let mut counts = [
            self.clues.names.len(),
            self.tags.names.len(),
            self.attrs.names.len(),
            self.links.names.len(),
        ];
        for m in &mut batch.upsert {
            check_key(&m.id)?;
            if !keys.insert(&m.id) {
                return invalid("repeated ID in batch");
            }
            if m.text.len() > MAX_TEXT {
                return invalid("text exceeds 4 MiB");
            }
            if !(0.0..=1.0).contains(&m.importance) {
                return invalid("importance must be in 0..=1");
            }
            if let Some(v) = m.vector.as_mut() {
                prepare_vector(v, self.dim)?
            }
            prepare_keys(&mut m.clues, true)?;
            prepare_keys(&mut m.tags, true)?;
            prepare_keys(&mut m.links, false)?;
            check_attrs(&m.attrs)?;
            counts[0] += m.clues.len();
            counts[1] += m.tags.len();
            counts[2] += m.attrs.len();
            counts[3] += m.links.len();
        }
        if counts.iter().any(|&n| n >= u32::MAX as usize) {
            return invalid("term limit reached; start a new shard");
        }
        Ok(())
    }

    pub(crate) fn vector_mean(&self) -> Option<Vec<f32>> {
        let totals = self.vector_sum.get_or_init(|| {
            let mut totals = VectorSum {
                sum: vec![0.; self.dim],
                count: 0,
            };
            for (i, row) in self.rows.iter().enumerate() {
                if row.is_some()
                    && let Some(v) = self.vectors.get(i as u32)
                {
                    totals.add(v);
                }
            }
            totals
        });
        (totals.count != 0).then(|| {
            totals
                .sum
                .iter()
                .map(|x| (x / totals.count as f64) as f32)
                .collect()
        })
    }

    fn retire_row(&mut self, row: u32) {
        if let Some(sum) = self.vector_sum.get_mut()
            && let Some(v) = self.vectors.get(row)
        {
            sum.remove(v);
        }
        self.rows[row as usize] = None;
    }

    // The entire batch is validated and committed to the WAL before this point.
    pub(crate) fn apply(&mut self, batch: Batch) {
        for key in batch.delete {
            if let Some(row) = self.live.remove(key.as_str()) {
                self.retire_row(row);
            }
        }
        self.rows.reserve(batch.upsert.len());
        self.live.reserve(batch.upsert.len());
        for m in batch.upsert {
            let row = self.rows.len() as u32;
            let key = Arc::<str>::from(m.id);
            if let Some(old) = self.live.insert(key.clone(), row) {
                self.retire_row(old);
            }
            if let Some(v) = m.vector {
                if let Some(sum) = self.vector_sum.get_mut() {
                    sum.add(&v);
                }
                self.vectors.insert(row, &v)
            }
            self.lexical.insert(row, &m.text);
            self.time.push(m.timestamp, row);
            let clues = self.clues.add_all(m.clues, row);
            for &term in &clues {
                self.clue_bitmaps.update(term, self.clues.posting(term));
            }
            self.rows.push(Some(Row {
                id: key,
                text: m.text.into_boxed_str(),
                timestamp: m.timestamp,
                clues,
                tags: self.tags.add_all(m.tags, row),
                attrs: self
                    .attrs
                    .add_all(m.attrs.into_iter().map(|(k, v)| attr_name(&k, &v)), row),
                links: self.links.add_all(m.links, row),
                importance: m.importance,
            }));
        }
        self.version += 1;
    }

    pub(crate) fn fields(&self, r: &Row) -> Fields {
        r.attrs
            .iter()
            .filter_map(|&id| self.attrs.name(id).split_once('\0'))
            .map(|(k, v)| (k.to_owned(), v.to_owned()))
            .collect()
    }

    pub(crate) fn memory(&self, row: u32) -> Option<Memory> {
        let r = self.rows.get(row as usize)?.as_ref()?;
        Some(Memory {
            id: r.id.to_string(),
            text: r.text.to_string(),
            timestamp: r.timestamp,
            clues: self.clues.strings(&r.clues),
            tags: self.tags.strings(&r.tags),
            attrs: self.fields(r),
            links: self.links.strings(&r.links),
            importance: r.importance,
            vector: self.vectors.get(row).map(<[f32]>::to_vec),
        })
    }
}
