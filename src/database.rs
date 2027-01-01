use crate::{index::Index, model::*, storage::Journal};
use parking_lot::RwLock;
use std::path::Path;

struct State {
    index: Index,
    journal: Option<Journal>,
}

/// Multiple readers can query a consistent generation concurrently. Each write
/// batch is validated and durably committed before it becomes visible.
pub struct Database {
    state: RwLock<State>,
}

impl Database {
    /// Use dimension 0 for lexical, graph, clue and time retrieval without embeddings.
    pub fn in_memory(dimension: usize) -> Result<Self> {
        Self::in_memory_with_graph(dimension, GraphConfig::default())
    }
    pub fn in_memory_with_graph(dimension: usize, graph: GraphConfig) -> Result<Self> {
        Ok(Self {
            state: RwLock::new(State {
                index: Index::new(dimension, graph)?,
                journal: None,
            }),
        })
    }
    /// Use a dedicated application-owned directory. Only one handle opens it at a time.
    pub fn open(path: impl AsRef<Path>, dimension: usize) -> Result<Self> {
        Self::open_with_graph(path, dimension, GraphConfig::default())
    }
    pub fn open_with_graph(
        path: impl AsRef<Path>,
        dimension: usize,
        graph: GraphConfig,
    ) -> Result<Self> {
        let (journal, mut index) = Journal::open(path.as_ref(), dimension, graph)?;
        index.vectors.warm_codes();
        Ok(Self {
            state: RwLock::new(State {
                index,
                journal: Some(journal),
            }),
        })
    }

    pub fn upsert(&self, memory: Memory) -> Result<u64> {
        self.apply(Batch {
            upsert: vec![memory],
            delete: vec![],
        })
    }
    pub fn delete(&self, id: impl Into<String>) -> Result<u64> {
        self.apply(Batch {
            upsert: vec![],
            delete: vec![id.into()],
        })
    }
    pub fn apply(&self, mut batch: Batch) -> Result<u64> {
        let mut state = self.state.write();
        let State { index, journal } = &mut *state;
        index.prepare(&mut batch)?;
        batch
            .delete
            .retain(|id| index.live.contains_key(id.as_str()));
        if batch.upsert.is_empty() && batch.delete.is_empty() {
            return Ok(index.version);
        }
        let version = index.version + 1;
        if let Some(log) = journal {
            log.append(&batch, version)?
        }
        index.apply(batch);
        Ok(version)
    }
    pub fn get(&self, id: &str) -> Option<Memory> {
        let state = self.state.read();
        let index = &state.index;
        index.memory(*index.live.get(id)?)
    }
    pub fn search(&self, query: Query) -> Result<SearchResult> {
        self.state.read().index.search(query)
    }
    /// Mean of live unit vectors, excluding missing vectors and tombstones.
    /// First call scans live rows. Subsequent writes maintain the sum incrementally.
    pub fn vector_mean(&self) -> Option<Vec<f32>> {
        self.state.read().index.vector_mean()
    }
    /// Evaluate all queries against the same generation.
    pub fn search_many(&self, queries: Vec<Query>) -> Result<Vec<SearchResult>> {
        self.state.read().index.search_many(queries)
    }
    pub fn stats(&self) -> Stats {
        let state = self.state.read();
        let index = &state.index;
        let log = state.journal.as_ref();
        Stats {
            version: index.version,
            dimension: index.dim,
            graph: index.graph,
            live: index.live.len(),
            rows: index.rows.len(),
            tombstones: index.rows.len() - index.live.len(),
            vectors: index.vectors.len(),
            clue_terms: index.clues.names.len(),
            tag_terms: index.tags.names.len(),
            vector_index_bytes: index.vectors.estimated_bytes(),
            lexical_index_bytes: index.lexical.estimated_bytes(),
            log_bytes: log.map_or(0, |j| j.size),
            snapshot_loaded: log.is_some_and(|j| j.loaded),
            recovered_tail_bytes: log.map_or(0, |j| j.recovered),
        }
    }
    /// Fingerprints of the native canonical dictionaries, used only for
    /// conservative shard pruning. A collision can retain an extra shard.
    /// Missing summaries and oversized dictionaries must never drop results.
    pub(crate) fn label_hashes(&self) -> [Option<Vec<u32>>; 2] {
        let state = self.state.read();
        [&state.index.clues, &state.index.tags].map(|terms| {
            (terms.names.len() <= 32_768).then(|| {
                terms
                    .names
                    .iter()
                    .map(|s| crc32fast::hash(s.as_bytes()))
                    .collect()
            })
        })
    }
    /// Save an optional acceleration snapshot. Durability does not require this call.
    pub fn checkpoint(&self) -> Result<()> {
        let mut state = self.state.write();
        let State { index, journal } = &mut *state;
        if let Some(log) = journal {
            log.checkpoint(index)?
        }
        Ok(())
    }

    /// Rebuild from live rows, reclaiming stale vector nodes, terms and log frames.
    /// May temporarily require space for both generations.
    pub fn compact(&self) -> Result<()> {
        let mut state = self.state.write();
        let State { index, journal } = &mut *state;
        if index.live.len() == index.rows.len() {
            return Ok(());
        }
        let mut fresh = Index::new(index.dim, index.graph)?;
        fresh.rows.reserve(index.live.len());
        fresh.live.reserve(index.live.len());
        let mut batch = Batch::default();
        for row in 0..index.rows.len() as u32 {
            if let Some(m) = index.memory(row) {
                batch.upsert.push(m);
                if batch.upsert.len() >= 256 {
                    fresh.apply(std::mem::take(&mut batch))
                }
            }
        }
        if !batch.upsert.is_empty() {
            fresh.apply(batch)
        }
        fresh.version = index
            .version
            .checked_add(1)
            .ok_or_else(|| Error::Invalid("version overflow".into()))?;
        if let Some(log) = journal {
            log.rewrite(&fresh)?
        }
        *index = fresh;
        Ok(())
    }
}
