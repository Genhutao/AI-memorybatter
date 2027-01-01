use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub type Fields = BTreeMap<String, String>;
pub type Result<T> = std::result::Result<T, Error>;

/// Graph parameters affect RAM, construction time and candidate recall.
/// The WAL stores logical records, so reopening with other settings is safe.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct GraphConfig {
    pub m: usize,
    pub ef_construction: usize,
}

impl Default for GraphConfig {
    fn default() -> Self {
        Self {
            m: 16,
            ef_construction: 100,
        }
    }
}

impl GraphConfig {
    /// Store vectors without neighbor lists. Best for small immutable shards,
    /// tight predicate filters, or workloads requiring exhaustive scoring.
    pub const fn flat() -> Self {
        Self {
            m: 0,
            ef_construction: 0,
        }
    }

    pub const fn is_flat(self) -> bool {
        self.m == 0 && self.ef_construction == 0
    }

    /// Four-bit scalar shortlist plus full-precision reranking, without graph edges.
    /// With m=0 the second configuration field encodes the quantizer bit width.
    pub const fn sq4() -> Self {
        Self {
            m: 0,
            ef_construction: 4,
        }
    }

    pub const fn is_sq4(self) -> bool {
        self.m == 0 && self.ef_construction == 4
    }
}

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("invalid input: {0}")]
    Invalid(String),
    #[error("database already open: {0}")]
    Busy(String),
    #[error("corrupt database: {0}")]
    Corrupt(String),
    #[error("I/O: {0}")]
    Io(#[from] std::io::Error),
    #[error("serialization: {0}")]
    Codec(#[from] bincode::Error),
    #[error("write failed; reopen the database before continuing")]
    WriteFailed,
}

pub(crate) fn invalid<T>(reason: impl Into<String>) -> Result<T> {
    Err(Error::Invalid(reason.into()))
}

/// All timestamps are Unix seconds (UTC). IDs are opaque and case-sensitive.
#[derive(Default, Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct Memory {
    pub id: String,
    pub text: String,
    pub timestamp: i64,
    pub clues: Vec<String>,
    pub tags: Vec<String>,
    pub attrs: Fields,
    pub links: Vec<String>,
    pub importance: f32,
    pub vector: Option<Vec<f32>>,
}

impl Memory {
    pub fn new(id: impl Into<String>, text: impl Into<String>, timestamp: i64) -> Self {
        Self {
            id: id.into(),
            text: text.into(),
            timestamp,
            ..Self::default()
        }
    }
}

#[derive(Clone, Default, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Batch {
    pub upsert: Vec<Memory>,
    pub delete: Vec<String>,
}

/// A half-open interval over an attribute containing a signed decimal integer.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct IntegerRange {
    pub gte: Option<i64>,
    pub lt: Option<i64>,
}

/// Each nonempty field is ANDed with the other fields. 'until' is exclusive.
#[derive(Clone, Default, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Filter {
    pub ids: Vec<String>,
    pub exclude_ids: Vec<String>,
    pub all_clues: Vec<String>,
    pub any_clues: Vec<String>,
    /// Require at least one term from each of these independent alternatives.
    pub clue_groups: Vec<Vec<String>>,
    pub exclude_clues: Vec<String>,
    pub all_tags: Vec<String>,
    pub any_tags: Vec<String>,
    pub tag_groups: Vec<Vec<String>>,
    pub exclude_tags: Vec<String>,
    pub attrs: Fields,
    /// Reject a row if any key has one of the listed case-sensitive values.
    pub exclude_attrs: BTreeMap<String, Vec<String>>,
    pub ranges: BTreeMap<String, IntegerRange>,
    pub from: Option<i64>,
    pub until: Option<i64>,
    pub contains: Vec<String>,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Near {
    pub at: i64,
    pub half_life: f64,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Weights {
    pub semantic: f32,
    pub lexical: f32,
    pub clues: f32,
    pub links: f32,
    pub time: f32,
    pub importance: f32,
}

impl Default for Weights {
    fn default() -> Self {
        Self {
            semantic: 0.76,
            lexical: 0.04,
            clues: 0.34,
            links: 0.25,
            time: 0.16,
            importance: 0.0,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Mode {
    #[default]
    Auto,
    Exact,
    Fast,
}

/// Adaptive fusion suppresses incidental word overlap and emphasizes explicit
/// alphanumeric identifiers. Linear uses the supplied weights literally.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Fusion {
    #[default]
    Adaptive,
    Linear,
}

/// Query-local relevance feedback. Example memories are never modified.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Feedback {
    pub positive: Vec<String>,
    pub negative: Vec<String>,
    pub positive_weight: f32,
    pub negative_weight: f32,
    pub infer_clues: bool,
    pub exclude_examples: bool,
}
impl Default for Feedback {
    fn default() -> Self {
        Self {
            positive: vec![],
            negative: vec![],
            positive_weight: 0.75,
            negative_weight: 0.25,
            infer_clues: true,
            exclude_examples: true,
        }
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct FeedbackInfo {
    pub positive_vectors: usize,
    pub negative_vectors: usize,
    pub inferred_clues: Vec<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Query {
    pub text: String,
    pub vector: Option<Vec<f32>>,
    pub clues: Vec<String>,
    pub related_to: Vec<String>,
    pub feedback: Option<Feedback>,
    pub filter: Filter,
    pub near: Option<Near>,
    pub weights: Weights,
    pub fusion: Fusion,
    pub mode: Mode,
    pub limit: usize,
    pub offset: usize,
    pub min_score: f32,
    pub ef: usize,
    pub candidates: usize,
    pub expand: bool,
    pub explain: bool,
    pub include_text: bool,
}

impl Default for Query {
    fn default() -> Self {
        Self {
            text: String::new(),
            vector: None,
            clues: Vec::new(),
            related_to: Vec::new(),
            feedback: None,
            filter: Filter::default(),
            near: None,
            weights: Weights::default(),
            fusion: Fusion::Adaptive,
            mode: Mode::Auto,
            limit: 10,
            offset: 0,
            min_score: 0.0,
            ef: 0,
            candidates: 64,
            expand: true,
            explain: true,
            include_text: true,
        }
    }
}

/// Raw features before normalization. Semantic is a cosine (-1..1).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Evidence {
    pub direct_match: bool,
    pub semantic: Option<f32>,
    pub lexical: f32,
    pub lexical_used: f32,
    pub identifier_coverage: f32,
    pub event_coverage: f32,
    pub clue_coverage: f32,
    pub matched_clues: Vec<String>,
    pub link_coverage: f32,
    pub matched_links: Vec<String>,
    pub time: f32,
    pub importance: f32,
    pub agreement_bonus: f32,
    pub expansion_bonus: f32,
    pub via: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Hit {
    pub id: String,
    pub score: f32,
    pub timestamp: i64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
    pub clues: Vec<String>,
    pub tags: Vec<String>,
    pub attrs: Fields,
    pub links: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub evidence: Option<Evidence>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct SearchStats {
    pub version: u64,
    pub live: usize,
    pub plan: String,
    pub exhaustive: bool,
    pub scored: usize,
    pub eligible_scored: usize,
    pub expanded: usize,
    pub active_weights: Weights,
    pub ef_used: usize,
    pub candidate_budget: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub feedback: Option<FeedbackInfo>,
    pub elapsed_us: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SearchResult {
    pub hits: Vec<Hit>,
    pub stats: SearchStats,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Stats {
    pub version: u64,
    pub dimension: usize,
    pub graph: GraphConfig,
    pub live: usize,
    pub rows: usize,
    pub tombstones: usize,
    pub vectors: usize,
    pub clue_terms: usize,
    pub tag_terms: usize,
    pub vector_index_bytes: usize,
    pub lexical_index_bytes: usize,
    pub log_bytes: u64,
    pub snapshot_loaded: bool,
    pub recovered_tail_bytes: u64,
}
