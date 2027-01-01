//! Line-oriented command interface shared by the CLI and the optional C ABI.
use crate::{Batch, Database, Error, Memory, Query, Result};
use serde::{Deserialize, Serialize};

#[derive(Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
enum Request {
    Apply {
        batch: Batch,
        #[serde(default)]
        vector_rows: Vec<usize>,
    },
    Upsert {
        memory: Memory,
    },
    Delete {
        id: String,
    },
    Get {
        id: String,
    },
    Search {
        query: Box<Query>,
    },
    SearchMany {
        queries: Vec<Query>,
        #[serde(default)]
        vector_rows: Vec<usize>,
    },
    Stats,
    VectorMean,
    LabelHashes,
    HashLabels {
        labels: Vec<String>,
    },
    Checkpoint,
    Compact,
}

#[derive(Serialize)]
struct Response<T: Serialize> {
    ok: bool,
    result: T,
}

pub(crate) fn success(value: impl Serialize) -> String {
    serde_json::to_string(&Response {
        ok: true,
        result: value,
    })
    .expect("serializable response")
}

pub(crate) fn failure(err: impl ToString) -> String {
    serde_json::json!({"ok":false,"error":err.to_string()}).to_string()
}

pub(crate) fn parse<'a, T: Deserialize<'a>>(input: &'a str) -> Result<T> {
    serde_json::from_str(input).map_err(|e| Error::Invalid(e.to_string()))
}

/// Attach one dense f32 matrix to a possibly sparse list of records. This
/// operates on owned request data only, ahead of validation and WAL commit.
fn attach<T>(
    rows: &mut [T],
    indices: &[usize],
    packed: Option<&[f32]>,
    slot: impl Fn(&mut T) -> &mut Option<Vec<f32>>,
) -> Result<()> {
    let Some(data) = packed else {
        return if indices.is_empty() {
            Ok(())
        } else {
            crate::model::invalid("vector_rows requires a binary buffer")
        };
    };
    if indices.is_empty()
        || data.is_empty()
        || !data.len().is_multiple_of(indices.len())
        || !indices.windows(2).all(|pair| pair[0] < pair[1])
        || indices.last().is_some_and(|&i| i >= rows.len())
    {
        return crate::model::invalid("invalid packed vector matrix or vector_rows");
    }
    let dimension = data.len() / indices.len();
    if dimension > crate::index::MAX_DIM {
        return crate::model::invalid("packed vector dimension exceeds limit");
    }
    for (&index, vector) in indices.iter().zip(data.chunks_exact(dimension)) {
        let dest = slot(&mut rows[index]);
        if dest.is_some() {
            return crate::model::invalid("vector supplied twice in one row");
        }
        *dest = Some(vector.to_vec());
    }
    Ok(())
}

pub(crate) fn dispatch(db: &Database, input: &str, vector: Option<&[f32]>) -> Result<String> {
    let request: Request = parse(input)?;
    if vector.is_some()
        && !matches!(
            request,
            Request::Search { .. } | Request::Apply { .. } | Request::SearchMany { .. }
        )
    {
        return Err(Error::Invalid(
            "binary vectors require search, apply or search_many".into(),
        ));
    }
    Ok(match request {
        Request::Apply {
            mut batch,
            vector_rows,
        } => {
            attach(&mut batch.upsert, &vector_rows, vector, |m| &mut m.vector)?;
            success(db.apply(batch)?)
        }
        Request::Upsert { memory } => success(db.upsert(memory)?),
        Request::Delete { id } => success(db.delete(id)?),
        Request::Get { id } => success(db.get(&id)),
        Request::Search { mut query } => {
            if let Some(v) = vector {
                if v.len() > crate::index::MAX_DIM {
                    return crate::model::invalid("query vector dimension exceeds limit");
                }
                if query.vector.is_some() {
                    return Err(Error::Invalid("two query vectors supplied".into()));
                }
                query.vector = Some(v.to_vec());
            }
            success(db.search(*query)?)
        }
        Request::SearchMany {
            mut queries,
            vector_rows,
        } => {
            attach(&mut queries, &vector_rows, vector, |q| &mut q.vector)?;
            success(db.search_many(queries)?)
        }
        Request::Stats => success(db.stats()),
        Request::VectorMean => success(db.vector_mean()),
        Request::LabelHashes => success(db.label_hashes()),
        Request::HashLabels { labels } => {
            if labels.len() > 6 * crate::index::MAX_FIELDS {
                return crate::model::invalid("too many label probes");
            }
            let hashes: Vec<_> = labels
                .into_iter()
                .map(|s| crc32fast::hash(crate::lexical::canonical(&s).as_bytes()))
                .collect();
            success(hashes)
        }
        Request::Checkpoint => {
            db.checkpoint()?;
            success(())
        }
        Request::Compact => {
            db.compact()?;
            success(())
        }
    })
}

/// Always returns a JSON object with either {"ok":true,"result":...} or
/// {"ok":false,"error":"..."} so one invalid request cannot desynchronize a client.
pub fn execute(db: &Database, input: &str) -> String {
    dispatch(db, input, None).unwrap_or_else(failure)
}
