use crate::{Database, Error, Result, protocol::*};
use parking_lot::RwLock;
use serde::Deserialize;
use std::{
    collections::HashMap,
    ffi::{CStr, CString, c_char},
    panic::{AssertUnwindSafe, catch_unwind},
    sync::{
        Arc, OnceLock,
        atomic::{AtomicU64, Ordering},
    },
};

static NEXT: AtomicU64 = AtomicU64::new(1);
static HANDLES: OnceLock<RwLock<HashMap<u64, Arc<Database>>>> = OnceLock::new();
fn handles() -> &'static RwLock<HashMap<u64, Arc<Database>>> {
    HANDLES.get_or_init(Default::default)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Options {
    path: Option<String>,
    dimension: usize,
    #[serde(default)]
    graph: crate::GraphConfig,
}

fn respond(f: impl FnOnce() -> Result<String>) -> *mut c_char {
    let result = catch_unwind(AssertUnwindSafe(f))
        .unwrap_or_else(|_| Err(Error::Invalid("native operation panicked".into())));
    CString::new(result.unwrap_or_else(failure))
        .expect("JSON contains no NUL")
        .into_raw()
}

/// # Safety
/// options must be a readable, NUL-terminated, UTF-8 JSON string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mb_open(options: *const c_char) -> *mut c_char {
    respond(|| {
        if options.is_null() {
            return Err(Error::Invalid("null options".into()));
        }
        // SAFETY: the caller guarantees a readable C string for this invocation.
        let input = unsafe { CStr::from_ptr(options) }
            .to_str()
            .map_err(|_| Error::Invalid("invalid UTF-8".into()))?;
        let opts: Options = parse(input)?;
        let db = if let Some(path) = opts.path {
            Database::open_with_graph(path, opts.dimension, opts.graph)?
        } else {
            Database::in_memory_with_graph(opts.dimension, opts.graph)?
        };
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        handles().write().insert(id, Arc::new(db));
        Ok(success(id))
    })
}

/// # Safety
/// command points to NUL-terminated UTF-8. When len > 0, vector must point to
/// len contiguous, aligned, initialized floats. Inputs are borrowed until return.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mb_execute(
    id: u64,
    command: *const c_char,
    vector: *const f32,
    len: usize,
) -> *mut c_char {
    respond(|| {
        const MAX_FLOATS: usize = 128 * 1024 * 1024 / size_of::<f32>();
        if command.is_null()
            || len > MAX_FLOATS
            || (len > 0 && (vector.is_null() || !vector.is_aligned()))
        {
            return Err(Error::Invalid("invalid pointer or vector size".into()));
        }
        let db = handles()
            .read()
            .get(&id)
            .cloned()
            .ok_or_else(|| Error::Invalid("closed handle".into()))?;
        // SAFETY: the caller guarantees both input buffers live through dispatch.
        let input = unsafe { CStr::from_ptr(command) }
            .to_str()
            .map_err(|_| Error::Invalid("invalid UTF-8".into()))?;
        let v = (len > 0).then(|| unsafe { std::slice::from_raw_parts(vector, len) });
        dispatch(&db, input, v)
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn mb_close(id: u64) {
    let db = handles().write().remove(&id);
    drop(db);
}

/// # Safety
/// ptr must be null or an unmodified return value of mb_open/mb_execute.
/// Ownership must be transferred back exactly once.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mb_free(ptr: *mut c_char) {
    if !ptr.is_null() {
        // SAFETY: paired with CString::into_raw in respond.
        drop(unsafe { CString::from_raw(ptr) });
    }
}
