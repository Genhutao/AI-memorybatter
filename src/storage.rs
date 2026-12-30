//! Local storage for trusted application-owned directories. A checksummed frame
//! is the unit of recovery. Snapshots are optional, disposable acceleration data.
use crate::{index::Index, model::*};
use crc32fast::Hasher;
use std::{
    fs::{self, File, OpenOptions},
    io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
    time::{SystemTime, UNIX_EPOCH},
};

const WAL_MAGIC: &[u8; 8] = b"MBWAL001";
const SNAP_MAGIC: &[u8; 8] = b"MBSNP006";
const HEADER: u64 = 24;
const FRAME: u64 = 20;
const MAX_FRAME: usize = 128 * 1024 * 1024;

pub(crate) struct Journal {
    dir: PathBuf,
    wal: File,
    nonce: u64,
    pub(crate) size: u64,
    pub(crate) recovered: u64,
    pub(crate) loaded: bool,
    pub(crate) failed: bool,
    // The entire directory is exclusively opened, including during WAL replacement.
    _guard: File,
}

fn crc(data: &[u8]) -> [u8; 4] {
    crc32fast::hash(data).to_le_bytes()
}
fn u32_at(data: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(data[offset..offset + 4].try_into().unwrap())
}
fn u64_at(data: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes(data[offset..offset + 8].try_into().unwrap())
}

fn init(wal: &mut File, dim: usize) -> Result<u64> {
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos() as u64;
    let mut header = Vec::with_capacity(HEADER as usize);
    header.extend(WAL_MAGIC);
    header.extend((dim as u32).to_le_bytes());
    header.extend(nonce.to_le_bytes());
    header.extend(crc(&header));
    wal.write_all(&header)?;
    wal.sync_all()?;
    Ok(nonce)
}

fn frame(batch: &Batch, version: u64) -> Result<Vec<u8>> {
    let length = bincode::serialized_size(batch)?;
    if length > MAX_FRAME as u64 {
        return invalid("batch exceeds 128 MiB; split into smaller batches");
    }
    let mut bytes = Vec::with_capacity(length as usize + FRAME as usize);
    bytes.resize(FRAME as usize, 0);
    bincode::serialize_into(&mut bytes, batch)?;
    let checksum = crc(&bytes[FRAME as usize..]);
    bytes[..4].copy_from_slice(&(length as u32).to_le_bytes());
    bytes[4..8].copy_from_slice(&checksum);
    bytes[8..16].copy_from_slice(&version.to_le_bytes());
    let head_crc = crc(&bytes[..16]);
    bytes[16..20].copy_from_slice(&head_crc);
    Ok(bytes)
}

fn sync_directory(dir: &Path) -> Result<()> {
    #[cfg(unix)]
    File::open(dir)?.sync_all()?;
    #[cfg(not(unix))]
    let _ = dir;
    Ok(())
}

struct CheckedWriter<W>(W, Hasher);
impl<W: Write> Write for CheckedWriter<W> {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let n = self.0.write(buf)?;
        self.1.update(&buf[..n]);
        Ok(n)
    }
    fn flush(&mut self) -> std::io::Result<()> {
        self.0.flush()
    }
}

fn checked_hash(file: &mut File, limit: u64) -> std::io::Result<[u8; 4]> {
    let mut state = Hasher::new();
    let mut block = vec![0; limit.min(1024 * 1024) as usize];
    file.rewind()?;
    let mut left = limit;
    while left > 0 {
        let n = left.min(block.len() as u64) as usize;
        file.read_exact(&mut block[..n])?;
        state.update(&block[..n]);
        left -= n as u64;
    }
    Ok(state.finalize().to_le_bytes())
}

impl Journal {
    pub(crate) fn open(path: &Path, dim: usize, graph: GraphConfig) -> Result<(Self, Index)> {
        let initial = Index::new(dim, graph)?;
        fs::create_dir_all(path)?;
        let dir = path.canonicalize()?;
        let guard = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(dir.join("LOCK"))?;
        match guard.try_lock() {
            Ok(()) => {}
            Err(std::fs::TryLockError::WouldBlock) => {
                return Err(Error::Busy(dir.display().to_string()));
            }
            Err(std::fs::TryLockError::Error(e)) => return Err(e.into()),
        }
        let initialized = guard.metadata()?.len() > 0 || dir.join("index.snap").try_exists()?;
        let wal_path = dir.join("memory.wal");
        if initialized && !wal_path.try_exists()? {
            return Err(Error::Corrupt(
                "missing WAL in an initialized database".into(),
            ));
        }
        let mut wal = OpenOptions::new()
            .create(true)
            .truncate(false)
            .write(true)
            .read(true)
            .open(&wal_path)?;
        let size = wal.metadata()?.len();
        if size == 0 && initialized {
            return Err(Error::Corrupt(
                "empty WAL in an initialized database".into(),
            ));
        }
        let nonce = if size == 0 {
            let n = init(&mut wal, dim)?;
            sync_directory(&dir)?;
            n
        } else {
            let mut header = [0u8; HEADER as usize];
            if size < HEADER {
                return Err(Error::Corrupt("truncated WAL header".into()));
            }
            wal.read_exact(&mut header)?;
            if &header[..8] != WAL_MAGIC || crc(&header[..20]) != header[20..] {
                return Err(Error::Corrupt(
                    "invalid WAL header or incompatible format".into(),
                ));
            }
            let saved = u32_at(&header, 8) as usize;
            if saved != dim {
                return invalid(format!("database has dimension {saved}, requested {dim}"));
            }
            u64_at(&header, 12)
        };
        let mut journal = Self {
            dir,
            wal,
            nonce,
            size: size.max(HEADER),
            recovered: 0,
            loaded: false,
            failed: false,
            _guard: guard,
        };
        let (mut index, offset) = match journal.load_snapshot(dim) {
            Ok(Some(snapshot)) if snapshot.0.graph == graph => {
                journal.loaded = true;
                snapshot
            }
            _ => (initial, HEADER),
        };
        journal.replay(&mut index, offset)?;
        if journal._guard.metadata()?.len() == 0 {
            journal._guard.write_all(b"MBLOCK01")?;
            journal._guard.sync_all()?;
        }
        Ok((journal, index))
    }

    fn replay(&mut self, index: &mut Index, mut pos: u64) -> Result<()> {
        self.wal.seek(SeekFrom::Start(pos))?;
        let mut reader = BufReader::with_capacity(1024 * 1024, &mut self.wal);
        let mut data = Vec::new();
        while self.size - pos >= FRAME {
            let mut h = [0u8; FRAME as usize];
            reader.read_exact(&mut h)?;
            let len = u32_at(&h, 0) as usize;
            if crc(&h[..16]) != h[16..] || len > MAX_FRAME {
                return Err(Error::Corrupt(format!("invalid frame header at {pos}")));
            }
            if self.size - pos - FRAME < (len as u64) {
                break;
            }
            data.resize(len, 0);
            reader.read_exact(&mut data)?;
            if crc(&data) != h[4..8] {
                return Err(Error::Corrupt(format!("invalid frame payload at {pos}")));
            }
            let ver = u64_at(&h, 8);
            if ver < index.version || ver == 0 {
                return Err(Error::Corrupt("invalid version".into()));
            }
            let batch: Batch = bincode::deserialize(&data)?;
            // Frames are already normalized. Re-normalizing on each restart would
            // introduce drift in cosine scores and rebuild a different graph.
            if !batch.upsert.is_empty() || !batch.delete.is_empty() {
                index.apply(batch);
            }
            index.version = ver;
            pos += FRAME + len as u64;
        }
        drop(reader);
        if pos != self.size {
            self.recovered = self.size - pos;
            self.wal.set_len(pos)?;
            self.wal.sync_data()?;
            self.size = pos;
        }
        self.wal.seek(SeekFrom::End(0))?;
        Ok(())
    }

    fn load_snapshot(&mut self, dim: usize) -> Result<Option<(Index, u64)>> {
        let mut file = File::open(self.dir.join("index.snap"))?;
        let len = file.metadata()?.len();
        if len < 32 {
            return Ok(None);
        }
        let mut head = [0u8; 28];
        file.read_exact(&mut head)?;
        if &head[..8] != SNAP_MAGIC || u64_at(&head, 8) != self.nonce {
            return Ok(None);
        }
        let pos = u64_at(&head, 16);
        if pos < HEADER || pos > self.size || checked_hash(&mut self.wal, pos)? != head[24..28] {
            return Ok(None);
        }
        // Read small shards once and decode directly from the verified bytes.
        // Keep transient storage bounded even for multi-gigabyte snapshots.
        let index: Index = if len <= 64 * 1024 * 1024 {
            let mut payload = vec![0; len as usize - 28];
            file.read_exact(&mut payload)?;
            let (encoded, digest) = payload.split_at(payload.len() - 4);
            let mut hash = Hasher::new();
            hash.update(&head);
            hash.update(encoded);
            if hash.finalize().to_le_bytes() != digest {
                return Ok(None);
            }
            bincode::deserialize(encoded)?
        } else {
            let digest = checked_hash(&mut file, len - 4)?;
            let mut end = [0u8; 4];
            file.read_exact(&mut end)?;
            if digest != end {
                return Ok(None);
            }
            file.seek(SeekFrom::Start(28))?;
            let reader = BufReader::with_capacity(1024 * 1024, file.take(len - 32));
            bincode::deserialize_from(reader)?
        };
        if index.dim != dim || !index.vectors.is_valid() || index.vectors.dim() != dim.max(1) {
            return Ok(None);
        }
        Ok(Some((index, pos)))
    }

    pub(crate) fn append(&mut self, batch: &Batch, version: u64) -> Result<()> {
        if self.failed {
            return Err(Error::WriteFailed);
        }
        let bytes = frame(batch, version)?;
        self.failed = true;
        self.wal.seek(SeekFrom::Start(self.size))?;
        self.wal.write_all(&bytes)?;
        self.wal.sync_data()?;
        self.size += bytes.len() as u64;
        self.failed = false;
        Ok(())
    }

    pub(crate) fn checkpoint(&mut self, index: &Index) -> Result<()> {
        if self.failed {
            return Err(Error::WriteFailed);
        }
        let tmp = self.dir.join("index.pending");
        let mut out = BufWriter::with_capacity(
            1024 * 1024,
            CheckedWriter(File::create(&tmp)?, Hasher::new()),
        );
        out.write_all(SNAP_MAGIC)?;
        out.write_all(&self.nonce.to_le_bytes())?;
        out.write_all(&self.size.to_le_bytes())?;
        out.write_all(&checked_hash(&mut self.wal, self.size)?)?;
        bincode::serialize_into(&mut out, index)?;
        out.flush()?;
        let CheckedWriter(mut file, h) = out.into_inner().map_err(|e| e.into_error())?;
        file.write_all(&h.finalize().to_le_bytes())?;
        file.sync_all()?;
        drop(file);
        fs::rename(&tmp, self.dir.join("index.snap"))?;
        sync_directory(&self.dir)
    }

    pub(crate) fn rewrite(&mut self, index: &Index) -> Result<()> {
        if self.failed {
            return Err(Error::WriteFailed);
        }
        let tmp = self.dir.join("memory.pending");
        let mut wal = OpenOptions::new()
            .create(true)
            .truncate(true)
            .read(true)
            .write(true)
            .open(&tmp)?;
        let nonce = init(&mut wal, index.dim)?;
        let mut out = BufWriter::with_capacity(1024 * 1024, &mut wal);
        let mut batch = Batch::default();
        let mut bytes = 0;
        for id in 0..index.rows.len() as u32 {
            if let Some(m) = index.memory(id) {
                bytes += bincode::serialized_size(&m)?;
                batch.upsert.push(m);
                if bytes >= 4 * 1024 * 1024 || batch.upsert.len() >= 4096 {
                    out.write_all(&frame(&batch, index.version)?)?;
                    batch.upsert.clear();
                    bytes = 0;
                }
            }
        }
        if !batch.upsert.is_empty() || (index.live.is_empty() && index.version > 0) {
            out.write_all(&frame(&batch, index.version)?)?;
        }
        out.flush()?;
        drop(out);
        wal.sync_all()?;
        let size = wal.metadata()?.len();
        fs::rename(&tmp, self.dir.join("memory.wal"))?;
        self.wal = wal;
        self.size = size;
        self.nonce = nonce;
        self.loaded = false;
        // Nonce and prefix checksum also invalidate an undeletable stale snapshot.
        let _ = fs::remove_file(self.dir.join("index.snap"));
        if let Err(e) = sync_directory(&self.dir) {
            self.failed = true;
            return Err(e);
        }
        Ok(())
    }
}
