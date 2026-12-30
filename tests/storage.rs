use memorybatter::*;
use std::{
    fs::{self, OpenOptions},
    io::Write,
};
use tempfile::tempdir;

#[test]
fn missing_or_empty_journal_is_not_a_new_database() {
    for missing in [true, false] {
        let dir = tempdir().unwrap();
        let db = Database::open(dir.path(), 0).unwrap();
        db.upsert(Memory::new("a", "重要记录", 0)).unwrap();
        let size = db.stats().log_bytes;
        db.delete("absent").unwrap();
        assert_eq!(db.stats().log_bytes, size);
        db.checkpoint().unwrap();
        drop(db);
        let wal = dir.path().join("memory.wal");
        if missing {
            fs::remove_file(&wal).unwrap()
        } else {
            fs::write(&wal, []).unwrap()
        }
        assert!(matches!(
            Database::open(dir.path(), 0),
            Err(Error::Corrupt(_))
        ));
        assert!(dir.path().join("index.snap").exists());
        assert_eq!(wal.exists(), !missing);
    }
}

#[test]
fn graph_parameters_can_be_changed_without_migrating_records() {
    let dir = tempdir().unwrap();
    let config = GraphConfig {
        m: 8,
        ef_construction: 48,
    };
    assert!(
        Database::in_memory_with_graph(
            8,
            GraphConfig {
                m: 0,
                ef_construction: 48
            }
        )
        .is_err()
    );
    let db = Database::open_with_graph(dir.path(), 2, config).unwrap();
    for i in 0..24 {
        db.upsert(Memory {
            vector: Some(vec![1., i as f32]),
            ..Memory::new(i.to_string(), "测试", i)
        })
        .unwrap();
    }
    db.checkpoint().unwrap();
    drop(db);
    let db = Database::open_with_graph(dir.path(), 2, config).unwrap();
    assert!(db.stats().snapshot_loaded);
    assert_eq!(db.stats().graph, config);
    let original = db.get("22");
    drop(db);
    let db = Database::open(dir.path(), 2).unwrap();
    assert!(!db.stats().snapshot_loaded);
    assert_eq!(db.stats().graph, GraphConfig::default());
    assert_eq!(db.get("22"), original);
    assert_eq!(db.stats().live, 24);
}

#[test]
fn locking_checkpoint_replay_compact_and_reopen() {
    let dir = tempdir().unwrap();
    let a = Memory {
        vector: Some(vec![3., 4.]),
        tags: vec!["笔记".into()],
        ..Memory::new("a", "中文文本", 10)
    };
    let db = Database::open(dir.path(), 2).unwrap();
    assert!(matches!(Database::open(dir.path(), 2), Err(Error::Busy(_))));
    db.upsert(a).unwrap();
    let original = db.get("a").unwrap();
    db.checkpoint().unwrap();
    db.upsert(Memory::new("b", "Other text", 5)).unwrap();
    drop(db);
    assert!(Database::open(dir.path(), 3).is_err());
    let db = Database::open(dir.path(), 2).unwrap();
    assert!(db.stats().snapshot_loaded);
    assert_eq!(db.stats().live, 2);
    assert_eq!(db.get("a").unwrap(), original);
    assert_eq!(
        db.search(Query {
            text: "中文".into(),
            ..Default::default()
        })
        .unwrap()
        .hits[0]
            .id,
        "a"
    );
    db.upsert(Memory::new("b", "New text", 6)).unwrap();
    db.compact().unwrap();
    let version = db.stats().version;
    assert_eq!(db.stats().rows, 2);
    drop(db);
    let db = Database::open(dir.path(), 2).unwrap();
    assert_eq!(db.stats().version, version);
    assert_eq!(db.get("b").unwrap().text, "New text");
    db.delete("b").unwrap();
    db.delete("a").unwrap();
    db.compact().unwrap();
    let version = db.stats().version;
    drop(db);
    let db = Database::open(dir.path(), 2).unwrap();
    assert_eq!(db.stats().version, version);
    assert_eq!(db.stats().live, 0);
    db.upsert(Memory::new("c", "从零开始", 42)).unwrap();
}

#[test]
fn torn_frame_recovers_prefix_and_checksum_failure_is_fatal() {
    let dir = tempdir().unwrap();
    let db = Database::open(dir.path(), 0).unwrap();
    db.upsert(Memory::new("a", "第一条", 0)).unwrap();
    let committed = db.stats().log_bytes;
    db.upsert(Memory::new("b", "第二条", 1)).unwrap();
    drop(db);
    let wal = dir.path().join("memory.wal");
    let f = OpenOptions::new().write(true).open(&wal).unwrap();
    f.set_len(f.metadata().unwrap().len() - 1).unwrap();
    drop(f);
    let db = Database::open(dir.path(), 0).unwrap();
    assert_eq!(db.stats().log_bytes, committed);
    assert!(db.stats().recovered_tail_bytes > 20);
    assert!(db.get("b").is_none());
    db.upsert(Memory::new("c", "第三条", 2)).unwrap();
    db.checkpoint().unwrap();
    drop(db);
    OpenOptions::new()
        .append(true)
        .open(&wal)
        .unwrap()
        .write_all(b"short")
        .unwrap();
    let db = Database::open(dir.path(), 0).unwrap();
    assert_eq!(db.stats().recovered_tail_bytes, 5);
    assert_eq!(db.stats().live, 2);
    drop(db);
    let mut bytes = fs::read(&wal).unwrap();
    bytes[50] ^= 1;
    fs::write(&wal, &bytes).unwrap();
    assert!(matches!(
        Database::open(dir.path(), 0),
        Err(Error::Corrupt(_))
    ));
    assert_eq!(fs::read(&wal).unwrap(), bytes);
}

#[test]
fn snapshot_damage_is_recoverable() {
    let dir = tempdir().unwrap();
    let db = Database::open(dir.path(), 0).unwrap();
    db.upsert(Memory::new("a", "hello", 1)).unwrap();
    db.checkpoint().unwrap();
    drop(db);
    let snap = dir.path().join("index.snap");
    let mut bytes = fs::read(&snap).unwrap();
    bytes[45] ^= 0x55;
    fs::write(&snap, bytes).unwrap();
    let db = Database::open(dir.path(), 0).unwrap();
    assert!(!db.stats().snapshot_loaded);
    assert_eq!(db.get("a").unwrap().text, "hello");
}
