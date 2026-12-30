use memorybatter::*;
use tempfile::tempdir;

fn exercise(db: &Database, rows: &[Memory]) {
    for (from, until) in [
        (None, Some(i64::MIN)),
        (Some(0), None),
        (Some(-999), Some(-998)),
        (Some(-1), Some(3)),
        (Some(121), Some(382)),
        (Some(i64::MAX), None),
    ] {
        for at in [None, Some(-51), Some(500)] {
            for kind in 0..5 {
                let mut filter = Filter {
                    from,
                    until,
                    ..Default::default()
                };
                match kind {
                    1 => filter.all_tags = vec!["odd".into()],
                    2 => filter.any_clues = vec!["three".into(), "five".into()],
                    3 => {
                        filter.ids = ["i3", "i2997", "i3000", "i3372", "i5501", "missing"]
                            .into_iter()
                            .map(String::from)
                            .collect()
                    }
                    4 => {
                        filter.attrs.insert("group".into(), "x".into());
                    }
                    _ => {}
                }
                let q = Query {
                    filter,
                    near: at.map(|at| Near { at, half_life: 42. }),
                    offset: 1,
                    limit: 7,
                    ..Default::default()
                };
                let mut expected: Vec<_> = rows
                    .iter()
                    .enumerate()
                    .filter(|(_, r)| {
                        from.is_none_or(|t| r.timestamp >= t)
                            && until.is_none_or(|t| r.timestamp < t)
                            && match kind {
                                1 => r.tags.iter().any(|t| t == "odd"),
                                2 => r.clues.iter().any(|c| c == "three" || c == "five"),
                                3 => q.filter.ids.contains(&r.id),
                                4 => r.attrs.get("group").is_some_and(|v| v == "x"),
                                _ => true,
                            }
                    })
                    .collect();
                expected.sort_by_key(|(i, r)| {
                    (
                        at.map_or(0, |t| t.abs_diff(r.timestamp)),
                        std::cmp::Reverse(r.timestamp),
                        std::cmp::Reverse(*i),
                    )
                });
                let ids: Vec<_> = expected
                    .iter()
                    .skip(1)
                    .take(7)
                    .map(|(_, m)| &m.id)
                    .collect();
                let result = db.search(q).unwrap();
                assert_eq!(
                    result.hits.iter().map(|h| &h.id).collect::<Vec<_>>(),
                    ids,
                    "{from:?}..{until:?} at {at:?}, driver {kind}"
                );
            }
        }
    }
}

#[test]
fn date_clipping_and_late_events_survive_snapshot_and_log_replay() {
    let dir = tempdir().unwrap();
    let db = Database::open(dir.path(), 0).unwrap();
    let mut rows: Vec<_> = (0..6_000)
        .map(|i| {
            let mut m = Memory::new(format!("i{i}"), "", i / 3 - 1000);
            if i % 2 == 1 {
                m.tags.push("odd".into());
            }
            if i % 3 == 0 {
                m.clues.push("three".into());
            }
            if i % 5 == 0 {
                m.clues.push("five".into());
            }
            if i % 4 == 0 {
                m.attrs.insert("group".into(), "x".into());
            }
            m
        })
        .collect();
    db.apply(Batch {
        upsert: rows.clone(),
        delete: vec![],
    })
    .unwrap();
    exercise(&db, &rows);
    db.checkpoint().unwrap();
    for (i, time) in [0, i64::MAX, 0, i64::MIN, -1000, 382, i64::MAX]
        .into_iter()
        .enumerate()
    {
        let m = Memory::new(format!("late{i}"), "补录", time);
        db.upsert(m.clone()).unwrap();
        rows.push(m);
    }
    drop(db);
    let db = Database::open(dir.path(), 0).unwrap();
    assert!(db.stats().snapshot_loaded);
    exercise(&db, &rows);
    db.checkpoint().unwrap();
    drop(db);
    let reopened = Database::open(dir.path(), 0).unwrap();
    assert!(reopened.stats().snapshot_loaded);
    exercise(&reopened, &rows);
}
