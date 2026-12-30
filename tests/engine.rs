use memorybatter::*;

#[test]
fn event_families_support_rephrasing_but_respect_local_negation_and_opt_out() {
    let db = Database::in_memory(2).unwrap();
    let docs = [
        ("loss", "电脑遗失后，请尽快报告", 0.53_f32),
        ("broken", "笔记本摔坏了，交服务台维修", 0.61),
        ("negative", "笔记本没有弄丢了", 0.57),
    ];
    for (id, text, cosine) in docs {
        db.upsert(Memory {
            vector: Some(vec![cosine, (1.0 - cosine * cosine).sqrt()]),
            ..Memory::new(id, text, 0)
        })
        .unwrap();
    }
    for text in ["笔记本弄丢了", "lost"] {
        let q = Query {
            text: text.into(),
            vector: Some(vec![1., 0.]),
            ..Default::default()
        };
        let boosted = db.search(q.clone()).unwrap();
        assert_eq!(boosted.hits[0].id, "loss");
        for hit in boosted.hits {
            let coverage = hit.evidence.unwrap().event_coverage;
            assert_eq!(coverage, if hit.id == "loss" { 1. } else { 0. });
        }
        let original = db.search(Query { expand: false, ..q }).unwrap();
        // Without expansion the Chinese phrase is a direct surface match
        // in the negated sentence. English has no shared surface terms.
        let surface = if text == "lost" { "broken" } else { "negative" };
        assert_eq!(original.hits[0].id, surface);
        assert_eq!(
            original.stats.active_weights.lexical,
            Weights::default().lexical
        );
        assert!(
            original
                .hits
                .iter()
                .all(|h| h.evidence.as_ref().unwrap().event_coverage == 0.)
        );
    }
    let negative = db
        .search(Query {
            text: "not lost".into(),
            vector: Some(vec![1., 0.]),
            ..Default::default()
        })
        .unwrap();
    assert_eq!(negative.hits[0].id, "negative");
    let both = db
        .search(Query {
            text: "遗失或损坏".into(),
            vector: Some(vec![1., 0.]),
            ..Default::default()
        })
        .unwrap();
    assert_eq!(
        both.hits
            .iter()
            .find(|h| h.id == "loss")
            .unwrap()
            .evidence
            .as_ref()
            .unwrap()
            .event_coverage,
        0.5
    );
}

#[test]
fn identifier_evidence_is_distinct_from_substrings_and_can_be_disabled() {
    let db = Database::in_memory(2).unwrap();
    db.upsert(Memory {
        vector: Some(vec![0.72, 0.69]),
        ..Memory::new("target", "工单 LT-27 软件续费", 1)
    })
    .unwrap();
    db.upsert(Memory {
        vector: Some(vec![1., 0.]),
        ..Memory::new("nearby", "工单 LT-270 软件续费", 2)
    })
    .unwrap();
    let q = Query {
        text: "LT-27".into(),
        vector: Some(vec![1., 0.]),
        ..Default::default()
    };
    let result = db.search(q.clone()).unwrap();
    assert_eq!(result.hits[0].id, "target");
    assert_eq!(
        result.hits[0]
            .evidence
            .as_ref()
            .unwrap()
            .identifier_coverage,
        1.
    );
    assert_eq!(
        result.hits[1]
            .evidence
            .as_ref()
            .unwrap()
            .identifier_coverage,
        0.
    );
    let linear = db
        .search(Query {
            fusion: Fusion::Linear,
            ..q
        })
        .unwrap();
    assert_eq!(linear.hits[0].id, "nearby");
}
use std::sync::Arc;

fn m(id: &str, text: &str, t: i64, v: [f32; 3], clues: &[&str]) -> Memory {
    Memory {
        vector: Some(v.to_vec()),
        clues: clues.iter().map(|s| s.to_string()).collect(),
        tags: vec!["Work".into()],
        attrs: [("team".into(), "本地".into())].into(),
        ..Memory::new(id, text, t)
    }
}
fn sample() -> Database {
    let db = Database::in_memory(3).unwrap();
    let mut a = m(
        "A",
        "周三和小林开会讨论青鸟项目",
        10,
        [1., 0., 0.],
        &["青鸟", "小林"],
    );
    a.links.push("C".into());
    let mut b = m(
        "B",
        "小林上周提交了报销单",
        20,
        [0., 1., 0.],
        &["小林", "财务"],
    );
    b.tags.push("私密".into());
    db.apply(Batch {
        upsert: vec![
            a,
            b,
            m("C", "项目周报已完成", 30, [0., 0., 1.], &["青鸟"]),
            Memory::new("D", "个人备忘", 40),
        ],
        ..Default::default()
    })
    .unwrap();
    db
}

#[test]
fn compound_constraints_are_strict() {
    let db = sample();
    let q = Query {
        text: "青鸟".into(),
        vector: Some(vec![2., 0., 0.]),
        clues: vec!["小林".into(), "青鸟".into()],
        filter: Filter {
            from: Some(10),
            until: Some(30),
            all_tags: vec![" ｗＯｒＫ ".into()],
            all_clues: vec!["小林".into()],
            any_clues: vec!["财务".into(), "青鸟".into()],
            exclude_tags: vec!["私密".into()],
            attrs: [("team".into(), "本地".into())].into(),
            contains: vec!["开会".into()],
            ..Default::default()
        },
        ..Default::default()
    };
    let mut res = db.search(q.clone()).unwrap();
    assert_eq!(res.hits.len(), 1);
    let hit = res.hits.pop().unwrap();
    assert_eq!(hit.id, "A");
    assert_eq!(hit.tags, vec!["work"]);
    let e = hit.evidence.unwrap();
    assert_eq!(e.semantic, Some(1.));
    assert_eq!(e.clue_coverage, 1.);
    assert!(e.lexical > 0. && e.agreement_bonus > 0.);
    let mut empty = q;
    empty.filter.any_clues = vec!["不存在".into()];
    assert!(db.search(empty).unwrap().hits.is_empty());
}

#[test]
fn filter_only_time_order_and_graph() {
    let db = sample();
    let q = Query {
        filter: Filter {
            from: Some(20),
            until: Some(40),
            ..Default::default()
        },
        ..Default::default()
    };
    let res = db.search(q).unwrap();
    assert_eq!(
        res.hits.iter().map(|h| &h.id).collect::<Vec<_>>(),
        ["C", "B"]
    );
    for (seed, expected) in [("A", "C"), ("C", "A")] {
        let q = Query {
            related_to: vec![seed.into()],
            expand: false,
            ..Default::default()
        };
        let res = db.search(q).unwrap();
        assert_eq!(res.hits.len(), 1);
        assert_eq!(res.hits[0].id, expected);
        assert_eq!(res.hits[0].evidence.as_ref().unwrap().matched_links, [seed]);
    }
    let q = Query {
        clues: vec!["小林".into()],
        ..Default::default()
    };
    let res = db.search(q.clone()).unwrap();
    assert_eq!(res.hits[2].id, "C");
    assert_eq!(
        res.hits[2].evidence.as_ref().unwrap().via.as_deref(),
        Some("A")
    );
    let mut restricted = q;
    restricted.filter.exclude_ids = vec!["C".into()];
    assert_eq!(db.search(restricted).unwrap().hits.len(), 2);
}

#[test]
fn precise_vectors_updates_and_paging() {
    let db = sample();
    let q = Query {
        vector: Some(vec![1., 0., -1.]),
        mode: Mode::Exact,
        ..Default::default()
    };
    let r = db.search(q.clone()).unwrap();
    assert_eq!(
        r.hits.iter().map(|h| &h.id).collect::<Vec<_>>(),
        ["A", "B", "C"]
    );
    assert!(r.hits[2].evidence.as_ref().unwrap().semantic.unwrap() < 0.);
    assert_eq!(
        db.search(Query {
            offset: 1,
            limit: 1,
            explain: false,
            include_text: false,
            ..q.clone()
        })
        .unwrap()
        .hits[0]
            .id,
        "B"
    );
    db.upsert(Memory::new("A", "新内容", 1000)).unwrap();
    db.delete("C").unwrap();
    assert_eq!(db.search(q.clone()).unwrap().hits[0].id, "B");
    assert!(
        db.search(Query {
            clues: vec!["青鸟".into()],
            ..Default::default()
        })
        .unwrap()
        .hits
        .is_empty()
    );
    assert_eq!(db.stats().tombstones, 2);
    db.compact().unwrap();
    assert_eq!(db.stats().tombstones, 0);
    assert_eq!(db.stats().vectors, 1);
    assert_eq!(db.search(q).unwrap().hits.len(), 1);
}

#[test]
fn validation_is_atomic_and_rejects_ambiguous_queries() {
    let db = sample();
    let invalid = m("bad", "坏数据", 0, [f32::NAN, 0., 0.], &[]);
    assert!(
        db.apply(Batch {
            upsert: vec![Memory::new("X", "x", 1), invalid],
            delete: vec!["A".into()]
        })
        .is_err()
    );
    assert!(db.get("A").is_some() && db.get("X").is_none());
    assert!(
        db.apply(Batch {
            upsert: vec![Memory::new("A", "A", 0)],
            delete: vec!["A".into()]
        })
        .is_err()
    );
    assert_eq!(db.stats().version, 1);
    for q in [
        Query {
            limit: 0,
            ..Default::default()
        },
        Query {
            vector: Some(vec![1., 0.]),
            ..Default::default()
        },
        Query {
            vector: Some(vec![0.; 3]),
            ..Default::default()
        },
        Query {
            near: Some(Near {
                at: 0,
                half_life: -1.,
            }),
            ..Default::default()
        },
        Query {
            filter: Filter {
                from: Some(42),
                until: Some(42),
                ..Default::default()
            },
            ..Default::default()
        },
    ] {
        assert!(db.search(q).is_err())
    }
    assert!(serde_json::from_str::<Query>(r#"{"filter":{"tagz":["oops"]}}"#).is_err());
}

#[test]
fn time_index_handles_extremes_boundaries_and_ties() {
    let db = Database::in_memory(0).unwrap();
    for t in (0..100).chain([i64::MIN, i64::MAX]) {
        db.upsert(Memory::new(t.to_string(), "时间", t)).unwrap();
    }
    let res = db
        .search(Query {
            limit: 3,
            near: Some(Near {
                at: 50,
                half_life: 1.,
            }),
            ..Default::default()
        })
        .unwrap();
    assert_eq!(res.stats.plan, "time_order");
    assert_eq!(
        res.hits.iter().map(|h| h.timestamp).collect::<Vec<_>>(),
        [50, 51, 49]
    );
    assert_eq!(res.hits[2].score, 0.5);
    for (at, first) in [(i64::MIN, 20), (i64::MAX, 59)] {
        let res = db
            .search(Query {
                limit: 2,
                near: Some(Near { at, half_life: 10. }),
                filter: Filter {
                    from: Some(20),
                    until: Some(60),
                    ..Default::default()
                },
                ..Default::default()
            })
            .unwrap();
        assert_eq!(res.hits[0].timestamp, first);
    }
}

#[test]
fn multi_reader_consistency() {
    let db = Arc::new(sample());
    let mut workers = vec![];
    for _ in 0..4 {
        let reader = db.clone();
        workers.push(std::thread::spawn(move || {
            for _ in 0..100 {
                let results = reader.search_many(vec![Query::default(); 3]).unwrap();
                assert!(
                    results
                        .iter()
                        .all(|r| r.stats.version == results[0].stats.version && r.hits.len() == 4)
                );
            }
        }));
    }
    for n in 1..50 {
        db.upsert(Memory::new("D", "update", n)).unwrap();
    }
    for worker in workers {
        worker.join().unwrap()
    }
}
