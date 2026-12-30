use memorybatter::*;

#[test]
fn joint_bound_requires_containment_of_actual_lexical_rows() {
    // Equal posting sizes alone cannot certify that every identifier hit
    // is already covered by the clue. Exercise equal sets, a strict subset,
    // and a same-sized set with one high-scoring outsider.
    for (inside, outside) in [(24, false), (16, false), (23, true)] {
        let db = Database::in_memory(2).unwrap();
        let rows = (0..2304)
            .map(|i| {
                let identifier = i < inside || (outside && i == 2303);
                let text = if identifier { "ticket912" } else { "unrelated" };
                Memory {
                    clues: if i < 24 { vec!["rare".into()] } else { vec![] },
                    vector: Some(if i < 24 { vec![0., 1.] } else { vec![1., 0.] }),
                    ..Memory::new(format!("r{i}"), text, i)
                }
            })
            .collect();
        db.apply(Batch {
            upsert: rows,
            delete: vec![],
        })
        .unwrap();
        let query = Query {
            text: "ticket912".into(),
            clues: vec!["rare".into()],
            vector: Some(vec![1., 0.]),
            ..Default::default()
        };
        let auto = db.search(query.clone()).unwrap();
        let exact = db
            .search(Query {
                mode: Mode::Exact,
                ..query
            })
            .unwrap();
        assert_eq!(ids(&auto), ids(&exact));
        if outside {
            assert_ne!(auto.stats.plan, "clue_bound");
            assert_eq!(auto.hits[0].id, "r2303");
        } else {
            assert_eq!(auto.stats.plan, "clue_bound");
            assert!(auto.stats.exhaustive);
            assert_eq!(auto.stats.scored, 24);
            assert_eq!(auto.stats.ef_used, 0);
        }
    }
}

#[test]
fn explicit_graph_width_and_default_are_visible_in_the_plan() {
    let db = Database::in_memory(2).unwrap();
    let rows = (0..2400)
        .map(|i| Memory {
            vector: Some(vec![1., (i as f32) / 200.]),
            tags: vec![format!("g{}", i % 4)],
            ..Memory::new(i.to_string(), "", i)
        })
        .collect();
    db.apply(Batch {
        upsert: rows,
        delete: vec![],
    })
    .unwrap();
    let q = Query {
        vector: Some(vec![1., 1.]),
        ef: 16,
        candidates: 12,
        mode: Mode::Fast,
        limit: 5,
        ..Default::default()
    };
    let fast = db.search(q.clone()).unwrap();
    assert_eq!(fast.stats.ef_used, 16);
    let default = db
        .search(Query {
            ef: 0,
            mode: Mode::Auto,
            ..q
        })
        .unwrap();
    assert!(default.stats.exhaustive);
    assert_eq!(default.hits[0].id, "200");
}

#[test]
fn clue_bound_matches_brute_force_with_unordered_events_and_feedback() {
    let db = Database::in_memory(4).unwrap();
    let rows = (0..3500usize)
        .map(|i| {
            let bucket = i % 31;
            let mut m = Memory::new(
                format!("r{i}"),
                format!("项目 case{bucket} 验收"),
                (i * 13 % 347) as i64,
            );
            m.clues = vec![format!("c{bucket}"), format!("a{}", i % 3)];
            m.vector = Some(vec![1., (bucket as f32) / 50., (i % 7) as f32 / 100., 0.01]);
            m.importance = (i % 20) as f32 / 20.;
            if i > 0 && i % 10 == 0 {
                m.links.push(format!("r{}", i - 1))
            }
            m
        })
        .collect();
    db.apply(Batch {
        upsert: rows,
        delete: vec![],
    })
    .unwrap();
    db.delete("r500").unwrap();
    let mut certified = 0;
    for i in 0..32 {
        let mut q = Query {
            vector: Some(vec![1., (i % 31) as f32 / 50., 0., 0.]),
            text: "项目验收".into(),
            clues: vec![format!("c{}", i % 31)],
            offset: i % 3,
            limit: i % 8 + 1,
            near: Some(Near {
                at: (i * 11) as i64,
                half_life: 120.,
            }),
            ..Default::default()
        };
        if i % 2 == 0 {
            q.clues.push("a2".into())
        }
        if i % 3 == 0 {
            q.weights.importance = 0.15
        }
        if i % 5 == 0 {
            q.feedback = Some(Feedback {
                positive: vec!["r920".into()],
                ..Default::default()
            })
        }
        let fast = db.search(q.clone()).unwrap();
        if fast.stats.plan == "clue_bound" {
            certified += 1;
            let gold = db
                .search(Query {
                    mode: Mode::Exact,
                    ..q
                })
                .unwrap();
            assert_eq!(ids(&fast), ids(&gold));
            assert_eq!(
                fast.hits.iter().map(|h| h.score).collect::<Vec<_>>(),
                gold.hits.iter().map(|h| h.score).collect::<Vec<_>>()
            );
        }
    }
    assert!(certified > 10);
}

#[test]
fn lone_intersection_is_not_lost_when_partial_lists_are_popular() {
    let db = Database::in_memory(0).unwrap();
    let mut rows = vec![Memory {
        clues: vec!["red".into(), "blue".into()],
        ..Memory::new("gold", "", 0)
    }];
    for i in 1..8300 {
        let term = if i % 2 == 0 { "blue" } else { "red" };
        rows.push(Memory {
            clues: vec![term.into()],
            ..Memory::new(i.to_string(), "", i)
        });
    }
    db.apply(Batch {
        upsert: rows,
        delete: vec![],
    })
    .unwrap();
    for k in [1, 10] {
        let q = Query {
            clues: vec!["red".into(), "blue".into()],
            expand: false,
            limit: k,
            ..Default::default()
        };
        let result = db.search(q.clone()).unwrap();
        assert_eq!(result.hits[0].id, "gold");
        assert_eq!(result.hits.len(), k);
        assert_eq!(
            ids(&result),
            ids(&db
                .search(Query {
                    mode: Mode::Exact,
                    ..q.clone()
                })
                .unwrap())
        );
        assert_eq!(
            ids(&db
                .search(Query {
                    min_score: 1.0,
                    ..q
                })
                .unwrap()),
            ["gold"]
        );
    }
}

#[test]
fn complete_clue_coverage_survives_unit_threshold() {
    let db = Database::in_memory(0).unwrap();
    let keys: Vec<_> = (0..10).map(|i| format!("{i:03}")).collect();
    for i in 0..10 {
        db.upsert(Memory {
            clues: keys[..=i].to_vec(),
            ..Memory::new(i.to_string(), "", i as i64)
        })
        .unwrap();
    }
    let result = db
        .search(Query {
            clues: keys,
            expand: false,
            min_score: 1.0,
            ..Default::default()
        })
        .unwrap();
    assert_eq!(ids(&result), ["9"]);
    assert_eq!(result.hits[0].evidence.as_ref().unwrap().clue_coverage, 1.0);
}

#[test]
fn graph_only_evidence_reports_the_actual_bonus() {
    let db = Database::in_memory(0).unwrap();
    db.upsert(Memory {
        clues: vec!["x".into()],
        links: vec!["b".into()],
        ..Memory::new("a", "", 1)
    })
    .unwrap();
    db.upsert(Memory::new("b", "", 1)).unwrap();
    let result = db
        .search(Query {
            clues: vec!["x".into()],
            near: Some(Near {
                at: 1,
                half_life: 10.,
            }),
            ..Default::default()
        })
        .unwrap();
    let b = &result.hits[1];
    let evidence = b.evidence.as_ref().unwrap();
    assert_eq!(b.id, "b");
    assert!(!evidence.direct_match);
    assert_eq!(evidence.expansion_bonus, b.score);
}

fn ids(r: &SearchResult) -> Vec<&str> {
    r.hits.iter().map(|h| h.id.as_str()).collect()
}

#[test]
fn popular_clue_intersections_match_the_exhaustive_oracle() {
    for sorted in [true, false] {
        let db = Database::in_memory(0).unwrap();
        let memories = (0..12_000)
            .map(|i| {
                let t = if sorted { i } else { (i * 811) % 12_000 };
                let mut m = Memory::new(i.to_string(), "", t);
                m.clues.push(format!("项目{}", i % 17));
                m.clues.push(format!("阶段{}", i % 23));
                m.tags.push(format!("group{}", i % 3));
                m
            })
            .collect();
        db.apply(Batch {
            upsert: memories,
            delete: vec![],
        })
        .unwrap();
        for i in 0..16 {
            let mut q = Query {
                clues: vec![format!("项目{i}"), format!("阶段{}", i + 1)],
                offset: 2,
                limit: 5,
                ..Default::default()
            };
            if i % 2 == 0 {
                q.filter.all_tags.push("group1".into())
            }
            if i % 5 == 0 {
                q.clues.push("未知".to_string())
            }
            let fast = db.search(q.clone()).unwrap();
            let exact = db
                .search(Query {
                    mode: Mode::Exact,
                    ..q
                })
                .unwrap();
            assert_eq!(ids(&fast), ids(&exact));
            assert!(fast.stats.exhaustive);
        }
    }
}

#[test]
fn vector_boundary_ties_and_negative_cosine_use_database_order() {
    let db = Database::in_memory(2).unwrap();
    let mut rows = vec![];
    for i in 0..48 {
        let mut m = Memory::new(i.to_string(), "", i * 11 % 48);
        m.vector = Some(vec![-1., 0.]);
        rows.push(m);
    }
    db.apply(Batch {
        upsert: rows,
        delete: vec![],
    })
    .unwrap();
    let result = db
        .search(Query {
            vector: Some(vec![1., 0.]),
            offset: 3,
            limit: 4,
            ..Default::default()
        })
        .unwrap();
    assert_eq!(result.stats.plan, "vector_tie_exact");
    assert_eq!(
        result.hits.iter().map(|r| r.timestamp).collect::<Vec<_>>(),
        [44, 43, 42, 41]
    );
    assert!(result.hits.iter().all(|r| r.score == 0.));
}

#[test]
fn vector_only_is_equivalent_to_metadata_scan() {
    let db = Database::in_memory(8).unwrap();
    let mut rows = vec![];
    for i in 0..180usize {
        let mut m = Memory::new(i.to_string(), "", i as i64);
        m.tags.push("all".into());
        if i % 3 != 0 {
            m.vector = Some(
                (0..8)
                    .map(|j| ((i * 19 + j * i * i + 5) % 149) as f32 - 70.)
                    .collect(),
            )
        }
        rows.push(m);
    }
    db.apply(Batch {
        upsert: rows,
        delete: vec![],
    })
    .unwrap();
    for i in 0..16 {
        let v = (0..8)
            .map(|j| ((j + 1) * (i * i + 31) % 67) as f32 - 33.)
            .collect();
        let q = Query {
            vector: Some(v),
            limit: 12,
            offset: i % 4,
            mode: Mode::Exact,
            ..Default::default()
        };
        let direct = db.search(q.clone()).unwrap();
        let scan = db
            .search(Query {
                filter: Filter {
                    all_tags: vec!["all".into()],
                    ..Default::default()
                },
                ..q
            })
            .unwrap();
        assert_eq!(ids(&direct), ids(&scan));
    }
}

#[test]
fn no_hit_is_empty_and_strict_filters_never_leak() {
    let db = Database::in_memory(0).unwrap();
    let mut batch = Batch::default();
    for i in 0..9000 {
        let mut m = Memory::new(format!("{i}"), format!("case item{}", i % 15), i);
        m.tags.push(format!("t{}", i % 5));
        m.clues.push("common".into());
        m.clues.push(format!("c{}", i % 19));
        if i > 0 {
            m.links.push((i - 1).to_string())
        }
        batch.upsert.push(m);
    }
    db.apply(batch).unwrap();
    let res = db
        .search(Query {
            text: "uniquetermneverindexed".into(),
            ..Default::default()
        })
        .unwrap();
    assert!(res.hits.is_empty());
    assert_eq!(res.stats.scored, 0);
    for mode in [Mode::Auto, Mode::Fast, Mode::Exact] {
        let q = Query {
            text: "case".into(),
            clues: vec!["common".into()],
            mode,
            filter: Filter {
                from: Some(7000),
                until: Some(8000),
                exclude_tags: vec!["t4".into()],
                exclude_clues: vec!["c13".into()],
                ..Default::default()
            },
            ..Default::default()
        };
        let res = db.search(q).unwrap();
        assert_eq!(res.hits.len(), 10);
        for hit in res.hits {
            assert!((7000..8000).contains(&hit.timestamp));
            assert!(!hit.tags.contains(&"t4".to_owned()));
            assert!(!hit.clues.contains(&"c13".to_owned()));
        }
    }
}
