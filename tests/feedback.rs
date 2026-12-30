use memorybatter::*;

#[test]
fn examples_must_obey_explicit_filters() {
    let db = Database::in_memory(0).unwrap();
    db.upsert(Memory {
        tags: vec!["private".into()],
        clues: vec!["private".into()],
        ..Memory::new("hidden", "", 1)
    })
    .unwrap();
    let q = Query {
        feedback: Some(Feedback {
            positive: vec!["hidden".into()],
            ..Default::default()
        }),
        filter: Filter {
            all_tags: vec!["public".into()],
            ..Default::default()
        },
        ..Default::default()
    };
    assert!(db.search(q).is_err());
}

#[test]
fn feedback_combines_vectors_and_shared_clues_without_persisting() {
    let db = Database::in_memory(2).unwrap();
    let make = |id: &str, v: [f32; 2], clue: &str| Memory {
        vector: Some(v.to_vec()),
        clues: vec![clue.into(), "shared".into()],
        ..Memory::new(id, "", 0)
    };
    db.apply(Batch {
        upsert: vec![
            make("pos", [1., 0.], "x"),
            make("neg", [0., 1.], "y"),
            make("related", [0.9, 0.1], "x"),
            make("other", [0.1, 0.9], "y"),
        ],
        delete: vec![],
    })
    .unwrap();
    let q = Query {
        vector: Some(vec![0.6, 0.8]),
        ..Default::default()
    };
    assert_eq!(db.search(q.clone()).unwrap().hits[0].id, "other");
    let fb = Feedback {
        positive: vec!["pos".into()],
        negative: vec!["neg".into()],
        ..Default::default()
    };
    let result = db
        .search(Query {
            feedback: Some(fb),
            ..q.clone()
        })
        .unwrap();
    assert_eq!(result.hits.len(), 2);
    assert_eq!(result.hits[0].id, "related");
    let info = result.stats.feedback.unwrap();
    assert_eq!(info.positive_vectors, 1);
    assert_eq!(info.negative_vectors, 1);
    assert_eq!(info.inferred_clues, ["x"]);
    assert_eq!(db.search(q).unwrap().hits[0].id, "other");
    assert_eq!(db.stats().version, 1);
}

#[test]
fn feedback_can_search_clues_only_and_rejects_bad_examples() {
    let db = Database::in_memory(0).unwrap();
    for i in 0..4 {
        db.upsert(Memory {
            clues: vec![format!("team{}", i % 2)],
            ..Memory::new(i.to_string(), "", i)
        })
        .unwrap();
    }
    let q = |positive: &str, negative: &str| Query {
        feedback: Some(Feedback {
            positive: vec![positive.into()],
            negative: vec![negative.into()],
            ..Default::default()
        }),
        ..Default::default()
    };
    assert_eq!(db.search(q("0", "1")).unwrap().hits[0].id, "2");
    assert!(db.search(q("0", "0")).is_err());
    assert!(db.search(q("0", "missing")).is_err());
    assert!(db.search(q("0", "2")).is_err());
}

#[test]
fn feedback_exclusions_do_not_reduce_the_explicit_filter_allowance() {
    let db = Database::in_memory(0).unwrap();
    db.apply(Batch {
        upsert: (0..66)
            .map(|i| Memory {
                clues: vec![
                    if (32..64).contains(&i) {
                        "other"
                    } else {
                        "chosen"
                    }
                    .into(),
                ],
                ..Memory::new(format!("item-{i}"), "", i)
            })
            .collect(),
        ..Default::default()
    })
    .unwrap();
    let mut excluded: Vec<_> = (0..1023).map(|i| format!("outside-{i}")).collect();
    excluded.push("item-65".to_owned());
    let mut query = Query {
        feedback: Some(Feedback {
            positive: (0..32).map(|i| format!("item-{i}")).collect(),
            negative: (32..64).map(|i| format!("item-{i}")).collect(),
            ..Default::default()
        }),
        filter: Filter {
            exclude_ids: excluded,
            ..Default::default()
        },
        ..Default::default()
    };
    let result = db.search(query.clone()).unwrap();
    assert_eq!(result.hits.len(), 1);
    assert_eq!(result.hits[0].id, "item-64");
    query.filter.exclude_ids.push("extra".into());
    assert!(db.search(query).is_err());
}

#[test]
fn feedback_checks_the_raw_count_and_rejects_duplicates_in_either_list() {
    let db = Database::in_memory(2).unwrap();
    for id in ["p", "n"] {
        db.upsert(Memory {
            vector: Some(vec![1.0, 0.0]),
            ..Memory::new(id, "", 0)
        })
        .unwrap();
    }
    let search = |p: usize, n: usize| {
        db.search(Query {
            vector: Some(vec![0.0, 1.0]),
            feedback: Some(Feedback {
                positive: vec!["p".into(); p],
                negative: vec!["n".into(); n],
                ..Default::default()
            }),
            ..Default::default()
        })
    };
    for (p, n) in [(2, 0), (0, 2), (1, 2), (2, 1)] {
        assert!(matches!(search(p,n), Err(Error::Invalid(msg)) if msg.contains("duplicate")));
    }
    for (p, n) in [(0, 0), (65, 0), (0, 65), (32, 33)] {
        assert!(matches!(search(p,n), Err(Error::Invalid(msg)) if msg.contains("64")));
    }
    assert!(search(1, 1).is_ok());
}
