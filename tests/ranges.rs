use memorybatter::*;

#[test]
fn grouped_alternatives_intersect_before_ranking_and_respect_unknown_terms() {
    let db = Database::in_memory(2).unwrap();
    for i in 0..200 {
        let mut row = Memory::new(format!("r{i}"), "日志", i);
        row.clues = vec![
            if i % 2 == 0 { "小李" } else { "小王" }.into(),
            if i < 5 { "Ａ组" } else { "B组" }.into(),
        ];
        row.tags = vec![
            if i % 3 == 0 { "日志" } else { "票据" }.into(),
            "有效".into(),
        ];
        row.vector = Some(vec![1., 0.]);
        db.upsert(row).unwrap();
    }
    let mut q = Query {
        limit: 2,
        filter: Filter {
            any_clues: vec!["小王".into(), "外部".into()],
            clue_groups: vec![
                vec!["未注册".into(), "a组".into()],
                vec!["小王".into(), "小李".into()],
            ],
            tag_groups: vec![vec!["有效".into()], vec!["票据".into(), "车票".into()]],
            from: Some(1),
            until: Some(150),
            ..Default::default()
        },
        ..Default::default()
    };
    for vector in [None, Some(vec![1., 0.])] {
        q.vector = vector;
        for mode in [Mode::Auto, Mode::Exact, Mode::Fast] {
            q.mode = mode;
            let result = db.search(q.clone()).unwrap();
            assert_eq!(result.hits.len(), 1);
            assert_eq!(result.hits[0].id, "r1");
        }
    }
    q.filter.clue_groups.push(vec!["不存在".into()]);
    assert!(db.search(q.clone()).unwrap().hits.is_empty());
    for groups in [
        vec![vec![]],
        vec![vec![" ".into()]],
        vec![vec!["x".into(); 513]; 2],
    ] {
        q.filter.tag_groups = groups;
        assert!(db.search(q.clone()).is_err());
    }
}

#[test]
fn dominant_source_exclusions_skip_a_dense_posting_and_still_check_rows() {
    let db = Database::in_memory(2).unwrap();
    let mut rows = Vec::new();
    for i in 0..12_000 {
        let mut row = Memory::new(format!("r{i}"), "页", i);
        row.vector = Some(vec![1., 0.]);
        if i != 5 {
            let source = match i {
                0 | 11_999 => "edge",
                6700 => "reserved",
                6 => "different",
                _ => "huge",
            };
            row.attrs.insert("source".into(), source.into());
        }
        rows.push(row);
    }
    db.apply(Batch {
        upsert: rows,
        ..Default::default()
    })
    .unwrap();
    let mut query = Query {
        vector: Some(vec![1., 0.]),
        ..Default::default()
    };
    query
        .filter
        .exclude_attrs
        .insert("source".into(), vec!["huge".into(), "reserved".into()]);
    let result = db.search(query.clone()).unwrap();
    assert_eq!(result.stats.plan, "filtered_exact");
    assert_eq!(result.stats.scored, 4);
    assert_eq!(
        result.hits.iter().map(|h| h.timestamp).collect::<Vec<_>>(),
        [11_999, 6, 5, 0]
    );
    query.filter.from = Some(5);
    query.filter.until = Some(6701);
    db.delete("r6").unwrap();
    for mode in [Mode::Auto, Mode::Exact, Mode::Fast] {
        query.mode = mode;
        let result = db.search(query.clone()).unwrap();
        assert_eq!(result.hits.len(), 1);
        assert_eq!(result.hits[0].id, "r5");
    }
}

#[test]
fn exclusions_apply_before_top_k_and_do_not_require_missing_attributes() {
    let db = Database::in_memory(2).unwrap();
    for (i, value) in [
        None,
        Some("B"),
        Some("b"),
        Some(""),
        Some("a"),
        Some("other"),
    ]
    .iter()
    .enumerate()
    {
        let mut row = Memory::new(format!("p{i}"), "同一主题", i as i64);
        row.vector = Some(vec![1., 0.]);
        if let Some(value) = value {
            row.attrs.insert("source".into(), value.to_string());
        }
        row.attrs
            .insert("group".into(), if i == 5 { "x" } else { "y" }.into());
        db.upsert(row).unwrap();
    }
    let mut q = Query {
        limit: 2,
        ..Default::default()
    };
    q.filter
        .exclude_attrs
        .insert("source".into(), vec!["a".into(), "b".into(), "".into()]);
    q.filter
        .exclude_attrs
        .insert("group".into(), vec!["x".into()]);
    for vector in [None, Some(vec![1., 0.])] {
        q.vector = vector;
        for mode in [Mode::Auto, Mode::Exact, Mode::Fast] {
            q.mode = mode;
            let result = db.search(q.clone()).unwrap();
            let ids: Vec<_> = result.hits.iter().map(|h| h.id.as_str()).collect();
            assert_eq!(ids, ["p1", "p0"]);
        }
    }
    q.filter.attrs.insert("source".into(), "a".into());
    assert!(db.search(q.clone()).unwrap().hits.is_empty());
    for invalid in [vec!["a\0b".into()], vec![String::new(); 1025]] {
        q.filter.exclude_attrs.insert("source".into(), invalid);
        assert!(db.search(q.clone()).is_err());
    }
}

#[test]
fn range_filters_are_half_open_and_exclude_missing_or_malformed_values() {
    let db = Database::in_memory(2).unwrap();
    let values = [
        "-12",
        "9",
        "10",
        "15",
        "20",
        "30",
        "",
        "11ms",
        "18446744073709551615",
    ];
    for (idx, value) in values.iter().enumerate() {
        let mut m = Memory::new(format!("id{idx}"), "火箭发射", idx as i64);
        m.attrs.insert("ms_end".into(), "12".into());
        if !value.is_empty() {
            m.attrs.insert("ms".into(), value.to_string());
        }
        m.attrs.insert("page".into(), (idx % 2).to_string());
        m.vector = Some(vec![1., 0.5]);
        db.upsert(m).unwrap();
    }
    let filter = Filter {
        ranges: [
            (
                "ms".into(),
                IntegerRange {
                    gte: Some(10),
                    lt: Some(20),
                },
            ),
            (
                "page".into(),
                IntegerRange {
                    gte: None,
                    lt: Some(1),
                },
            ),
        ]
        .into(),
        ..Default::default()
    };
    for mode in [Mode::Exact, Mode::Auto, Mode::Fast] {
        for query in [
            Query::default(),
            Query {
                vector: Some(vec![0.5, 1.]),
                text: "发射".into(),
                ..Default::default()
            },
        ] {
            let out = db
                .search(Query {
                    mode,
                    filter: filter.clone(),
                    ..query
                })
                .unwrap();
            assert_eq!(out.hits.len(), 1);
            assert_eq!(out.hits[0].id, "id2");
        }
    }
    let mut q = Query::default();
    q.filter.ranges.insert(
        "ms".into(),
        IntegerRange {
            gte: Some(-12),
            lt: None,
        },
    );
    assert_eq!(db.search(q).unwrap().hits.len(), 6);
}

#[test]
fn malformed_ranges_rejected_even_for_empty_databases() {
    for r in [
        IntegerRange::default(),
        IntegerRange {
            gte: Some(1),
            lt: Some(1),
        },
        IntegerRange {
            gte: Some(3),
            lt: Some(2),
        },
    ] {
        let db = Database::in_memory(0).unwrap();
        let mut q = Query::default();
        q.filter.ranges.insert("ms".into(), r);
        assert!(db.search(q).is_err());
    }
}
