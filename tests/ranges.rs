use memorybatter::*;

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
