use memorybatter::vector::{VectorIndex, dot, normalize};

#[test]
fn flat_pages_resume_without_graph_allocations_and_stay_exact() {
    let mut flat = VectorIndex::with_params(32, 0, 0);
    flat.reserve(15000);
    for id in 0..12_000 {
        flat.insert(id * 2, &vector(id as u64, 32));
    }
    assert!(flat.is_valid());
    assert!(flat.prefers_exact(10, 1));
    assert!(flat.estimated_bytes() < 15000 * 144);
    let mut restored: VectorIndex =
        bincode::deserialize(&bincode::serialize(&flat).unwrap()).unwrap();
    restored.insert(24001, &vector(807, 32));
    assert!(restored.is_valid());
    for i in 0..9 {
        let q = vector(90000 + i, 32);
        assert_eq!(
            restored.search_with_seeds(&q, 5, 4, &[2, 6]),
            restored.exact(&q, 5)
        );
    }
}

fn vector(seed: u64, dim: usize) -> Vec<f32> {
    let mut state = seed.wrapping_add(11);
    let mut v: Vec<_> = (0..dim)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 32) as i32 as f32
        })
        .collect();
    assert!(normalize(&mut v));
    v
}

#[test]
fn stable_normalization_and_all_simd_tails() {
    assert!(!normalize(&mut []));
    assert!(!normalize(&mut [0., 0.]));
    assert!(!normalize(&mut [f32::INFINITY, 0.]));
    assert!(!normalize(&mut [0., f32::NAN]));
    for x in [f32::MAX, f32::MIN_POSITIVE, f32::from_bits(1)] {
        let mut v = [x, -x, x];
        assert!(normalize(&mut v));
        assert!((dot(&v, &v) - 1.).abs() < 2e-6);
    }
    for dim in (1..136).chain([384, 512, 768, 1024, 1539]) {
        let a = vector(42, dim);
        let b = vector(71, dim);
        let truth: f64 = a
            .iter()
            .zip(&b)
            .map(|(x, y)| f64::from(*x) * f64::from(*y))
            .sum();
        assert!((f64::from(dot(&a, &b)) - truth).abs() < 2e-6);
    }
}

#[test]
fn sparse_ids_ties_and_empty_queries() {
    let empty = VectorIndex::new(0);
    assert!(empty.is_valid() && empty.is_empty());
    assert!(empty.exact(&[], 1).is_empty());
    assert!(empty.search_with_seeds(&[], 1, 1, &[0]).is_empty());
    let encoded = bincode::serialize(&empty).unwrap();
    assert!(
        bincode::deserialize::<VectorIndex>(&encoded)
            .unwrap()
            .is_valid()
    );
    let mut idx = VectorIndex::new(2);
    assert!(idx.is_valid() && idx.is_empty());
    assert!(idx.search(&[1., 0.], 10, 20).is_empty());
    idx.insert(8, &[1., 0.]);
    idx.insert(9, &[0., 1.]);
    idx.insert(10_000_000, &[-1., 0.]);
    idx.insert(u32::MAX, &[1., 0.]);
    assert_eq!(idx.len(), 4);
    assert_eq!(idx.get(0), None);
    assert_eq!(idx.get(10), None);
    assert_eq!(idx.get(9), Some(&[0., 1.][..]));
    assert_eq!(idx.similarity(u32::MAX, &[1., 0.]), Some(1.));
    assert_eq!(idx.similarity(10_000_000, &[1., 0.]), Some(-1.));
    assert_eq!(
        idx.exact(&[1., 0.], usize::MAX),
        vec![(8, 1.), (u32::MAX, 1.), (9, 0.), (10_000_000, -1.)]
    );
    assert_eq!(idx.search(&[1., 0.], 2, 0), vec![(8, 1.), (u32::MAX, 1.)]);
    assert!(idx.search(&[1., 0.], 0, 4).is_empty());
    assert!(idx.exact(&[1., 0.], 0).is_empty());
    assert!(idx.estimated_bytes() < 2048);
    assert!(idx.is_valid());
}

#[test]
fn snapshot_append_matches_uninterrupted_graph() {
    let mut idx = VectorIndex::with_params(17, 5, 16);
    for row in 0..280 {
        idx.insert(row * 3, &vector(u64::from(row), 17));
    }
    assert!(idx.is_valid());
    let bytes = bincode::serialize(&idx).unwrap();
    let mut restored: VectorIndex = bincode::deserialize(&bytes).unwrap();
    assert!(restored.is_valid());
    for row in 280..340 {
        let v = vector(u64::from(row), 17);
        idx.insert(row * 3, &v);
        restored.insert(row * 3, &v);
    }
    assert_eq!(
        bincode::serialize(&idx).unwrap(),
        bincode::serialize(&restored).unwrap()
    );
    let q = vector(92, 17);
    assert_eq!(idx.search(&q, 10, 32), restored.search(&q, 10, 32));
    assert_eq!(restored.search(&q, 10, usize::MAX), restored.exact(&q, 10));
    assert!(restored.is_valid());
}

#[test]
fn ann_matches_brute_force_on_held_out_queries_in_parallel() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<VectorIndex>();
    let mut idx = VectorIndex::with_params(24, 10, 48);
    idx.reserve(2200);
    for row in 0..2200 {
        idx.insert(row * 2, &vector(u64::from(row), 24));
    }
    assert!(idx.is_valid());
    assert!(!idx.prefers_exact(10, 36));
    std::thread::scope(|scope| {
        for worker in 0..4 {
            let index = &idx;
            scope.spawn(move || {
                let mut recalled = 0;
                for query in 0..16 {
                    let q = vector(5555 + worker * 16 + query, 24);
                    let actual = index.search(&q, 10, 36);
                    let mut reference: Vec<_> = (0..2200)
                        .map(|row| (row * 2, index.similarity(row * 2, &q).unwrap()))
                        .collect();
                    reference
                        .sort_unstable_by(|(a, x), (b, y)| y.total_cmp(x).then_with(|| a.cmp(b)));
                    reference.truncate(10);
                    assert_eq!(reference, index.exact(&q, 10));
                    assert_eq!(actual.len(), 10);
                    assert!(actual.windows(2).all(|w| w[0].1 >= w[1].1));
                    recalled += actual.iter().filter(|hit| reference.contains(hit)).count();
                }
                assert!(recalled >= 140, "recall {recalled}/160");
            });
        }
    });
}

#[test]
fn duplicate_heavy_graph_is_searchable() {
    let mut idx = VectorIndex::with_params(2, 4, 10);
    for row in 0..1000 {
        idx.insert(row, &[1., 0.]);
    }
    assert!(idx.is_valid());
    let hits = idx.search(&[1., 0.], 8, 12);
    assert_eq!(hits.len(), 8);
    assert!(hits.windows(2).all(|w| w[0].0 < w[1].0));
    assert!(hits.iter().all(|hit| hit.1 == 1.));
    assert!(!idx.prefers_exact(32, 32));
    assert_eq!(idx.search(&[1., 0.], 32, 32).len(), 32);
    idx.insert(1000, &[0., 1.]);
    assert_eq!(idx.search(&[0., 1.], 1, 16), vec![(1000, 1.)]);
}

#[test]
fn seeded_traversal_respects_sparse_ids_and_cosine() {
    let mut idx = VectorIndex::with_params(20, 4, 8);
    for row in 0..500 {
        idx.insert(row * 4, &vector(u64::from(row), 20));
    }
    assert!(!idx.prefers_exact(5, 5));
    let query = vector(2000, 20);
    let truth = idx.exact(&query, 5);
    let mut seeds = vec![u32::MAX, 999, 0, 0];
    seeds.extend(truth.iter().map(|hit| hit.0));
    assert_eq!(idx.search_with_seeds(&query, 5, 5, &seeds), truth);
    assert_eq!(
        idx.search_with_seeds(&query, 5, 5, &[999, 999, u32::MAX]),
        idx.search(&query, 5, 5)
    );
}

#[test]
fn sq4_reranks_full_precision_rows_and_merges_sparse_seeds() {
    let mut index = VectorIndex::with_params(207, 0, 4);
    for row in 0..4099 {
        index.insert(row * 7, &vector(u64::from(row), 207));
    }
    assert!(index.is_valid());
    let mut recalled = 0;
    for seed in 0..32 {
        let q = vector(20000 + seed, 207);
        let truth = index.exact(&q, 10);
        let actual = index.search(&q, 10, 128);
        assert_eq!(actual.len(), 10);
        for &(id, score) in &actual {
            assert_eq!(score, dot(&q, index.get(id).unwrap()));
            recalled += usize::from(truth.contains(&(id, score)));
        }
        let mut seeds: Vec<_> = truth.iter().map(|item| item.0).collect();
        seeds.extend([0, 1, 1, u32::MAX]);
        assert_eq!(index.search_with_seeds(&q, 10, 1, &seeds), truth);
    }
    assert!(recalled >= 317, "recall {recalled}/320");
    let q = vector(3314, 207);
    assert_eq!(index.search(&q, 1, 12)[0].0, 3314 * 7);
    assert_eq!(index.search(&q, 5000, 3), index.exact(&q, 5000));
    assert!(index.search(&q, 0, 0).is_empty());
}

#[test]
fn sq4_batches_preserve_single_query_scores_order_and_filters() {
    use memorybatter::{Batch, Database, Filter, GraphConfig, Memory, Mode, Query};
    let db = Database::in_memory_with_graph(207, GraphConfig::sq4()).unwrap();
    db.apply(Batch {
        upsert: (0..4703)
            .map(|i| Memory {
                vector: Some(vector(i, 207)),
                ..Memory::new(i.to_string(), "", i as i64)
            })
            .collect(),
        delete: vec![],
    })
    .unwrap();
    let mut queries: Vec<_> = (0..39)
        .map(|i| Query {
            vector: Some(vector(12000 + i, 207)),
            limit: (i % 7 + 1) as usize,
            offset: i as usize % 4,
            ef: 64 + i as usize * 2,
            ..Default::default()
        })
        .collect();
    queries[1].mode = Mode::Exact;
    queries[2].filter = Filter {
        from: Some(4635),
        ..Default::default()
    };
    queries[3] = Query::default();
    queries[4].ef = 10000;
    queries[5].clues = vec!["ambient".into()];
    let many = db.search_many(queries.clone()).unwrap();
    assert_eq!(many.len(), queries.len());
    for (i, (query, item)) in queries.iter().zip(many).enumerate() {
        let single = db.search(query.clone()).unwrap();
        assert_eq!(
            serde_json::to_value(&item.hits).unwrap(),
            serde_json::to_value(&single.hits).unwrap(),
            "query {i}"
        );
        if single.stats.plan == "vector_sq4" {
            assert_eq!(item.stats.plan, "vector_sq4_batch");
        } else {
            assert_eq!(item.stats.plan, single.stats.plan);
        }
        assert_eq!(item.stats.ef_used, single.stats.ef_used);
    }
    queries[19].vector = Some(vec![0.; 207]);
    assert!(db.search_many(queries).is_err());
    assert!(db.search_many(vec![]).unwrap().is_empty());
}

#[test]
fn sq4_handles_zero_residuals_and_stable_ties() {
    let mut index = VectorIndex::with_params(3, 0, 4);
    for i in 0..2101 {
        index.insert(i, &[1., 0., 0.]);
    }
    index.insert(2101, &[0., 1., 0.]);
    for query in [[1., 0., 0.], [0., 1., 0.], [-1., 0., 0.], [0., 0., 1.]] {
        assert_eq!(index.search(&query, 10, 32), index.exact(&query, 10));
    }
}

#[test]
fn sq4_rebuilds_after_checkpoint_wal_replay_and_compaction() {
    use memorybatter::{Batch, Database, Filter, GraphConfig, Memory, Query};
    let dir = tempfile::tempdir().unwrap();
    let open = || Database::open_with_graph(dir.path(), 33, GraphConfig::sq4()).unwrap();
    let record = |i: u32| Memory {
        vector: Some(vector(u64::from(i), 33)),
        tags: vec![(i % 5).to_string()],
        ..Memory::new(i.to_string(), "", i.into())
    };
    let query = |i| Query {
        vector: Some(vector(i, 33)),
        limit: 5,
        ..Default::default()
    };
    let ordered = |db: &Database, i| {
        db.search(query(i))
            .unwrap()
            .hits
            .into_iter()
            .map(|hit| (hit.id, hit.score))
            .collect::<Vec<_>>()
    };
    let db = open();
    db.apply(Batch {
        upsert: (0..3099).map(record).collect(),
        delete: vec![],
    })
    .unwrap();
    db.checkpoint().unwrap();
    let expected = ordered(&db, 2201);
    assert_eq!(expected[0].0, "2201");
    drop(db);
    let db = open();
    assert!(db.stats().snapshot_loaded);
    assert_eq!(ordered(&db, 2201), expected);
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") {
        assert_eq!(db.search(query(2201)).unwrap().stats.plan, "vector_sq4");
    }
    db.upsert(record(3200)).unwrap();
    db.delete("2201").unwrap();
    let expected = ordered(&db, 3200);
    assert_eq!(expected[0].0, "3200");
    drop(db);
    let db = open();
    assert!(db.stats().snapshot_loaded);
    assert_eq!(ordered(&db, 3200), expected);
    assert!(ordered(&db, 2201).iter().all(|(id, _)| id != "2201"));
    db.compact().unwrap();
    db.checkpoint().unwrap();
    drop(db);
    let db = open();
    assert_eq!(db.stats().tombstones, 0);
    assert_eq!(ordered(&db, 3200)[0].0, "3200");
    let result = db
        .search(Query {
            filter: Filter {
                all_tags: vec!["2".into()],
                ..Default::default()
            },
            ..query(3200)
        })
        .unwrap();
    assert_eq!(result.hits.len(), 5);
    assert!(result.hits.iter().all(|h| h.tags == ["2"]));
}

#[test]
fn means_follow_live_vectors_and_survive_compaction_and_reopen() {
    use memorybatter::{Database, Memory};
    let dir = tempfile::tempdir().unwrap();
    let row = |key: &str, vector: Option<[f32; 2]>| Memory {
        vector: vector.map(|v| v.to_vec()),
        ..Memory::new(key, "", 0)
    };
    {
        let db = Database::open(dir.path(), 2).unwrap();
        db.upsert(row("x", Some([0., -1.]))).unwrap();
        db.upsert(row("x", Some([3., 0.]))).unwrap();
        db.upsert(row("none", None)).unwrap();
        assert_eq!(db.vector_mean(), Some(vec![1., 0.]));
        db.upsert(row("y", Some([0., 2.]))).unwrap();
        assert_eq!(db.vector_mean(), Some(vec![0.5, 0.5]));
        db.upsert(row("x", None)).unwrap();
        assert_eq!(db.vector_mean(), Some(vec![0., 1.]));
        db.delete("y").unwrap();
        assert_eq!(db.vector_mean(), None);
        db.upsert(row("z", Some([-2., 0.]))).unwrap();
        db.compact().unwrap();
        assert_eq!(db.vector_mean(), Some(vec![-1., 0.]));
        db.checkpoint().unwrap();
    }
    let db = Database::open(dir.path(), 2).unwrap();
    assert!(db.stats().snapshot_loaded);
    assert_eq!(db.vector_mean(), Some(vec![-1., 0.]));
    db.delete("z").unwrap();
    assert_eq!(db.vector_mean(), None);
    assert_eq!(Database::in_memory(0).unwrap().vector_mean(), None);
}
