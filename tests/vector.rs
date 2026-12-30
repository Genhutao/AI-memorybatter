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
