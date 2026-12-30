//! Seeded, single-threaded benchmark. Queries are disjoint from index inputs.
//! cargo run --release --example vector_bench -- 50000 96 128 256 1.0 16 100 10 32,64,128

use memorybatter::vector::{VectorIndex, normalize};
use serde_json::{Value, json};
use std::{env, hint::black_box, str::FromStr, time::Instant};

struct Random(u64);

impl Random {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut x = self.0;
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
        x ^ (x >> 31)
    }

    fn sample(&mut self, dest: &mut [f32], centers: &[Vec<f32>], noise: f32) -> usize {
        if centers.is_empty() {
            for y in &mut *dest {
                *y = (self.next() >> 32) as i32 as f32;
            }
            0
        } else {
            let label = (self.next() as usize) % centers.len();
            let center = &centers[label];
            for (y, c) in dest.iter_mut().zip(center) {
                *y = c + noise * (self.next() >> 32) as i32 as f32;
            }
            label
        }
    }
}

fn distribution(mut times_ns: Vec<u128>) -> Value {
    times_ns.sort_unstable();
    let p = |pct: usize| times_ns[(times_ns.len() * pct).div_ceil(100) - 1] as f64 / 1000.;
    json!({"p50_us":p(50usize), "p95_us":p(95usize), "p99_us":p(99usize)})
}

fn arg<T: FromStr>(i: usize, default: T) -> T {
    env::args().nth(i).map_or(default, |s| {
        s.parse()
            .unwrap_or_else(|_| panic!("invalid argument {i}: {s}"))
    })
}

fn main() {
    let rows = arg(1, 20_000usize);
    let dim = arg(2, 96usize);
    let n_queries = arg(3, 128usize);
    let clusters = arg(4, 128usize);
    let noise = arg(5, 1.0f32);
    let m = arg(6, 16usize);
    let ef_build = arg(7, 100usize);
    let k = arg(8, 10usize);
    let efs = arg(9, String::from("16,32,64,96,128,256"));
    let seed = arg(10, 1u64);
    let seed_count = arg(11, 0usize);
    assert!(n_queries > 0 && k > 0 && k <= rows && rows <= u32::MAX as usize && dim > 0);
    assert!(
        seed_count == 0 || clusters > 0,
        "clue seeds require cluster labels"
    );
    assert!(noise.is_finite() && noise >= 0.);
    let mut rng = Random(seed);
    let mut centers = vec![vec![0f32; dim]; clusters];
    for center in &mut centers {
        rng.sample(center, &[], 0.);
    }
    let mut v = vec![0f32; dim];
    let mut index = VectorIndex::with_params(dim, m, ef_build);
    index.reserve(rows);
    let mut clue_seeds = vec![vec![]; clusters.max(1)];
    let start = Instant::now();
    for row in 0..rows {
        let label = rng.sample(&mut v, &centers, noise);
        // Simulate a known categorical clue. Choose the first rows bearing
        // that clue, independently of query vectors and brute-force answers.
        if clue_seeds[label].len() < seed_count {
            clue_seeds[label].push(row as u32);
        }
        assert!(normalize(&mut v));
        index.insert(row as u32, &v);
    }
    let build_s = start.elapsed().as_secs_f64();
    assert!(index.is_valid());
    let mut queries = vec![vec![0f32; dim]; n_queries];
    let mut labels = Vec::with_capacity(n_queries);
    for query in &mut queries {
        labels.push(rng.sample(query, &centers, noise));
        assert!(normalize(query));
    }
    let mut times = Vec::with_capacity(n_queries);
    let truth: Vec<_> = queries
        .iter()
        .map(|q| {
            let start = Instant::now();
            let expected = black_box(index.exact(black_box(q), k));
            times.push(start.elapsed().as_nanos());
            expected
        })
        .collect();
    let mut results = Vec::new();
    for ef in efs.split(',').map(|s| s.parse::<usize>().unwrap()) {
        let plan = if index.prefers_exact(k, ef) {
            "exact"
        } else {
            "hnsw"
        };
        for seeded in [false, true] {
            if seeded && seed_count == 0 {
                continue;
            }
            let mut times = Vec::with_capacity(n_queries);
            let mut correct = 0;
            let mut top1 = 0;
            let run = |i: usize| {
                let seeds: &[u32] = if seeded { &clue_seeds[labels[i]] } else { &[] };
                index.search_with_seeds(black_box(&queries[i]), k, ef, seeds)
            };
            for i in 0..n_queries.min(16) {
                black_box(run(i));
            }
            for (i, expected) in truth.iter().enumerate() {
                let start = Instant::now();
                let hits = black_box(run(i));
                times.push(start.elapsed().as_nanos());
                top1 += usize::from(hits.first() == expected.first());
                correct += hits.iter().filter(|hit| expected.contains(hit)).count();
            }
            results.push(
                json!({"ef":ef, "plan":plan, "clue_seeds":if seeded { seed_count } else { 0 },
                "latency":distribution(times), "recall_at_k": correct as f64 / (n_queries*k) as f64,
                "top1_match": top1 as f64 / n_queries as f64}),
            );
        }
    }
    println!(
        "{}",
        json!({
            "data":{"rows":rows, "dim":dim, "queries":n_queries, "clusters":clusters,
                     "noise":noise, "seed":seed},
            "config":{"m":m, "ef_build":ef_build, "k":k},
            "index":{"heap_bytes":index.estimated_bytes(), "bytes_per_row":index.estimated_bytes() as f64 / rows as f64,
                     "build_s":build_s, "rows_per_s":rows as f64 / build_s},
            "exact": distribution(times), "search":results
        })
    );
}
