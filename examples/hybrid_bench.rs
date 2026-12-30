//! Reproducible recall/latency experiment with held-out query vectors.
//! Arguments: rows, dimensions, query count, clusters, seed, noise, ef:candidates pairs,
//! graph m, construction width, and number of timed passes per held-out query.
use memorybatter::*;
use serde_json::{Value, json};
use std::{collections::BTreeMap, env, hint::black_box, str::FromStr, time::Instant};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut x = self.0;
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
        x ^ (x >> 31)
    }
    fn float(&mut self) -> f32 {
        (self.next() as i32) as f32 / i32::MAX as f32
    }
    fn sample(&mut self, base: &[f32], noise: f32) -> Vec<f32> {
        base.iter().map(|&v| v + noise * self.float()).collect()
    }
}
fn arg<T: FromStr>(pos: usize, default: T) -> T {
    env::args()
        .nth(pos)
        .map(|s| s.parse().ok().expect("bad benchmark argument"))
        .unwrap_or(default)
}
fn summary(mut times: Vec<f64>) -> Value {
    times.sort_unstable_by(f64::total_cmp);
    let p = |i: usize| times[(times.len() * i).div_ceil(100) - 1];
    json!({"p50_us":p(50),"p95_us":p(95),"p99_us":p(99),"max_us":p(100)})
}
fn report(value: Value) {
    println!("{value}")
}
fn main() -> Result<()> {
    let n = arg(1, 50_000usize);
    let dim = arg(2, 96usize);
    let nq = arg(3, 128usize);
    let groups = arg(4, 128usize);
    let seed = arg(5, 1u64);
    let noise = arg(6, 1.0f32);
    let settings = arg(7, "64:32,96:64,160:96,256:128".to_owned());
    let profiles: Vec<(usize, usize)> = settings
        .split(',')
        .map(|p| {
            let (ef, budget) = p.split_once(':').unwrap();
            (ef.parse().unwrap(), budget.parse().unwrap())
        })
        .collect();
    assert!(n >= 2048 && nq > 0 && groups > 0 && groups < n);
    let mut rng = Rng(seed);
    let mut centers = vec![vec![0f32; dim]; groups];
    for c in &mut centers {
        for v in c {
            *v = rng.float()
        }
    }
    let graph = GraphConfig {
        m: arg(8, 16),
        ef_construction: arg(9, 100),
    };
    let rounds = arg(10, 1usize);
    assert!(rounds > 0);
    let samples = nq.checked_mul(rounds).expect("sample count overflow");
    let db = Database::in_memory_with_graph(dim, graph)?;
    let mut batch = Batch::default();
    let mut topics = Vec::with_capacity(n);
    let mut facets = Vec::with_capacity(n);
    let start = Instant::now();
    for i in 0..n {
        let topic = (rng.next() as usize) % groups;
        let facet = (rng.next() % 11) as usize;
        topics.push(topic);
        facets.push(facet);
        let vector = (dim > 0).then(|| rng.sample(&centers[topic], noise));
        let text = format!("工程记录 project{topic} stage{facet} 进展跟踪");
        let mut m = Memory {
            clues: vec![format!("项目{topic}"), format!("阶段{facet}")],
            tags: vec![format!("t{}", i % 4)],
            vector,
            ..Memory::new(format!("e{i}"), text, i as i64)
        };
        if i > 10 && i % 9 == 0 {
            m.links.push(format!("e{}", i - 9))
        }
        batch.upsert.push(m);
        if batch.upsert.len() == 1024 || i + 1 == n {
            db.apply(std::mem::take(&mut batch))?;
        }
        if (i + 1) % 50_000 == 0 {
            eprintln!(
                "built {} rows in {:.2}s",
                i + 1,
                start.elapsed().as_secs_f64()
            )
        }
    }
    report(
        json!({"stage":"build","rows":n,"dimension":dim,"queries":nq,"rounds":rounds,
        "samples_per_profile":samples,"groups":groups,"noise":noise,
        "seed":seed,"build_s":start.elapsed().as_secs_f64(),"stats":db.stats()}),
    );
    let mut queries = BTreeMap::<&str, Vec<Query>>::new();
    for _ in 0..nq {
        let i = rng.next() as usize % n;
        let topic = topics[i];
        let facet = facets[i];
        let mut add = |name, q| queries.entry(name).or_default().push(q);
        let vector = (dim > 0).then(|| rng.sample(&centers[topic], noise));
        let lexical = format!("project{topic} stage{facet}");
        let base = Query {
            vector: vector.clone(),
            ..Query::default()
        };
        let mixed = Query {
            text: lexical.clone(),
            clues: vec![format!("项目{topic}"), format!("阶段{facet}")],
            ..base.clone()
        };
        if dim > 0 {
            add("semantic", base.clone());
            add(
                "semantic_tag",
                Query {
                    filter: Filter {
                        all_tags: vec![format!("t{}", i % 4)],
                        ..Filter::default()
                    },
                    ..base
                },
            );
            add("hybrid", mixed.clone());
        }
        add(
            "lexical",
            Query {
                text: lexical,
                ..Default::default()
            },
        );
        add(
            "clues",
            Query {
                clues: mixed.clues.clone(),
                ..Default::default()
            },
        );
        add(
            "slice",
            Query {
                filter: Filter {
                    all_clues: vec![format!("项目{topic}")],
                    from: Some((i as i64) - ((n / 4) as i64)),
                    until: Some((i + n / 4) as i64),
                    ..Default::default()
                },
                ..mixed.clone()
            },
        );
        add(
            "near",
            Query {
                near: Some(Near {
                    at: i as i64,
                    half_life: (n / 10) as f64,
                }),
                ..mixed
            },
        );
        add(
            "timeline",
            Query {
                filter: Filter {
                    until: Some(i as i64 + 1),
                    ..Default::default()
                },
                ..Default::default()
            },
        );
    }
    for (name, list) in queries {
        let mut references = Vec::with_capacity(nq);
        let mut exact = Vec::new();
        for q in &list {
            let result = db.search(Query {
                mode: Mode::Exact,
                ..q.clone()
            })?;
            exact.push(result.stats.elapsed_us);
            references.push(
                result
                    .hits
                    .into_iter()
                    .map(|hit| hit.id)
                    .collect::<Vec<_>>(),
            );
        }
        report(json!({"stage":"reference","kind":name,"latency":summary(exact)}));
        for &(ef, candidates) in &profiles {
            let mut times = vec![];
            let mut recovered = 0;
            let mut total = 0;
            let mut first = 0;
            let mut scored = 0;
            let mut effective_ef = 0;
            let mut effective_candidates = 0;
            let mut plans = BTreeMap::<String, usize>::new();
            for (i, q) in list.iter().cycle().take(samples + 8).enumerate() {
                let q = Query {
                    ef,
                    candidates,
                    ..q.clone()
                };
                let timer = Instant::now();
                let result = black_box(db.search(black_box(q))?);
                let us = timer.elapsed().as_secs_f64() * 1e6;
                if i < 8 {
                    continue;
                }
                times.push(us);
                *plans.entry(result.stats.plan).or_default() += 1;
                scored += result.stats.scored;
                effective_ef = effective_ef.max(result.stats.ef_used);
                effective_candidates = effective_candidates.max(result.stats.candidate_budget);
                let reference = &references[i % nq];
                total += reference.len();
                recovered += result
                    .hits
                    .iter()
                    .filter(|h| reference.contains(&h.id))
                    .count();
                first += usize::from(result.hits.first().map(|h| &h.id) == reference.first());
            }
            report(
                json!({"stage":"result","kind":name,"ef":ef,"candidates":candidates,
                "max_ef_used":effective_ef,"max_candidates":effective_candidates,
                "plans":plans,"mean_scored":scored as f64/samples as f64,"latency":summary(times),
                "recall_at_10":recovered as f64/total.max(1) as f64,"top1_match":first as f64/samples as f64}),
            );
            if name == "timeline" || name == "slice" {
                break;
            }
        }
    }
    Ok(())
}
