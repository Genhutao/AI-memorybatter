//! cargo run -j 2 --release --example lexical_bench -- 100000 1000 96
use memorybatter::lexical::{LexicalIndex, LexicalQuery};
use std::{hint::black_box, time::Instant};

const ACTIONS: [&str; 10] = [
    "部署文档",
    "发票报销",
    "订单退款",
    "检索优化",
    "火车预订",
    "修复故障",
    "周报总结",
    "航班取消",
    "语义向量",
    "数据备份",
];
const PLACES: [&str; 8] = [
    "上海", "北京", "成都", "杭州", "深圳", "南京", "广州", "武汉",
];

fn row(id: u32) -> String {
    let action = ACTIONS[(id / 8 % 10) as usize];
    let place = PLACES[(id % 8) as usize];
    let team = (id / 80) % 61;
    let detail = if (id / 4880).is_multiple_of(8) {
        ""
    } else {
        " 需要再次确认"
    };
    format!("项目 team{team} {place} 会议记录 {action} 工单 LT-{id}{detail}")
}

fn exhaustive(index: &LexicalIndex, query: &LexicalQuery, n: u32, k: usize) -> Vec<(u32, f32)> {
    let mut hits = (0..n)
        .map(|id| (id, index.score(id, query)))
        .filter(|(_, score)| *score > 0.0)
        .collect::<Vec<_>>();
    let rank = |a: &(u32, f32), b: &(u32, f32)| b.1.total_cmp(&a.1).then_with(|| b.0.cmp(&a.0));
    if hits.len() > k {
        hits.select_nth_unstable_by(k, rank);
        hits.truncate(k);
    }
    hits.sort_unstable_by(rank);
    hits
}

fn probe(i: usize, n: u32) -> String {
    let value = (i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    let id = ((value >> 16) % u64::from(n)) as u32;
    let team = id / 80 % 61;
    let place = PLACES[(id % 8) as usize];
    let action_idx = (id / 8 % 10) as usize;
    let action = ACTIONS[action_idx];
    let alternate = ACTIONS[(action_idx + 1) % ACTIONS.len()];
    match i % 6 {
        0 => format!("LT-{id}"),
        1 => format!("{place} {action}"),
        2 => format!("team{team} {place} {action}"),
        3 => format!("team{team} {place} {action} {alternate}"),
        4 => format!("会议记录 {place} {action}"),
        _ => format!("工单 LT-{id} 项目"),
    }
}

fn main() {
    let mut args = std::env::args().skip(1);
    let n: u32 = args.next().map(|v| v.parse().unwrap()).unwrap_or(100_000);
    let rounds: usize = args.next().map(|v| v.parse().unwrap()).unwrap_or(500);
    let probes: usize = args.next().map(|v| v.parse().unwrap()).unwrap_or(96);
    assert!(n >= 100 && rounds > 0 && probes > 0);
    let k = 10;
    let mut index = LexicalIndex::new();
    let start = Instant::now();
    for id in 0..n {
        index.insert(id, &row(id));
    }
    println!(
        "n={n}, k={k}, rounds={rounds}, build={:.3}s, index={:.1}MiB, {:.0} bytes/row",
        start.elapsed().as_secs_f64(),
        index.estimated_bytes() as f64 / 1048576.0,
        index.estimated_bytes() as f64 / f64::from(n)
    );
    let variable = format!("项目 LT-{} 会议记录", n / 2);
    for text in [
        "LT-27",
        "工单 LT-39",
        "项目",
        "会议记录",
        "上海",
        "上海 发票报销",
        "上海 退款",
        "北京 refund",
        "team5 上海 语义向量",
        "team31 杭州 会议记录 检索优化",
        &variable,
        "航空航天未知词",
    ] {
        let q = index.prepare(text);
        let oracle = exhaustive(&index, &q, n, k);
        let top = index.search(&q, k);
        let mut times = Vec::with_capacity(rounds);
        for _ in 0..rounds {
            let then = Instant::now();
            let prepared = index.prepare(black_box(text));
            black_box(index.search(&prepared, k));
            times.push(then.elapsed().as_nanos());
        }
        times.sort_unstable();
        let pct = |p: usize| times[(rounds - 1) * p / 100] as f64 / 1000.0;
        let tied = oracle.last().map_or(0.0, |v| v.1);
        let recall = top.iter().filter(|hit| oracle.contains(*hit)).count();
        let eq = top.iter().filter(|hit| hit.1 >= tied).count();
        println!(
            "{text:25} p50={:>6.2} p95={:>6.2} p99={:>6.2} us; exact={recall:2}/{} incl_ties={eq:2}/{}",
            pct(50),
            pct(95),
            pct(99),
            oracle.len(),
            oracle.len()
        );
    }
    let mut times = Vec::new();
    let (mut found, mut wanted, mut matches) = (0, 0, 0);
    for i in 0..probes {
        let text = probe(i, n);
        // Vary the query and time the first call before computing its oracle.
        let then = Instant::now();
        let q = index.prepare(black_box(&text));
        let top = index.search(&q, k);
        times.push(then.elapsed().as_nanos());
        let oracle = exhaustive(&index, &q, n, k);
        matches += usize::from(top == oracle);
        found += top.iter().filter(|hit| oracle.contains(*hit)).count();
        wanted += oracle.len();
    }
    times.sort_unstable();
    let pct = |p: usize| times[(probes - 1) * p / 100] as f64 / 1000.0;
    println!(
        "mixed probes={probes} p50={:.2} p95={:.2} p99={:.2} us; identical={matches}/{probes}; exact={found}/{wanted} ({:.2}%)",
        pct(50),
        pct(95),
        pct(99),
        found as f64 * 100.0 / wanted as f64
    );
}
