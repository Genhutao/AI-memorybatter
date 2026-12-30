use memorybatter::lexical::{LexicalIndex, LexicalQuery, canonical};

fn corpus(rows: &[&str]) -> LexicalIndex {
    let mut index = LexicalIndex::new();
    for (id, text) in rows.iter().enumerate() {
        index.insert(id as u32, text);
    }
    index
}

fn exhaustive(index: &LexicalIndex, query: &LexicalQuery, n: u32, k: usize) -> Vec<(u32, f32)> {
    let mut hits = (0..n)
        .map(|id| (id, index.score(id, query)))
        .filter(|(_, score)| *score > 0.0)
        .collect::<Vec<_>>();
    hits.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| b.0.cmp(&a.0)));
    hits.truncate(k);
    hits
}

#[test]
fn normalization_does_not_merge_code_and_symbols() {
    assert_eq!(
        canonical("  Ｍｕｎｃｈｅｎ　 猫\t\nABC! "),
        "munchen 猫 abc!"
    );
    assert_eq!(canonical(" Cafe\u{301} "), "café");
    assert_eq!(canonical("  FOO\n\t\r BAR "), "foo bar");
    assert_eq!(canonical("Ｃ＋＋"), "c++");
    assert_ne!(canonical("Ｃ#"), canonical("C++"));
    assert_ne!(canonical("A1"), canonical("A 1"));
}

#[test]
fn mixed_script_identifiers_and_phrases() {
    let index = corpus(&[
        "C++ 迁移 ticket XT-830",
        "C# 迁移 ticket XT-831",
        "Rust ticket XT-830",
        "火星计划 评审",
        "火星 评审 计划",
        "Silent lake",
        "Lake silent",
        "Node.js 版本 v1.2.30",
        "node.js 版本 v1.2.3",
        "c 咖啡",
        "支持𠀀𠀁，音符🍎",
        "Cafe\u{301} 明细",
    ]);
    for (q, first) in [
        ("Ｃ＋＋", 0),
        ("c#", 1),
        ("C", 9),
        ("Rust XT-830", 2),
        ("火星计划", 3),
        ("silent LAKE", 5),
        ("lake silent", 6),
        ("NODE.JS v1.2.3", 8),
        ("v1.2.30", 7),
        ("𠀀𠀁", 10),
        ("CAFÉ", 11),
    ] {
        let query = index.prepare(q);
        let hits = index.search(&query, 20);
        assert_eq!(hits[0].0, first, "{q:?} {hits:?}");
        assert_eq!(hits, exhaustive(&index, &query, 12, 20));
    }
}

#[test]
fn optional_bilingual_matching_keeps_exact_surface_first() {
    let index = corpus(&["大夫", "医生", "doctor", "hospital"]);
    let literal = index.prepare_with_expansion("医生", false);
    let expanded = index.prepare("医生");
    let hits = index.search(&expanded, 10);
    assert_eq!(index.search(&literal, 10).len(), 1);
    assert_eq!(hits[0].0, 1);
    assert_eq!(hits.len(), 3);
    assert!(hits[0].1 > hits[1].1 && hits[1].1 > 0.0);
    let index = corpus(&["开会 明早", "火车"]);
    assert_eq!(index.search(&index.prepare("会议"), 1)[0].0, 0);
    assert!(index.prepare_with_expansion("meeting", false).is_empty());
    assert_eq!(index.search(&index.prepare("meeting"), 1)[0].0, 0);
}

#[test]
fn scores_handle_empty_and_repeated_evidence() {
    let index = corpus(&[
        "",
        "  !  ",
        "red",
        "red red red",
        "long red blue orange mango berry grapes",
    ]);
    for q in ["", "🎉", "?!\n", "unknownword"] {
        let query = index.prepare(q);
        assert!(query.is_empty());
        assert!(index.search(&query, 10).is_empty());
        assert_eq!(index.score(0, &query), 0.0);
    }
    let query = index.prepare("red");
    assert!(index.search(&query, 0).is_empty());
    assert_eq!(index.score(u32::MAX, &query), 0.0);
    assert!(index.score(3, &query) > index.score(2, &query));
    assert!(index.score(2, &query) > index.score(4, &query));
    assert!(index.score(2, &query) > index.score(2, &index.prepare("red unknownword")));
    for (row, score) in index.search(&query, usize::MAX) {
        assert_eq!(score, index.score(row, &query));
        assert!((0.0..=1.0).contains(&score));
    }
}

#[test]
fn common_fragments_are_not_full_query_matches() {
    let index = corpus(&[
        "上海 航班 工单 LT-97",
        "北京 航班 工单 LT-27",
        "the dog",
        "在家办公",
    ]);
    for q in ["航空航天", "LT-123456", "the unicorn"] {
        let query = index.prepare(q);
        assert!(index.search(&query, 10).is_empty(), "{q}");
    }
    for (q, n) in [("LT-97", 1), ("航", 2), ("lt", 2), ("97", 1), ("在家", 1)] {
        assert_eq!(index.search(&index.prepare(q), 10).len(), n, "{q}");
    }
}

#[test]
fn distinct_informative_characters_recover_reordered_chinese() {
    let index = corpus(&["已还借书卡", "归档材料", "图书归还", "补办卡片"]);
    let q = index.prepare("图书归还");
    let hits = index.search(&q, 10);
    assert_eq!(hits.len(), 2);
    assert_eq!((hits[0].0, hits[1].0), (2, 0));
    assert!(hits[0].1 > hits[1].1);
    assert_eq!(index.exact_candidates(&q, 64), Some(vec![0, 2]));
    assert_eq!(index.score(1, &q), 0.0);
}

#[test]
fn intersection_recovers_old_joint_evidence_even_when_individual_terms_are_hot() {
    let mut index = LexicalIndex::new();
    for id in 0..24_000 {
        let text = match id {
            500..=517 => "团队 深圳 工作简报",
            200..500 => "深圳",
            n if n % 2 == 0 => "团队",
            _ => "深圳",
        };
        index.insert(id, text);
    }
    let q = index.prepare("深圳 团队");
    let hits = index.search(&q, 10);
    assert_eq!(hits, exhaustive(&index, &q, 24_000, 10));
    assert_eq!(hits[0].0, 517);
}

#[test]
fn shared_characters_do_not_crowd_out_mutually_exclusive_terms() {
    let mut index = LexicalIndex::new();
    for id in 0..32_768 {
        let team = id / 8 % 8;
        let place = ["北京", "上海"][(id % 2) as usize];
        let action = ["订单退款", "火车预订", "发票报销", "周报总结"][(id / 2 % 4) as usize];
        index.insert(id, &format!("team{team} {place} {action}"));
    }
    let q = index.prepare("team3 上海 订单退款 发票报销");
    assert_eq!(index.search(&q, 10), exhaustive(&index, &q, 32_768, 10));
}

#[test]
fn exact_candidates_respect_the_budget_and_include_all_positive_rows() {
    let index = corpus(&[
        "工单 LT-27",
        "工单 LT-28",
        "报销 发票",
        "工单 发票",
        "invoice",
    ]);
    let q = index.prepare("工单 invoice");
    assert_eq!(index.exact_candidates(&q, 3), None);
    assert_eq!(index.exact_candidates(&q, 100), Some(vec![0, 1, 2, 3, 4]));
    assert_eq!(
        index.exact_candidates(&index.prepare("LT-27"), 1),
        Some(vec![0])
    );
    assert_eq!(
        index.exact_candidates(&index.prepare("LT-70"), 0),
        Some(vec![])
    );
}

#[test]
fn survives_snapshot_hot_postings_and_append() {
    fn thread_safe<T: Send + Sync>() {}
    thread_safe::<LexicalIndex>();
    thread_safe::<LexicalQuery>();
    let mut index = LexicalIndex::new();
    for id in 0..12_000 {
        let text = if id == 2 {
            "project project".to_owned()
        } else {
            format!("project 会议 {id} 一般文档")
        };
        index.insert(id, &text);
    }
    let q = index.prepare("project");
    let before = index.search(&q, 10);
    assert_eq!(before[0].0, 2);
    let snapshot = bincode::serialize(&index).unwrap();
    let mut after: LexicalIndex = bincode::deserialize(&snapshot).unwrap();
    assert_eq!(after.search(&after.prepare("project"), 10), before);
    after.insert(12_000, "新计划 project deploy");
    assert_eq!(after.search(&after.prepare("部署"), 1)[0].0, 12_000);
    let rare = after.prepare("project 会议 113 一般文档");
    let hits = after.search(&rare, 10);
    assert_eq!(hits[0].0, 113);
    assert!(after.estimated_bytes() > snapshot.len() / 2);
}

#[test]
fn finite_scores_for_unusually_long_documents() {
    let text = "甲乙丙丁 123 foo bar 文档 ".repeat(2_000);
    let index = corpus(&[&text, "甲乙丙丁 123 文档", "", "bar"]);
    let q = index.prepare("文档 甲乙丙丁");
    let hits = index.search(&q, 4);
    assert_eq!(hits.len(), 2);
    assert!(hits.iter().all(|v| (0.0..=1.0).contains(&v.1)));
}
