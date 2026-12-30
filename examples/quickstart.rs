use memorybatter::{Batch, Database, Filter, Memory, Near, Query};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let db = Database::in_memory(3)?;
    db.apply(Batch {
        upsert: vec![
            Memory {
                clues: vec!["小林".into(), "青鸟".into()],
                vector: Some(vec![1., 0., 0.]),
                ..Memory::new("m1", "小林把青鸟的上线日期改到周一。", 1735700400)
            },
            Memory {
                clues: vec!["青鸟".into()],
                vector: Some(vec![0.5, 0.5, 0.]),
                ..Memory::new("m2", "青鸟发布前还要验收。", 1735704000)
            },
        ],
        ..Default::default()
    })?;
    let result = db.search(Query {
        text: "上线日期".into(),
        vector: Some(vec![0.98, 0.02, 0.]),
        clues: vec!["小林".into()],
        filter: Filter {
            from: Some(1735689600),
            until: Some(1735776000),
            all_clues: vec!["青鸟".into()],
            ..Default::default()
        },
        near: Some(Near {
            at: 1735700300,
            half_life: 3600.,
        }),
        ..Default::default()
    })?;
    assert_eq!(result.hits[0].id, "m1");
    println!("{}", serde_json::to_string_pretty(&result)?);
    Ok(())
}
