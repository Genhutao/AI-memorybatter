// SPDX-License-Identifier: GPL-3.0-only
use memorybatter::{Database, GraphConfig, execute};
use std::io::{self, BufRead, Write};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut path = None;
    let mut dim = 0;
    let mut graph = GraphConfig::default();
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--db" => path = Some(args.next().ok_or("--db requires a directory")?),
            "--dim" => dim = args.next().ok_or("--dim requires an integer")?.parse()?,
            "--flat" => graph = GraphConfig::flat(),
            "--sq4" => graph = GraphConfig::sq4(),
            "--help" | "-h" => {
                println!(
                    "mb [--db DIRECTORY] [--dim DIMENSION] [--flat | --sq4]\nRead UTF-8 JSON requests from stdin, one per line. Without --db the database is in memory. --flat uses exhaustive search. --sq4 uses 4-bit shortlisting and f32 reranking."
                );
                return Ok(());
            }
            _ => return Err(format!("unexpected argument {arg}").into()),
        }
    }
    let db = match path {
        Some(dir) => Database::open_with_graph(dir, dim, graph)?,
        None => Database::in_memory_with_graph(dim, graph)?,
    };
    let mut out = io::BufWriter::new(io::stdout().lock());
    for input in io::stdin().lock().lines() {
        let line = input?;
        let line = line.trim_start_matches('\u{feff}').trim();
        if line.is_empty() {
            continue;
        }
        writeln!(out, "{}", execute(&db, line))?;
        out.flush()?;
    }
    Ok(())
}
