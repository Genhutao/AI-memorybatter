"""Collect third-party notices from the installed Windows Rust build inputs."""
from collections import defaultdict
from pathlib import Path
import os
import subprocess


ROOT = Path(__file__).resolve().parents[1]


def collect():
    command = ["cargo", "tree", "--locked", "--offline", "--edges", "normal", "--prefix", "none",
               "--no-dedupe", "--target", "x86_64-pc-windows-msvc", "--format", "{p}"]
    deps = sorted(set(subprocess.check_output(command, cwd=ROOT, encoding="utf-8").splitlines()))
    registry = Path(os.environ.get("CARGO_HOME", Path.home() / ".cargo")) / "registry" / "src"
    notices = defaultdict(list)
    for row in deps:
        name, version, *_ = row.split()
        if name == "memorybatter":
            continue
        directory = next(registry.glob(f"*/{name}-{version[1:]}"))
        files = {p.name.lower(): p for p in directory.iterdir() if p.is_file()}
        names = ["license.md"] if name == "bincode" else ["license-mit", "license-mit.md"]
        matches = [files[n] for n in names if n in files]
        if not matches:
            raise ValueError(f"Check third-party notices manually for {name}")
        if "license-unicode" in files:
            matches.append(files["license-unicode"])
        for match in matches:
            notices[match.read_text(encoding="utf-8").strip()].append(f"{name} {version}")
    rust = Path(subprocess.check_output(["rustc", "--print", "sysroot"], encoding="utf-8").strip())
    mit = rust / "share" / "doc" / "rust" / "licenses" / "MIT.txt"
    notices[mit.read_text(encoding="utf-8").strip()].append("Rust standard library")
    output = ["MemoryBatter Windows x64 native distribution", "Third-party component notices",
              "", "These notices apply to the third-party components named in each section.",
              "Optional Python packages and models are installed separately.", ""]
    for terms, packages in notices.items():
        output.extend(["=" * 72, ", ".join(packages), "", terms, ""])
    path = ROOT / "docs" / "THIRD_PARTY_NOTICES.txt"
    lines = "\n".join(line.rstrip() for line in "\n".join(output).splitlines())
    path.write_text(lines.rstrip() + "\n", encoding="utf-8", newline="\n")
    print(f"Collected {len(deps)-1} packages and Rust standard library notices")


if __name__ == "__main__":
    collect()
