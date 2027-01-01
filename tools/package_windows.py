"""Build a local source + Windows native distribution from an explicit file allowlist."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import platform
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
DIST = ROOT / "dist"


def build_environment():
    """Keep dependency panic locations useful without embedding local usernames."""
    env = os.environ.copy()
    existing = env.get("CARGO_ENCODED_RUSTFLAGS")
    flags = existing.split("\x1f") if existing else env.get("RUSTFLAGS", "").split()
    cargo_home = Path(env.get("CARGO_HOME", Path.home() / ".cargo")).resolve()
    for source, label in ((Path.home(), "/home"), (cargo_home, "/cargo"), (ROOT, "/memorybatter")):
        flags.append(f"--remap-path-prefix={source}={label}")
    env["CARGO_ENCODED_RUSTFLAGS"] = "\x1f".join(flags)
    return env


def package():
    if sys.platform != "win32" or platform.machine().lower() not in ("amd64", "x86_64"):
        raise SystemExit("Build the Windows x64 bundle on a Windows x64 host.")
    DIST.mkdir(exist_ok=True)
    env = build_environment()
    subprocess.run(["cargo", "build", "--locked", "--release", "--bin", "mb", "--lib"],
                   cwd=ROOT, check=True, env=env)
    subprocess.run([sys.executable, "-m", "pip", "wheel", "--no-deps", "--no-build-isolation",
                    "--no-index", "-w", str(DIST), "."], cwd=ROOT, check=True, env=env)
    bundle = DIST / "MemoryBatter-Windows-x64.zip"
    members = ["Cargo.lock", "Cargo.toml", "LICENSE", "MANIFEST.in", "README.md", "pyproject.toml",
               "setup.py", ".cargo/config.toml", ".gitignore", ".gitattributes", "docs/THIRD_PARTY_NOTICES.txt"]
    for dirname, extensions in {
        "src": {".rs"}, "tests": {".rs"}, "python": {".py", ".txt"},
        "tools": {".py"}, "data": {".jsonl"}, "docs": {".md", ".json", ".jsonl"},
        "examples": {".py", ".rs", ".jsonl"}, "include": {".h"},
    }.items():
        members.extend(p.relative_to(ROOT).as_posix() for p in (ROOT / dirname).rglob("*")
                       if p.is_file() and p.suffix in extensions and
                       not any(part.endswith(".egg-info") or part.startswith(".") for part in p.relative_to(ROOT).parts))
    members += ["target/release/mb.exe", "target/release/memorybatter.dll"]
    with zipfile.ZipFile(bundle, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as output:
        for relative in sorted(members):
            output.write(ROOT / relative, f"MemoryBatter/{relative}")
    with zipfile.ZipFile(bundle) as check:
        assert check.testzip() is None
        assert len(check.namelist()) == len(set(members))
    wheels = sorted(DIST.glob("memorybatter-*.whl"), key=lambda p: p.stat().st_mtime)
    with zipfile.ZipFile(wheels[-1]) as check:
        assert "memorybatter/memorybatter.dll" in check.namelist()
        assert check.testzip() is None
    paths = [bundle, wheels[-1]]
    checksums = [f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}" for p in paths]
    (DIST / "SHA256SUMS.txt").write_text("\n".join(checksums) + "\n", encoding="ascii")
    print("\n".join(checksums))


if __name__ == "__main__":
    package()
