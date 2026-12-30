"""Fetch or verify the exact optional BGE artifacts. Requires only stdlib."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
from urllib.request import Request, urlopen

from .encoder import FILES, REVISION, model_directory, valid_file


def fetch(path: Path, source: str, size: int, digest: str, *,
          model="Xenova/bge-small-zh-v1.5", revision=REVISION) -> None:
    url = f"https://huggingface.co/{model}/resolve/{revision}/{source}"
    download_verified(path, url, size, digest)


def download_verified(path: Path, url: str, size: int, digest: str) -> None:
    source = path.name
    request = Request(url, headers={"User-Agent": "MemoryBatter-Encoder-Setup/1"})
    # Never replace an existing file with a partial or unverified download.
    with NamedTemporaryFile(dir=path.parent, delete=False, suffix=".part") as stream:
        temporary = Path(stream.name)
    try:
        with urlopen(request, timeout=60) as response, temporary.open("wb") as stream:
            while block := response.read(1 << 20):
                if stream.tell() + len(block) > size:
                    raise OSError(f"Download larger than expected for {source}")
                stream.write(block)
        if not valid_file(temporary, size, digest):
            raise OSError(f"Size or SHA-256 did not match for {source}")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, help="Directory containing both model files")
    parser.add_argument("--check", action="store_true", help="Verify locally without network access")
    args = parser.parse_args()
    directory = model_directory(args.dir)
    if not args.check:
        directory.mkdir(parents=True, exist_ok=True)
    failed = False
    for source, size, digest in FILES:
        path = directory / Path(source).name
        if not valid_file(path, size, digest):
            if args.check:
                print(f"Missing or invalid: {path}", file=sys.stderr)
                failed = True
                continue
            print(f"Downloading {source} ({size:,} bytes)", flush=True)
            fetch(path, source, size, digest)
        print(f"OK {path}  SHA-256 {digest}")
    return int(failed)


def cli() -> int:
    try:
        return main()
    except OSError as error:
        raise SystemExit(f"Could not prepare encoder: {error}") from error


if __name__ == "__main__":
    raise SystemExit(cli())
