"""Prepare the optional local speech model. No inference at download time."""
from __future__ import annotations

from pathlib import Path
import argparse
import sys

from .encoder import valid_file
from .prepare_encoder import download_verified
from .speech import MODELS, speech_directory


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path)
    parser.add_argument("--model", choices=sorted(MODELS), default="base")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    path = speech_directory(args.dir) / (args.model + ".pt")
    size, digest = MODELS[args.model]
    if not valid_file(path, size, digest):
        if args.check:
            print(f"Missing or invalid: {path}", file=sys.stderr)
            return 1
        path.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://openaipublic.azureedge.net/main/whisper/models/{digest}/{path.name}"
        download_verified(path, url, size, digest)
    print(f"OK {path}  SHA-256 {digest}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except OSError as exc:
        raise SystemExit(f"Could not prepare speech model: {exc}") from exc
