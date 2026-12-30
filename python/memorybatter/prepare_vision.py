"""Fetch and check the pinned Chinese CLIP weights used for local visual retrieval."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

from .encoder import valid_file
from .prepare_encoder import fetch
from .vision import MODEL, FILES, REVISION, TOWERS, vision_directory


def split_model(directory):
    """Optionally avoid evaluating both towers when only one output is requested."""
    if all(valid_file(directory / f"{key}.onnx", *meta) for key, meta in TOWERS.items()):
        return True
    try:
        import onnx
        from onnx.utils import Extractor
    except ImportError:
        return False
    original = directory / Path(FILES[1][0]).name
    if not valid_file(original, *FILES[1][1:]):
        raise ValueError("Invalid joint CLIP model")
    graph = onnx.load(original, load_external_data=False)
    for key, inputs in (("text", ["input_ids", "attention_mask"]), ("image", ["pixel_values"])):
        extracted = Extractor(graph).extract_model(inputs, [key + "_embeds"])
        with NamedTemporaryFile(dir=directory, suffix=".part", delete=False) as stream:
            tmp = Path(stream.name)
        try:
            onnx.save(extracted, tmp, format="protobuf")
            if not valid_file(tmp, *TOWERS[key]):
                # A different ONNX writer may produce different bytes. Keep the
                # verified original as the fallback, never trust unknown graphs.
                return False
            tmp.replace(directory / f"{key}.onnx")
        finally:
            tmp.unlink(missing_ok=True)
    return True


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path)
    parser.add_argument("--check", action="store_true", help="check local files without downloading")
    parser.add_argument("--no-split", action="store_true", help="skip optional fast text and vision subgraphs")
    args = parser.parse_args(argv)
    directory = vision_directory(args.dir)
    if not args.check:
        directory.mkdir(parents=True, exist_ok=True)
    valid = True
    for source, size, digest in FILES:
        path = directory / Path(source).name
        if not valid_file(path, size, digest):
            if args.check:
                print(f"Missing or invalid: {path}", file=sys.stderr)
                valid = False
                continue
            print(f"Downloading {source} ({size:,} bytes)", flush=True)
            fetch(path, source, size, digest, model=MODEL, revision=REVISION)
        print(f"OK {path}  SHA-256 {digest}")
    if not valid:
        return 1
    if not args.check and not args.no_split:
        split_model(directory)
    split = all(valid_file(directory / f"{key}.onnx", *meta) for key, meta in TOWERS.items())
    print("Using verified split text and image encoders." if split else
          "Using verified joint model. Install onnx and rerun setup to accelerate text queries.")
    return 0


def cli():
    try:
        return main()
    except (OSError, ValueError) as exc:
        raise SystemExit(f"Could not prepare vision model: {exc}") from exc


if __name__ == "__main__":
    raise SystemExit(cli())
