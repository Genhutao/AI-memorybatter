"""Prepare the optional encoder directly from a source checkout."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from memorybatter.prepare_encoder import cli  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(cli())
