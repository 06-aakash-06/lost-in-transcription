#!/usr/bin/env python3
"""Check the handoff files against their local SHA-256 manifest."""
import hashlib
import json
from pathlib import Path


def main():
    root = Path(__file__).resolve().parent
    manifest = json.loads((root / "HANDOFF_MANIFEST.json").read_text(encoding="utf-8"))
    for name, info in manifest["files"].items():
        if Path(name).name != name or name in (".", ".."):
            raise SystemExit("Unsafe manifest path")
        path = root / name
        if path.is_symlink() or not path.is_file():
            raise SystemExit("Missing or unsafe handoff file")
        content = path.read_bytes()
        if len(content) != info["bytes"] or hashlib.sha256(content).hexdigest() != info["sha256"]:
            raise SystemExit("Handoff file hash or size mismatch")
    print(f"Verified {len(manifest['files'])} handoff files")


if __name__ == "__main__":
    main()
