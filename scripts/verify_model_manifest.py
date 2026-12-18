"""
Title: Verify Model Manifest
Author: Victor Ibhafidon

Verifies every model artifact in models/MANIFEST.sha256 against its
recorded SHA256 checksum. Fails closed: any missing file, missing
manifest entry or checksum mismatch exits non-zero. Run in CI and
before deployment so a tampered or corrupted model never loads.
"""

import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "models" / "MANIFEST.sha256"


def verify(manifest_path: Path = MANIFEST) -> list:
    problems = []
    if not manifest_path.exists():
        return [f"manifest missing: {manifest_path}"]
    entries = {}
    for line in manifest_path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        digest, _, rel = line.partition("  ")
        entries[rel.strip()] = digest.strip()
    if not entries:
        problems.append("manifest has no entries")
    for rel, expected in sorted(entries.items()):
        path = ROOT / rel
        if not path.exists():
            problems.append(f"missing artifact: {rel}")
            continue
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != expected:
            problems.append(f"checksum mismatch: {rel}")
    for artifact in sorted((ROOT / "models").rglob("*.npz")):
        rel = str(artifact.relative_to(ROOT))
        if rel not in entries:
            problems.append(f"artifact not in manifest: {rel}")
    return problems


def main() -> int:
    problems = verify()
    if problems:
        for problem in problems:
            print(f"FAIL {problem}")
        return 1
    print("model manifest verified")
    return 0


if __name__ == "__main__":
    sys.exit(main())
