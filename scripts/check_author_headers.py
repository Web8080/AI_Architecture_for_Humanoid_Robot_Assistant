"""
Title: Check Author Headers
Author: Victor Ibhafidon

Verify every Python file in the repository starts with a title and
author header. Exits non-zero and lists offenders when any file is
missing either line in its first 800 characters.
"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main() -> int:
    missing = []
    total = 0
    for dirpath, dirs, files in os.walk(ROOT):
        dirs[:] = [d for d in dirs if d not in (".git", "__pycache__", "venv")]
        for name in sorted(files):
            if not name.endswith(".py"):
                continue
            total += 1
            path = os.path.join(dirpath, name)
            with open(path, encoding="utf-8", errors="replace") as handle:
                head = handle.read(800)
            if "Title:" not in head or "Author: Victor Ibhafidon" not in head:
                missing.append(os.path.relpath(path, ROOT))
    print(f"{total} Python files checked, {total - len(missing)} with title and author header")
    for path in missing:
        print(f"MISSING HEADER: {path}")
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
