"""
Title: Security Scan
Author: Victor Ibhafidon

Grep-based security scan, standard library only. Fails CI on
hardcoded secrets and dangerous patterns. Findings print file, line
and rule only, never the matched secret value.

Usage: python scripts/security_scan.py [root]
Exit code 0 means clean, 1 means findings, 2 means bad usage.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import List, Tuple

SKIP_DIRS = {".git", "__pycache__", ".pytest_cache", "venv", ".venv",
             "node_modules"}
SCAN_SUFFIXES = {".py", ".yml", ".yaml", ".txt", ".md", ".sh",
                 ".example", ".toml", ".cfg", ".ini"}
# Files that legitimately contain the patterns as data.
SKIP_FILES = {"scripts/security_scan.py",
              "tests/test_security_hardening.py"}

# rule name, compiled pattern, applies to suffixes or None for all
RULES: List[Tuple[str, re.Pattern, object]] = [
    ("hardcoded-secret-default",
     re.compile(r'os\.getenv\(\s*["\'][A-Z_]*(KEY|SECRET|TOKEN|'
                r'PASSWORD)["\']\s*,\s*["\'][^"\']{8,}["\']'),
     {".py"}),
    ("hardcoded-secret-assignment",
     re.compile(r'(?i)\b(api[_-]?key|secret|password|access_token)'
                r'\s*=\s*["\'][A-Za-z0-9_\-]{16,}["\']'),
     {".py"}),
    ("default-credential-fallback",
     re.compile(r'\$\{[A-Z_]*(PASSWORD|SECRET)[^}]*:-[^}]+\}'),
     {".yml", ".yaml"}),
    ("shell-command",
     re.compile(r'\bos\.system\s*\(|\bos\.popen\s*\(|shell\s*=\s*True'),
     {".py"}),
    ("unsafe-deserialisation",
     re.compile(r'\bpickle\.loads?\s*\(|\bmarshal\.loads?\s*\(|'
                r'\bshelve\.open\s*\('),
     {".py"}),
    ("torch-load-unsafe",
     re.compile(r'torch\.load\((?![^)]*weights_only\s*=\s*True)'),
     {".py"}),
    ("yaml-unsafe-load",
     re.compile(r'yaml\.(load|unsafe_load)\s*\('),
     {".py"}),
    ("eval-exec",
     re.compile(r'(?<![\w.])eval\s*\(|(?<![\w.])exec\s*\('),
     {".py"}),
    ("tls-verify-off",
     re.compile(r'verify\s*=\s*False'),
     {".py"}),
    ("http-api-url",
     re.compile(r'["\']http://(?!localhost|127\.0\.0\.1)'),
     {".py"}),
    ("privileged-container",
     re.compile(r'privileged\s*:\s*true'),
     {".yml", ".yaml"}),
    ("unpinned-git-dependency",
     re.compile(r'@\s*git\+https://\S+(?<!@[0-9a-f]{40})$'),
     {".txt"}),
]


def iter_files(root: Path):
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        if any(part in SKIP_DIRS for part in path.parts):
            continue
        rel = path.relative_to(root).as_posix()
        if rel in SKIP_FILES:
            continue
        if path.suffix in SCAN_SUFFIXES or path.name.startswith(
                "Dockerfile"):
            yield path, rel


def scan(root: Path) -> List[str]:
    findings = []
    for path, rel in iter_files(root):
        try:
            lines = path.read_text(encoding="utf-8",
                                   errors="ignore").splitlines()
        except OSError:
            continue
        for number, line in enumerate(lines, 1):
            if "security-scan: allow" in line:
                continue
            for rule, pattern, suffixes in RULES:
                if suffixes is not None and path.suffix not in suffixes:
                    continue
                if pattern.search(line):
                    findings.append(f"{rel}:{number}: {rule}")
            # requests call with no timeout on the same line
            if path.suffix == ".py" and re.search(
                    r'requests\.(get|post|put|delete|patch)\s*\(', line) \
                    and "timeout" not in line:
                findings.append(f"{rel}:{number}: requests-no-timeout")
    return findings


def main(argv: List[str]) -> int:
    root = Path(argv[1]) if len(argv) > 1 else Path(".")
    if not root.is_dir():
        print(f"not a directory: {root}", file=sys.stderr)
        return 2
    findings = scan(root.resolve())
    for finding in findings:
        print(finding)
    if findings:
        print(f"security_scan: {len(findings)} finding(s)")
        return 1
    print("security_scan: clean")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
