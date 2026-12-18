# Security Policy

Author: Victor Ibhafidon

## Scope

This is a simulation and mock-hardware research project. It is not
certified for use on a physical robot. Security reports about the
software are welcome, especially anything that could bypass the
Mobility Safety Gate in src/safety, leak credentials, or execute
untrusted model or data files.

## Reporting

Please report vulnerabilities privately through GitHub Security
Advisories on this repository (Security tab, Report a vulnerability).
Do not open a public issue for a credential leak or a gate bypass.
Include the file and line, a minimal reproduction against the
simulation stack, and the impact you believe it has.

Expect an acknowledgement within 7 days. Fixes for gate bypasses and
credential leaks take priority over feature work.

## Rules for contributors

- No secrets in code, config, tests or docs. Read them from the
  environment, default to empty, degrade gracefully when unset.
  .env.example lists names with empty values only.
- Language model and NLP output is untrusted input. It may propose
  an allowlisted action, it may never approve one, set its risk
  class, or bypass the safety gate.
- Movement requires a gate permit, consumed at execution. No new
  movement path may skip the gate.
- Model artifacts are verified against models/MANIFEST.sha256
  before loading. No pickle-based model loading.
- Dependencies for the light stack are pinned. Run
  python scripts/security_scan.py before pushing.
