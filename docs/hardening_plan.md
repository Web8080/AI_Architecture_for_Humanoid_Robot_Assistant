# Hardening Plan: Implementable in This Build

Author: Victor Ibhafidon

Prioritised. P0 items close audit highs. Everything here runs on the
light stack (numpy, opencv headless, scikit-learn, pytest, pymongo)
or the standard library. No hardware claims.

## P0, before any further demo or hardware step

1. Secrets. Remove literal API key defaults in news and weather
   engines, rotate the two exposed keys, adopt the drafted
   .env.example with empty values, add gitignore additions, run
   scripts/security_scan.py in CI so it cannot regress.
2. Gate mandatory. Movement intents refuse without gate plus state
   provider. Explicit simulation-only override flag, logged.
3. Authority separation. human_approved, risk_class and confidence
   removed from entities. Risk from a policy table keyed by action.
   Approval as a typed object: principal, scope, action fingerprint,
   expiry, issued by an authenticated channel. Voice alone never
   approves.
4. Permit consumed at execution. Router passes permit to the
   executor, verify_and_consume immediately before movement, latch
   re-checked there.
5. Finite validation. Every numeric sensor, state and proposal field
   checked with math.isfinite and type checks excluding bool.
   Duplicate sensor names rejected.
6. Compose lockdown. Required secret variables, localhost port
   bindings, no privileged container, specific device passthrough,
   pinned image tags.

## P1, this phase

7. Auth on command paths. Principal plus scope (observe, converse,
   propose, approve, reset) checked at the router boundary, even
   in-process, so a future API inherits it. Session ids issued by
   the system, not supplied by callers.
8. Rate limiting and bounds. Token bucket per principal for
   route_intent and gate evaluate, cap on sessions, intent history,
   audit entries in memory, permit store pruning on expiry.
9. Input validation. Schema for intent and entities: allowlisted
   keys, string length caps, numeric ranges, clean refusal instead
   of exceptions on malformed input.
10. Model integrity. models/MANIFEST.sha256, verified in
    health_check and before np.load, fail closed. torch.load with
    weights_only=True. Pin Hugging Face revisions.
11. Supply chain. Pin requirements-light.txt exactly, pip-audit in
    CI, Dependabot for pip and GitHub Actions, SBOM generation
    script producing CycloneDX-style JSON from requirements files,
    git dependencies pinned to commits or made optional.
12. Audit logging. HMAC-chained audit log, key from environment,
    verify from disk at startup, log approvals, resets, refusals
    and latch events with principal and reason. Transcript logging
    off by default.
13. Network exposure. Outbound host allowlist with HTTPS only,
    timeouts on every request, Ollama host validated as loopback
    unless explicitly configured otherwise, services bind localhost
    by default.
14. Shared action registry. One table of action type, movement or
    not, default risk class, required scope, used by router and
    gate, with a consistency test.

## P2, deployment and hardware preparation

15. Encrypted transport guidance. TLS 1.2 or better for every
    off-device conduit, mutual TLS between robot services when they
    leave one host, SROS2 enclaves with Enforce strategy when ROS 2
    lands, keys outside the repo with 0600 permissions and a
    rotation procedure.
16. Signed updates. Signed release manifest with monotonic version
    and expiry, anti-rollback check, update only while stationary,
    supervised, with a recovery image. TUF-shaped, simplified.
17. Fail-closed watchdog. If the gate process dies or state feed
    stalls, actuators stop. Software version now: state age checks
    already exist, add a heartbeat between gate and executor.
18. Incident response. SECURITY.md disclosure route, playbook:
    latch stop, preserve audit log, rotate keys, signed recovery.

## Tests that must exist

Drafted in tests/test_security_hardening.py in this scratch folder.
Passing today: permit replay, expiry, wrong action, forged permit,
latched stop, unknown action, person in path, stale and failed
sensors, model checksums, no pickle in model loading.
Marked xfail until P0 lands: ungated router movement, entities
asserting human approval, NaN sensor confidence, NaN battery,
duplicate sensor shadowing. Each xfail names the audit finding it
tracks, and strict xfail means the test suite goes red the moment
the fix lands and the marker is forgotten.
