# Security Audit: Humanoid Robot Repo at 36ed5ca

Author: Victor Ibhafidon

Scope: read-only audit of the clone at main 36ed5ca. No repo files
were edited. Secret values are never printed here; file, line and
type only. Severity assumes the repo is public and the software may
one day drive hardware, so a simulation-only bug that would bypass
the safety gate on hardware is rated by its hardware impact.

## Coverage, so the audit is provable

- Files scanned with pattern search: 207 text files (.py, .yml,
  .yaml, .txt, .md, .sh, .example, Dockerfile), of which 148 are
  Python. Tracked files total 417.
- Pattern families used (21): eval/exec, pickle/marshal/shelve,
  torch.load, yaml.load, shell=True/os.system/subprocess, requests
  calls, verify=False, weak random, CORS/server frameworks, debug
  flags, SQL formatting, hardcoded secret assignment, getenv with
  literal default, bind 0.0.0.0, http:// URLs, auth terms, rate
  limiting terms, md5/sha1, np.load, file writes, input().
- Manual read: src/safety/mobility_gate.py, src/intent_router/router.py,
  src/hal/interfaces.py, src/hal/mock.py, configs, Dockerfile,
  docker-compose files, CI workflow, requirements files, .gitignore,
  .env.example (names only), and every pattern hit listed below.

## Findings

### Critical

None confirmed exploitable in the current simulation-only build.
Two high findings below would be critical on hardware.

### High

H1. Hardcoded third-party API keys as getenv defaults. Rotate now.
- src/engines/home_assistant/news_engine.py:92, NewsAPI key literal
  as the default value of os.getenv.
- src/engines/home_assistant/weather_engine.py:94, WeatherAPI key
  literal as getenv default. The backup OpenWeatherMap key on line
  95 correctly has no literal default.
- Evidence type: os.getenv("NAME", "<literal>") pattern. Values
  withheld.
- Fix, code now: default to empty, engine degrades to offline mode
  when unset, exactly as other engines already do. Rotate both
  keys at the providers, because they are in git history; removing
  the lines does not unpublish them. Decide separately whether to
  rewrite history, rotation is the control that matters.

H2. Safety gate is optional and off by default in the router.
- src/intent_router/router.py:94, safety_gate=None default, comment
  says default off so existing behaviour is unchanged.
- demo_home_assistant.py:211 constructs IntentRouter({}) with no gate.
- Any caller that forgets the gate gets ungated movement engines.
- Fix, code now: movement intents refuse unless a gate and state
  provider are attached (fail closed), or require an explicit
  allow_ungated_movement flag that logs a warning and is rejected
  when ROBOT_MODE is not simulation. Minimal behaviour change:
  non-movement intents unaffected.

H3. Untrusted entities can assert human approval, risk and confidence.
- src/intent_router/router.py:410-413 builds the proposal from the
  entities dict: confidence defaults to 0.95, risk_class defaults to
  "low", human_approved is bool(entities.get("human_approved")).
- Whoever or whatever fills entities (NLP, LLM, a future API caller,
  injected text that an extractor copies through) can set
  human_approved true and risk_class low and walk through the
  high-risk and chain-escalation rules in mobility_gate.py.
- Fix, code now: strip human_approved, risk_class and confidence
  from entities. Risk class comes from a gate-side policy table keyed
  by action type. Confidence comes from the perception pipeline, not
  the caller, and defaults low, not 0.95. Human approval arrives on a
  separate authenticated channel and is passed as a typed approval
  object with principal, scope and expiry.

H4. Router never consumes the permit; time-of-check to time-of-use gap.
- src/intent_router/router.py:415-427 evaluates the gate, then runs
  engines directly. verify_and_consume is never called on this path,
  so the permit is not bound to execution, state can change between
  decision and engine run, and nothing proves the engine that ran is
  the action that was approved.
- Fix, code now: pass the permit into the execution step and call
  gate.verify_and_consume immediately before each movement engine
  executes, re-checking latch state. SimulatedExecutor already shows
  the pattern.

H5. NaN sensor and state values silently pass gate checks.
- src/safety/mobility_gate.py sensor loop: confidence NaN is not
  less than min_sensor_confidence, so it passes. Same shape for
  battery_pct NaN (not below reserve), person_distance_m NaN (not
  inside safety radius), person_blocked_seconds and state fields
  generally. Proposal fields are checked for NaN, sensor and state
  fields mostly are not. A spoofed or buggy sensor publishing NaN
  reads as healthy.
- Fix, code now: one finite-check helper applied to every numeric
  sensor and state field; non-finite means STOP with a named reason.
  Also reject bool where a number is expected, since bool is an int
  subclass and True passes as speed 1.0.

H6. Deployment compose ships default credentials and exposed services.
- deployment/docker/docker-compose.yml:227, 243, 257, 291: MongoDB,
  Postgres, Redis and Grafana passwords fall back to known defaults
  (Redis default is the literal changeme) when env vars are unset.
- Same file publishes ports for orchestrator, services, MongoDB
  27017, Postgres 5432, Redis 6379, Prometheus 9090, Grafana 3000 on
  all interfaces, and the vision service runs privileged: true with
  a host /dev mount (lines 90-91).
- Fix, deployment now: use ${VAR:?required} so compose fails without
  secrets, bind published ports to 127.0.0.1, drop privileged and
  pass only the specific camera device, pin image tags instead of
  latest for Prometheus and Grafana.

### Medium

M1. torch.load without weights_only on a config-supplied path.
- src/agents/multimodal_fusion.py:336. A crafted checkpoint is pickle
  code execution. Path comes from config, so impact needs config or
  file write access, but model files are exactly what gets shared.
- Fix, code now: torch.load(..., weights_only=True), and verify a
  SHA-256 from a manifest before loading any model artifact.

M2. Shell command built from a file path.
- chat_with_robot.py:132, os.system with an f-string audio path.
  A path containing shell metacharacters executes commands. Local
  demo only, still the wrong pattern to copy.
- Fix, code now: subprocess.run(["afplay", path], check=False).

M3. Plain HTTP weather APIs with keys in query strings.
- src/engines/home_assistant/weather_engine.py:96-97, http:// base
  URLs, key sent as a query parameter at lines 182 and 270. Keys and
  location leak to any network observer and to proxy logs.
- Fix, code now: https:// endpoints. News engine already uses HTTPS.

M4. Requests without timeout in the Wit.ai upload script.
- scripts/training/wit_ai_upload_robot_intents.py:43 and 70, no
  timeout, so a hung connection hangs the script forever. Token is
  correctly read from the environment, line 157.
- Fix, code now: timeout=30 on both posts. Other requests calls
  (news, weather) already set timeouts and default TLS verification.

M5. No authentication, authorisation or rate limiting anywhere on
command paths.
- No server code exists yet (FastAPI and uvicorn appear only in
  requirements.txt and deployment/docker/Dockerfile.nlp_service:76,
  which binds 0.0.0.0:8001 and copies src/core and src/api paths
  that do not exist in the repo). The router itself has no principal,
  session is a caller-supplied string, session_memory grows without
  bound, and there is no rate limit on route_intent or gate evaluate.
- Fix, code now: add a principal and scope check at the router
  boundary, token-bucket rate limit per principal, cap session store
  size and intent history length. Do this before any HTTP API lands.
  Deployment: bind services to localhost or a private conduit, TLS
  and auth at the edge.

M6. Model artifacts have no integrity verification.
- models/nlp/intent_classifier.npz and
  models/vision/safety_scene_classifier.npz load via np.load with
  allow_pickle=False (training/nlp_intent/predict.py:32,
  training/cv_safety/predict.py:231), which is good, but nothing
  checks the file is the trained artifact. A swapped .npz changes
  intent or safety-scene behaviour silently. Current SHA-256 values
  are recorded in tests/test_security_hardening.py in this scratch
  folder.
- Fix, code now: models/MANIFEST.sha256 plus a verify step in
  health_check and at load time, fail closed on mismatch. Later,
  sign the manifest (see research doc section 10).

M7. Dependency risk: everything unpinned, two git dependencies.
- requirements.txt: 111 entries, 108 with >= lower bounds, 0 exact
  pins, detectron2 and clip installed from git HEAD with no commit
  pin. requirements-light.txt: 5 entries, all >=, no pins, no hashes.
  Duplicate pymongo entry at the end of requirements.txt.
- Fix, code now: pin requirements-light.txt exactly (it is the CI
  and Docker surface), add pip-audit to CI, Dependabot for pip and
  GitHub Actions, pin git deps to commits or move them behind an
  optional extra. Full stack pinning can follow with a lock file.

M8. Audit log chain is rewritable and unbounded.
- src/safety/mobility_gate.py AuditLog: SHA-256 hash chain with no
  key, so anyone with file write access can rewrite history and
  recompute the chain. verify_chain only checks in-memory entries,
  never reloads the file. Entries, permits and consumed-token sets
  grow without bound, a slow memory exhaustion path if evaluate is
  called in a loop by an attacker.
- Fix, code now: HMAC the chain with a key from the environment,
  verify from disk on startup, cap in-memory entries, expire and
  prune permits, rate limit evaluate (see M5).

M9. Gate trusts caller-supplied state and sensor identity.
- RobotState and SensorHealth are plain dataclasses; any in-process
  caller can fabricate a healthy state. Duplicate sensor names:
  by_name dict keeps the last, so a spoofed duplicate can shadow a
  failed real sensor. Chain risk can be evaded by rotating chain_id,
  and risk_class is self-declared (see H3).
- Fix, code now: reject duplicate sensor names, derive chain risk
  from action sequence per principal rather than caller chain_id
  alone. Deployment and hardware: authenticated sensor buses and
  SROS2 enclaves so state provenance is cryptographic, not asserted.

M10. Movement intent sets disagree between router and gate.
- Router MOVEMENT_INTENTS includes object_sort, object_clean,
  object_fold, object_cut and follow_to_location, which are not in
  gate KNOWN_ACTIONS, so with the gate on they always STOP, and with
  the gate off (H2) they execute ungated. object_cut in particular
  should never be a low-risk default.
- Fix, code now: one shared action registry with per-action risk
  class, used by both router and gate, with a test that the sets match.

### Low

L1. Path handling without containment. Config-supplied storage paths
(alarm, calendar, shopping list engines), image paths opened directly
(src/agents/multimodal_fusion.py:358, 374), TTS output path, audit log
path. No user-facing upload or download endpoint exists, so this is
defence in depth: resolve paths under an allowed root before open.
Code now, small helper.

L2. Weak randomness in non-security places. 65 random. hits, all in
data generation, simulation, placeholder embeddings and tests. No
security token uses random; the gate correctly uses secrets for
permit tokens. Info only: keep it that way, add a scan rule.

L3. Privacy in logs. ASR and TTS log transcript and text prefixes at
debug level (src/nlp/asr/recognizer.py:184, src/nlp/tts/synthesizer.py:197).
Fine for local development, wrong default for a home robot. Gate
behind a LOG_TRANSCRIPTS flag, default off. Deployment.

L4. Tracked binary and audio artifacts. 16 .wav files under
audio_output and a FAISS index are tracked in git. Possible voice
data in a public repo, plus repo bloat. Confirm the recordings are
synthetic, then gitignore audio_output and test_vector_store.
Code now.

L5. .gitignore gaps. .env and .env.local are ignored, good. Missing:
.env.* with an exception for .env.example, *.pem, *.key, keystore
directories for future SROS2 material, audio_output, logs already
covered, model manifest exceptions. Additions drafted in
docs/gitignore_additions.txt. Code now.

L6. CI has no security checks and unpinned actions. .github/workflows/ci.yml
uses actions/checkout@v4 and setup-python@v5 by tag, installs
unpinned light requirements, no secret scan, no dependency audit, no
permissions block. Fix, code now: permissions: contents: read, pin
actions by SHA when convenient, add security_scan.py and pip-audit
steps (snippet in docs/ci_security_snippet.yml). Note the scan will
fail until H1 and H6 are fixed, which is the point; land fixes first
or run it as a warning for one cycle.

L7. Dockerfile.nlp_service runs as root, installs the full unpinned
requirements, upgrades pip unpinned, and references missing paths.
The light root Dockerfile is the good example: slim base, non-root
user, healthcheck. Bring the NLP image to the same standard or mark
it clearly as a non-deployment sketch. Deployment.

L8. from_pretrained model downloads are unpinned.
src/agents/multimodal_fusion.py:307-319 and
src/nlp/intent/classifier.py:227 load Hugging Face models by name
with no revision pin, so upstream changes flow straight in. Pin
revision hashes. Code now. YOLO weights paths have the same issue
as M1.

L9. Input validation gaps outside the gate. route_intent accepts any
entities dict; float() conversions at router.py:409-410 raise on
malformed values instead of returning a clean refusal; intent and
target strings are unbounded. Add schema validation with length caps
at the router boundary. Code now.

### Info, checked with no findings

- eval and exec: no true hits. Two .eval() calls are PyTorch module
  mode switches (src/vision/depth/estimator.py:125, 142).
- pickle, marshal, shelve: no loads. np.load uses allow_pickle=False
  in both model predictors. Model cards state no pickle, accurate.
- yaml.load unsafe: none. yaml.safe_load used in both load sites.
- shell=True, subprocess: none. One os.system, see M2.
- SQL: no SQL anywhere, no string-formatted queries. MongoDB access
  uses the driver API with quote_plus-encoded credentials and
  tls=True (src/memory/mongodb_manager.py:169-180), credentials from
  environment with no literal default. Good pattern, copy it for H1.
- verify=False: none. TLS verification is on by default everywhere.
- CORS: no server, no CORS config. Debug mode: no debug=True.
- Weak hashes: no md5 or sha1. Gate uses SHA-256 and secrets.
- SSRF: no caller-controlled URL fetching found. Outbound hosts are
  hardcoded (news, weather, Wit.ai, Ollama localhost). Ollama host is
  configurable (src/nlp/llm/integrator.py:70), keep it localhost-only
  by validation if config ever becomes remote-controlled.
- Secrets in .env.example: placeholders only, no real values. The
  file should still gain the missing variable names (NEWS_API_KEY,
  WEATHER_API_KEY, MONGODB_USERNAME and friends) with empty values;
  drafted replacement in this scratch folder.
- Emergency stop handling: latch beats everything, human reset only,
  stop action always allowed, permit single-use with fingerprint and
  expiry. These are the right shapes; findings above are about the
  paths around the gate, not the gate rules themselves.

## Prompt injection path, end to end

Text or voice enters NLP, intent classification produces an intent
string and entities, the router normalises the intent, and movement
intents go to the gate if one is attached. Injection today cannot
invent a new action type, because the gate allowlists KNOWN_ACTIONS
and the router allowlists MOVEMENT_INTENTS. It can, however, ride a
legitimate movement intent while entities assert human_approved,
low risk and high confidence (H3), it can skip the gate entirely in
any ungated construction (H2), and the permit it earns is never
consumed (H4). Closing H2, H3 and H4 makes injected language
equivalent to an unauthenticated stranger asking politely: the gate
still decides on state, sensors and policy. Spoofed sensors are the
parallel path, covered by H5 and M9.

## Top fixes to apply now, in order

1. Rotate and remove the two hardcoded API keys (H1).
2. Fail closed when no gate is attached; strip approval, risk and
   confidence from entities; consume the permit at execution
   (H2, H3, H4).
3. Finite-value validation for sensor and state inputs (H5).
4. Compose secrets required, ports on localhost, no privileged
   vision service (H6).
5. weights_only torch.load, subprocess instead of os.system, HTTPS
   weather, Wit.ai timeouts (M1 to M4).
6. Model manifest checksums, pinned light requirements, Dependabot,
   CI security scan and pip-audit (M6, M7, L6).
7. Shared action registry, router input schema, rate limiting,
   bounded stores, HMAC audit chain (M5, M8, M10, L9).
