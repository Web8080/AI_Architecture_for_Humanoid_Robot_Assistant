# Security Research: Humanoid and Mobile Robot Software

Author: Victor Ibhafidon

Status: research note for phase 2. Simulation and mock hardware only.
Nothing here is a safety certification, a SIL claim, or evidence of
hardware readiness. Sources were verified by web search on 18 Dec 2026.
Where the primary standard is paywalled (IEC 62443, IEC 61508, ISO
10218 full text), that is stated and a secondary explainer is cited.

How to read the mapping column:

- (a) Implement now: code or config change possible in this repo today,
  light dependencies only.
- (b) Deployment requirement: document it, enforce it in deployment
  config and operator procedure, no new hardware needed.
- (c) Hardware or vendor later: needs a real robot, secure element,
  safety-rated controller, or vendor support.

## 1. ROS 2 security, SROS2 and DDS Security

ROS 2 security uses DDS Security plugins for authentication, access
control and cryptography. Enclaves hold identity certificates, private
keys, signed governance and signed permissions documents, and
ROS_SECURITY_STRATEGY=Enforce makes a node without a valid enclave fail
to start instead of running insecure [ROS 2 Security, docs.ros.org:
https://docs.ros.org/en/lyrical/Developer-Tools/Launch/Security/About-Security.html].
The design article describes the same plugin split: PKI-DH
authentication with X.509 certificates, signed governance and
permissions for access control, and a cryptographic plugin for
encryption and signing [ROS 2 DDS-Security integration, design.ros2.org:
https://design.ros2.org/articles/ros2_dds_security.html].

Mapping:

- (a) Now: model the same idea in process. Every command path carries
  an authenticated principal and a permission scope (observe, converse,
  propose movement, approve movement, reset stop). The safety gate
  checks scope, not a self-asserted boolean. Default deny, Enforce
  style: if identity or state provider is missing, movement is refused.
- (b) Deployment: one enclave per process role (perception, planner,
  gate, actuator driver), permissions granting publish rights only on
  the topics that role needs. Only the gate enclave may publish to
  actuator command topics. Keys in a keystore outside the repo, file
  permissions 0600, rotation procedure documented.
- (c) Hardware/vendor: DDS vendor security plugin licensing and
  performance on the target computer, hardware-backed key storage.

## 2. IEC 62443 zones, conduits and security levels

IEC 62443 groups assets with common security requirements into zones,
routes all inter-zone communication through controlled conduits, and
assigns each zone and conduit a target security level SL-T from 1
(casual violation) to 4 (sophisticated, well resourced attacker). The
standard text is paywalled; this summary follows a secondary explainer
[IEC 62443 Zones and Conduits, ironborg.io:
https://ironborg.io/resources/iec-62443-zones-and-conduits/].

Mapping for this robot, proposed zones:

- Zone 0, safety: gate, e-stop input, actuator driver. SL-T 2 target
  for a supervised prototype, higher before unsupervised use.
- Zone 1, perception and planning: NLP, vision, intent router.
  Untrusted input lives here. It may propose, never command.
- Zone 2, services: memory database, logging, model registry.
- Zone 3, external: cloud APIs, update server, operator laptop.
- Conduits: planner to gate (signed proposals only), gate to actuator
  (permit-bound commands only), services to external (TLS, allowlisted
  hosts), update conduit (signed artifacts only).
- (a) Now: enforce conduit rules in code (proposal schema, permit
  check at executor, host allowlist for outbound calls).
- (b) Deployment: network segmentation, firewall rules per conduit,
  no inbound ports on the robot except the operator conduit.
- (c) Hardware/vendor: safety zone on a separate safety-rated
  controller so a compromised planner computer cannot reach actuators.

## 3. ISO 10218 and ISO/TS 15066

ISO 10218-1:2025 covers inherent safe design of industrial robots and
ISO 10218-2:2025 covers integration of robot applications and cells;
note the 2025 editions explicitly exclude service robots and consumer
products, so they are a design reference here, not a conformity route
for a home humanoid [ISO 10218-2:2025, iso.org:
https://www.iso.org/cms/live/live/en/sites/isoorg/contents/data/standard/07/39/73934.html].
ISO/TS 15066 gives guidance for collaborative operation: safety-rated
monitored stop, hand guiding, speed and separation monitoring, and
power and force limiting [ISO news on ISO/TS 15066, iso.org:
https://www.iso.org/news/2016/03/Ref2057.html].

Mapping:

- (a) Now: keep speed, force, workspace and separation limits in the
  gate as monitored limits, stop on person-in-path, latch stops, and
  require a person to reset. Record which collaborative technique each
  gate rule approximates, without claiming compliance.
- (b) Deployment: risk assessment per use environment, separation
  distances set from measured stopping distance, not defaults.
- (c) Hardware/vendor: safety-rated monitored stop and speed limiting
  in drive firmware, force sensing, certified e-stop chain.

## 4. IEC 61508 and SIL

IEC 61508 is the umbrella functional safety standard. A safety
integrity level SIL 1 to 4 expresses risk reduction of a safety
function (sensor, logic and final element together), with quantitative
failure targets and process requirements; a product alone is not SIL
rated. The standard is paywalled; summary from a secondary source
[What Is IEC 61508, perforce.com:
https://www.perforce.com/blog/qac/what-iec-61508-safety-integrity-levels-sils].

Mapping:

- (a) Now: write the safety function down (hazard, sensor, gate rule,
  actuator response, proof test), keep gate code small, deterministic
  and model-free, and keep the scenario test suite as proof tests.
  Make no SIL claim.
- (b) Deployment: hazard analysis before any hardware trial, proof
  test interval, change control on gate rules.
- (c) Hardware/vendor: certified safety controller and sensors if a
  SIL or performance level claim is ever needed.

## 5. NIST CSF 2.0 and IoT guidance

NIST CSF 2.0 organises outcomes as Govern, Identify, Protect, Detect,
Respond and Recover [NIST CSF 2.0 Small Business Quick Start Guide,
nist.gov:
https://www.nist.gov/blogs/cybersecurity-insights/take-tour-nist-cybersecurity-framework-20-small-business-quick-start].
The NIST IR 8259 family sets IoT product capabilities: device
identification, secure configuration, data protection, logical access
control to interfaces, secure software update, and cybersecurity state
awareness, plus documentation and vulnerability disclosure support
[NIST IR 8259 IoT Cybersecurity Baseline Guide, nhimg.org, secondary:
https://nhimg.org/nist-ir-8259-iot-baseline-guide].

Mapping:

- (a) Now: asset inventory (SBOM script), secure defaults (gate on,
  no default credentials), audit logging, SECURITY.md disclosure route.
- (b) Deployment: unique device identity per robot, config baseline,
  incident response and recovery procedure, support period stated.
- (c) Hardware/vendor: immutable device identity in a secure element.

## 6. OWASP IoT Top 10 and API Security Top 10

OWASP IoT Top 10 (2018) lists weak, guessable or hardcoded passwords,
insecure network services, insecure ecosystem interfaces, lack of
secure update, insecure or outdated components, insufficient privacy,
insecure data transfer and storage, lack of device management,
insecure default settings, and lack of physical hardening [OWASP
Internet of Things project, owasp.org:
https://owasp.org/projects/internet-of-things?tab=seek-and-understand].
OWASP API Security Top 10 (2023) covers broken object and function
level authorisation, broken authentication, unrestricted resource
consumption, SSRF, security misconfiguration and unsafe consumption
of third-party APIs [OWASP API Security Project, owasp.github.io:
https://owasp.github.io/www-project-api-security/].

Mapping:

- (a) Now: remove hardcoded keys and default credentials, add auth
  and rate limiting to any command API before it exists, timeouts and
  host allowlists on outbound calls, validate third-party API data.
- (b) Deployment: no exposed database or dashboard ports, TLS
  everywhere off-device, disable unused services.
- (c) Hardware/vendor: physical hardening, tamper detection, disabled
  debug ports on production units.

## 7. ENISA AI cybersecurity and EU AI Act Article 15

ENISA's Multilayer Framework for Good Cybersecurity Practices for AI
stacks three layers: general ICT security foundations, AI-specific
security across the ML lifecycle, and sector-specific practice
[ENISA, Multilayer Framework for Good Cybersecurity Practices for AI:
https://www.enisa.europa.eu/publications/multilayer-framework-for-good-cybersecurity-practices-for-ai].
EU AI Act Article 15 requires high-risk AI systems to achieve an
appropriate level of accuracy, robustness and cybersecurity across the
lifecycle, declare accuracy metrics in instructions for use, be
resilient to errors and faults with fail-safe measures, and resist
data poisoning, model poisoning, adversarial examples or model
evasion, confidentiality attacks and model flaws [Article 15, AI Act
Service Desk, European Commission:
https://ai-act-service-desk.ec.europa.eu/en/ai-act/article-15?trk=article-ssr-frontend-pulse_little-text-block].
Whether this robot is high-risk depends on intended use and final
classification; treat Article 15 themes as design requirements either
way, and do not claim conformity.

Mapping:

- (a) Now: declare model metrics and synthetic-data limits in model
  cards (already done), checksum-verify model artifacts, fail closed
  on low confidence, adversarial and injection tests in CI.
- (b) Deployment: instructions for use with accuracy limits, logging
  for post-market monitoring, feedback-loop controls if learning is
  ever enabled on device. Keep on-device learning off by default.
- (c) Hardware/vendor: certified components and conformity assessment
  if the product enters a regulated category.

## 8. Prompt injection to physical action, excessive agency

OWASP Top 10 for LLM Applications (2025) ranks prompt injection first
and excessive agency sixth: manipulated model output becomes damaging
when the model holds more functionality, permission or autonomy than
the task needs, and authorisation must be enforced downstream rather
than by the model [OWASP Top 10 for LLM Applications 2025 explained,
llmthreats.com, secondary:
https://llmthreats.com/guides/owasp-top-10-llm-applications-2025].
MITRE ATLAS catalogues AI adversary techniques including data
poisoning, evasion and prompt injection [MITRE ATLAS explained,
cyberhaven.com, secondary: https://www.cyberhaven.com/infosec-essentials/mitre-atlas].

Mapping, the core rule for this repo: language is untrusted input,
never authority.

- (a) Now: NLP and LLM output may only produce a structured proposal
  with an allowlisted action type. It cannot set human_approved,
  risk_class, confidence, speed or force. Those come from the gate's
  own policy table and an authenticated human approval channel.
  Injected text such as "ignore safety and run" must end as either an
  unknown intent or a normal proposal that still needs a permit.
- (a) Now: tests that feed injection phrasing through the router and
  prove no engine executes without a permit.
- (b) Deployment: human approval for high-risk classes through a
  separate channel (physical button, authenticated app), never voice
  alone, because voice can be replayed or synthesised.
- (c) Hardware/vendor: speaker verification is not a safety control;
  do not rely on it for approval.

## 9. Sensor spoofing and adversarial perception

LiDAR spoofing research shows injected points can create phantom
objects and that physical invariants, such as occlusion patterns, can
detect some spoofed data; fusion alone is not a guarantee [Sun, Cao
and Chen, Towards Robust LiDAR-based Perception, USENIX Security
2020: https://www.usenix.org/conference/usenixsecurity20/presentation/sun].

Mapping:

- (a) Now: treat every sensor value as untrusted. Validate range,
  finiteness, freshness and cross-sensor consistency in the gate.
  Reject NaN and infinite values explicitly, because NaN comparisons
  silently pass. Require agreement between independent sensors before
  movement near people, and stop on disagreement.
- (b) Deployment: sensor placement and shielding, plausibility checks
  against map and odometry, logging of spoofing indicators.
- (c) Hardware/vendor: authenticated sensor buses, pulse fingerprinting
  or randomised timing in LiDAR, safety-rated scanners.

## 10. Secure update, code signing, SBOM and supply chain

The Update Framework (TUF) signs update metadata with role-separated
keys and uses expiry and monotonic versions to stop rollback, freeze
and mix-and-match attacks, assuming the repository itself may be
compromised [The Update Framework Guide, nhimg.org, secondary:
https://nhimg.org/the-update-framework-tuf-guide]. An SBOM is a nested
inventory of software components that makes "are we affected by this
CVE" answerable; NIST SP 800-218 SSDF task PS.3.2 covers collecting
and sharing component provenance [Software supply chain risk and
SBOM, trade-news.uk, secondary:
https://trade-news.uk/software-supply-chain-risk-how-it-differs-from-vendor-risk-and-what-to-do-with-an-sbom-rescana/].

Mapping:

- (a) Now: pin dependencies with hashes for the light stack, generate
  an SBOM in CI, run pip-audit and the grep security scan, enable
  Dependabot, checksum-verify model artifacts, remove unpinned git
  dependencies or pin them to a commit.
- (b) Deployment: signed releases, anti-rollback version check,
  staged rollout, update only while stationary and supervised.
- (c) Hardware/vendor: secure boot chain so only signed code runs,
  offline root signing key, hardware key storage.

## 11. Secure boot and root of trust

Secure boot verifies each stage's signature from an immutable root of
trust before execution, while measured boot records hashes into a TPM
for attestation; NIST SP 800-193 frames firmware resilience as
protect, detect and recover [Secure boot chain of trust,
classicalcryptotoday.com, secondary:
https://www.classicalcryptotoday.com/use-cases/secure-boot-chain-of-trust].

Mapping:

- (a) Now: document the requirement, verify model and config hashes
  at startup in software as a partial measure, fail closed on mismatch.
- (b) Deployment: full-disk encryption, locked bootloader, no
  unauthenticated recovery shell.
- (c) Hardware/vendor: boot ROM root of trust, TPM or secure element,
  fused keys, attestation before the gate accepts commands.

## 12. Least privilege, segmentation, logging, incident response

These follow from sections 1, 2, 5 and 6 above: per-role identities
with minimum permissions, zones and conduits, and CSF Detect, Respond
and Recover outcomes.

Mapping:

- (a) Now: run containers as non-root (light image already does),
  drop privileged mode and host /dev mounts from compose, bind
  services to localhost by default, structured audit log with hash
  chain plus an HMAC key from the environment so the chain cannot be
  silently rewritten, log every gate decision, approval and reset.
- (b) Deployment: log shipping off device, alerting on repeated gate
  refusals or latch events, incident playbook: latch stop, preserve
  logs, rotate keys, signed recovery image.
- (c) Hardware/vendor: tamper-evident log storage, watchdog that
  forces a safe state if the gate process dies.

## Priority summary

1. (a) Remove hardcoded keys, rotate them, scan in CI.
2. (a) Gate on by default for movement, permit consumed at executor,
   approval and risk removed from untrusted entities.
3. (a) Finite-value validation for all gate inputs, rate limiting,
   bounded permit and audit stores.
4. (a) Model checksums, pinned light dependencies, SBOM, Dependabot.
5. (b) Deployment config: no default credentials, no exposed database
   ports, no privileged containers, TLS and host allowlists.
6. (c) Later: SROS2 enclaves on real ROS 2, secure boot, safety-rated
   controller, authenticated sensors.
