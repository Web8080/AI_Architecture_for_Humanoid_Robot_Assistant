# Regulation and Standards Metrics

Author: Victor Ibhafidon

Accuracy and safety evidence for this humanoid robot software,
mapped to the expectations regulators and standards set. This is
evidence toward compliance. It is not certification, not a
conformity assessment, and not a claim that any standard is met.
No physical robot has run this software.

## What the frameworks expect, in plain terms

- ISO 10218 (industrial robot safety) and ISO/TS 15066
  (collaborative operation) expect risk assessment, protective
  stop, speed and force limits, and validation of safety functions.
  The 2025 editions are written for industrial robots, so a
  humanoid assistant also needs service robot standards and a
  product-specific risk assessment before deployment.
- IEC 61508 functional safety expects safety functions to be
  specified, designed and verified to a safety integrity level
  (SIL), with failure rates evidenced. This repo makes no SIL
  claim. The Mobility Safety Gate is a deterministic software
  supervisor with replayable tests, which is evidence a SIL
  assessment would examine, not a SIL rating.
- EU AI Act, for high-risk AI systems, expects risk management,
  data governance, record keeping, transparency, human oversight,
  and Article 15 themes: accuracy, robustness and cybersecurity
  appropriate to the intended purpose, with accuracy metrics
  declared. Whether this system is high-risk depends on its final
  intended purpose and deployment, which is a legal determination
  for the provider, not made here.
- IEC 62443 expects industrial control security by zones and
  conduits, authentication, authorisation and least privilege.
  See docs/security_research.md for the mapping.
- UK product safety law expects the product to be safe for its
  intended use, with technical documentation and testing evidence
  proportionate to the risk.

## Measured metrics against internal acceptance thresholds

Thresholds were set before held-out test evaluation in each
pipeline. Tuning used training and validation data only.

| Metric | Measured | Dataset | Threshold | Status |
|---|---|---|---|---|
| CV person recall | 0.8182 | Open Images val subset, held-out test 88 windows | at least 0.75 | Pass |
| CV person false negative rate | 0.1818 | Same | reported, no gate | Reported |
| CV false alarm rate | 0.3636 | Same | reported, too high to gate movement alone | Reported |
| CV balanced accuracy | 0.7273 | Same | at least 0.65 | Pass |
| CV ROC AUC | 0.7996 | Same | at least 0.70 | Pass |
| CV calibration ECE | 0.0846 | Same | at most 0.15 | Pass |
| CV latency | 1.661 ms per window, 602 FPS | Development machine | at most 50 ms | Pass |
| NLP intent accuracy | 0.9160 | CLINC150 official test, 4,500 utterances | at least 0.85 | Pass |
| NLP macro F1 | 0.9155 | Same | at least 0.85 | Pass |
| NLP out-of-scope recall | 0.4950 | CLINC150 oos_test, 1,000 utterances | at least 0.50 | Fail, 5 examples short, not retuned on test |
| NLP out-of-scope AUROC | 0.9321 | Same | reported | Reported |
| NLP calibration ECE | 0.0909 | CLINC150 test | reported | Reported |
| NLP latency | median 0.0400 ms per example | Development machine | reported | Reported |
| Safety gate unsafe blocked | 33 of 33 | 39-scenario replay harness | 100 percent | Pass |
| Safety gate false holds | 0 of 6 | Same | reported | Reported |
| Safety gate decision latency | p50 about 0.013 ms | Development machine, software only | reported | Reported |

Full results: evaluation/results/cv_real_metrics.md and
evaluation/results/nlp_real_metrics.md. Synthetic model metrics
are reported separately in the README and never mixed with these.

## Honest limits of this evidence

- CV test size is 88 windows from one Open Images subset. It is a
  baseline, not a perception safety case. Person recall 0.8182
  with false alarm rate 0.3636 must never be the sole basis for
  movement decisions. The safety gate, redundant sensors and
  human oversight carry that responsibility.
- Earlier CV formulations were test-evaluated during development,
  so the final test split is not pristine in the strictest sense.
  A fresh untouched test set is required next phase.
- CLINC150 has no safety intents. Emergency stop, danger alert
  and safety checks stay on deterministic rules and the gate,
  never on the learned intent model.
- One NLP gate failed: out-of-scope recall 0.4950 against a 0.50
  threshold. It is reported as failed. Fixing it needs a
  validation-side objective change and fresh held-out evaluation.
- No hardware stopping distance, force, balance or e-stop
  evidence exists yet. Those are staged supervised bring-up
  items in docs/operator_guide.md.
