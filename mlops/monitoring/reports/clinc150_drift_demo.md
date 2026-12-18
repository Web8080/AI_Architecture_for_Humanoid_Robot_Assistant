# Monitoring report: clinc150_drift_demo

Author: Victor Ibhafidon

Generated: 2026-12-18T11:09:26+00:00
Status: alert

- Reference window: CLINC150 in-scope held-out test, first 1000 utterances, real data (1000 samples)
- Current window: CLINC150 out-of-scope held-out test, 1000 utterances, real data, shifted distribution by design (1000 samples)
- PSI: 3.6474 (major)
- KS statistic: 0.7420
- Mean confidence: 0.8179 reference, 0.2495 current, drop 0.5684
- Latency p95: 0.049 ms reference, 0.045 ms current

Alerts:
- confidence drift major: PSI 3.6474
- mean confidence drop 0.5684 above 0.1

Drift demo on real held-out data. The out-of-scope window is a genuine distribution shift, so an alert is the correct monitoring outcome.
