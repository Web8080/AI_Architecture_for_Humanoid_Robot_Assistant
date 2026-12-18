"""
Title: Real Data NLP Intent Package
Author: Victor Ibhafidon

Intent classification and out-of-scope rejection trained on the
real, crowdsourced CLINC150 dataset (Larson et al., 2019), kept
fully separate from the synthetic template based model in
training/nlp_intent/. This package does not handle the robot
safety intents emergency_stop, danger_alert or check_safety.
Those stay on the existing deterministic router and safety path.
"""
