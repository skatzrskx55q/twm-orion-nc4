# Model card — ORION NC4 — Structured Reliability Baseline

## Intended use
Controlled synthetic world-dynamics research, reproduction, ablation and extensions. Not validated for real-world forecasts, production automation, robotics, financial or safety decisions.

## Design
Ensemble of three frozen NC3 checkpoints averaging normalized probabilities over 16 candidate masks.

## Evaluation
New informative high-amplitude H90 87/96 vs 59/96 NC3; new EXAM 83/96 vs 73/96; typed recombination 43/96 vs 37/96.

## Known limitations
Six-entity typed worlds; no novel causal primitives; accepted ensemble itself does not train new weights.

## Data and weights
Frozen NC3 checkpoint ensemble. Experimental residual checkpoints are kept in the archive.

The original protocols define split, features and seeds. See the [release validation](../validation/linux-cpu.md).

## Technical entry points
[working/ensemble_dev.py](../research/TWM_ORION_NC4_CYCLE/working/ensemble_dev.py) | [working/ensemble_informative.py](../research/TWM_ORION_NC4_CYCLE/working/ensemble_informative.py) | [results/PROMOTION_DECISION.json](../research/TWM_ORION_NC4_CYCLE/results/PROMOTION_DECISION.json) | [docs/](../research/TWM_ORION_NC4_CYCLE/docs/) | [upstream_F22_F23_RESEARCH_CYCLE_2026-11-05.zip](../research/TWM_ORION_NC4_CYCLE/upstream_F22_F23_RESEARCH_CYCLE_2026-11-05.zip)

## Evidence status
Historical status: Accepted historical structured baseline. Fresh selected check: PASS. See `../validation/current_check.log`. Only the documented research environment is evaluated; there is no warranty of generalization.
