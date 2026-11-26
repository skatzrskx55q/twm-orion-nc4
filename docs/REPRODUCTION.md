# Reproduction guide

1. Follow installation in [README](../README.md). CPU only was tested in the release preparation environment.
2. `python verify_integrity.py` checks the byte-level hashes of distributed source artifacts without ML dependencies.
3. `python run.py check` invokes: `python working/verify_release.py` in `research/TWM_ORION_NC4_CYCLE`. Exit code is propagated, including failures.
4. `python run.py --keep ../experiment demo` invokes: `python working/ensemble_informative.py --seed 811 --suite high_amplitude`. The copied data and output remain in `../experiment`. Consult original README before long runs.
5. Training / extended experiment: `No retraining for accepted prob_mean ensemble. Rejected residual training: see original README / Ансамбль не переобучается; отклонённые residual — в исходном README.`. Execute in a separate copied tree, preserve originals, and read the historical protocol and unlock rules. Do not tune using the released EXAM labels. Bash commands may require Linux/WSL.

## Metric definitions
New informative high-amplitude H90 87/96 vs 59/96 NC3; new EXAM 83/96 vs 73/96; typed recombination 43/96 vs 37/96. Interpret H90/H16 and exact final state versus full trajectory using the native protocol, not as a shared benchmark. NLL is lower-is-better. Read the original source reports for the denominators and negative controls.

## Fresh preparation check
`PASS`. Raw log is in `../validation/current_check.log`. The current check is not full end-to-end retraining, and `demo` is a documented native entry point, not necessarily newly executed in full during preparation.
