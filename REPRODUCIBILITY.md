# Reproducibility

1. Install the pinned Python dependencies using [QUICKSTART.md](QUICKSTART.md).
2. Verify the source SHA-256 manifest with `python verify_integrity.py`.
3. Run the frozen native check. The historical command is `python working/verify_release.py`.
4. Run `python run.py --keep ../twm-orion-nc4-repro demo` to retain outputs and compare them against [archived results](research/TWM_ORION_NC4_CYCLE/results/PROMOTION_DECISION.json). The direct native demo command is `python working/ensemble_informative.py --seed 811 --suite high_amplitude`.

## Training or calibration

The accepted probability-mean ensemble uses existing NC3 checkpoints. The native guide documents the rejected residual training branch.

[original guide](research/TWM_ORION_NC4_CYCLE/README_START_HERE_RU.md) · [Original release guide](docs/REPRODUCTION.md) · [Release validation](validation/linux-cpu.md)
