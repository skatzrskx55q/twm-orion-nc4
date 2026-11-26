# ORION NC4 — Structured Reliability Baseline

[Русский](README_RU.md) · [Model card](MODEL_CARD.md) · [Releases](https://github.com/skatzrskx55q/twm-orion-nc4/releases/tag/v0.1.0-research)

> Research prerelease · 0.1.0-research · **Accepted historical structured baseline**

## Overview

Ensemble of three frozen NC3 checkpoints averaging normalized probabilities over 16 candidate masks.

This release studies action-conditioned transitions in structured synthetic worlds. It predicts changes to the represented world state from the evidence specified by the native protocol. It can be used for controlled ablations and replication of transition or rollout experiments.

## Architecture

```mermaid
flowchart TD
    A["Typed world and action"]
    B["Three frozen NC3 scorers"]
    C["Mean mask probabilities"]
    D["Typed updates and rollout"]
    A --> B --> C --> D
```

Full implementation and data flow are linked in [ARCHITECTURE.md](ARCHITECTURE.md).

## Historical benchmarks

Results come from the archived synthetic protocol. The [full benchmark record](BENCHMARKS.md) links the underlying artifacts.

| Experiment | Result | Reference |
|---|---:|---|
| High-amplitude H90 | 87/96 | 59/96 NC3 |
| New EXAM H90 | 83/96 | 73/96 NC3 |
| Typed recombination H90 | 43/96 | 37/96 NC3 |

## Quick start

Linux x86-64 CPU, Python 3.13, and at least 2 GiB working space plus dependency space. [Installation and ZIP instructions](QUICKSTART.md).

```bash
git clone https://github.com/skatzrskx55q/twm-orion-nc4.git
cd twm-orion-nc4
python3.13 -m venv .venv
. .venv/bin/activate
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python verify_integrity.py
python run.py check
python run.py --keep ../twm-orion-nc4-demo demo
```

Recomputes a generated high-amplitude benchmark for seed 811.

## Training and reproduction

The accepted probability-mean ensemble uses existing NC3 checkpoints. The native guide documents the rejected residual training branch.

[Original guide](research/TWM_ORION_NC4_CYCLE/README_START_HERE_RU.md) · [Reproduction guide](docs/REPRODUCTION.md)

## Data and repository layout

Frozen NC3 checkpoint ensemble. Experimental residual checkpoints are kept in the archive.

Archived data, source, checkpoints and metrics are inside `research/`. The root launcher copies the native tree before execution. `research_manifest.json` lists original SHA-256 hashes and `validation/` contains archived and release-time checks.

## Validation and limitations

`check` **PASS** · `demo` **PASS**. Selected checks exercise the documented native entry points. [Logs and environment](validation/linux-cpu.md).

Six-entity typed worlds; no novel causal primitives; accepted ensemble itself does not train new weights.

## TWM Research Series

[twm-orion-nc3](https://github.com/skatzrskx55q/twm-orion-nc3) · [twm-orion-f24-f25](https://github.com/skatzrskx55q/twm-orion-f24-f25) · [Series index](SERIES.md)

## License and citation

TWM-owned material uses [MIT](LICENSE). [Licensing and attribution](LICENSE_NOTICE.md) records source notices. Cite the research release with [CITATION.cff](CITATION.cff) and identify the archived benchmark and seed used.
