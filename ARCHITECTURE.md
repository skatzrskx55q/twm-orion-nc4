# Architecture

Ensemble of three frozen NC3 checkpoints averaging normalized probabilities over 16 candidate masks.

```mermaid
flowchart TD
    A["Typed world and action"]
    B["Three frozen NC3 scorers"]
    C["Mean mask probabilities"]
    D["Typed updates and rollout"]
    A --> B --> C --> D
```

## Data and model state

Frozen NC3 checkpoint ensemble. Experimental residual checkpoints are kept in the archive.

## Implementation

[original guide](research/TWM_ORION_NC4_CYCLE/README_START_HERE_RU.md) · [archived results](research/TWM_ORION_NC4_CYCLE/results/PROMOTION_DECISION.json) · [Model card](docs/MODEL_CARD.md)

`release.json` identifies the native directory and the exact commands executed by the launcher. The source tree contains the implementation, synthetic data or generators, historical protocols and experiment logs.
