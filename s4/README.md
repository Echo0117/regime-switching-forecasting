# Vendored: S4D (reduced)

Reduced vendored copy of the `state-spaces` reference implementation of
Structured State Space sequence models (Gu, Goel and Ré, "Efficiently Modeling
Long Sequences with Structured State Spaces", ICLR 2022).

Upstream project: <https://github.com/state-spaces/s4> (Apache-2.0, see
`LICENSE`, retained unchanged).

## What is kept

Only the minimal diagonal-SSM layer used by the Task 1 **S4** forecasting
baseline and its dropout helper:

```
models/s4/s4d.py               # the standalone minimal S4D layer
src/models/nn/__init__.py      # re-exports DropoutNd
src/models/nn/dropout.py       # DropoutNd, imported by s4d.py
```

It is loaded by `experiments/competitor_models.py::_load_s4d`, which prepends
this directory to `sys.path` just long enough to resolve `models.s4.s4d`.

## What was removed

The rest of the upstream repository: the full S4 / S4ND / SaShiMi / HiPPO
model zoo, the Hydra training pipeline (`train.py`, `configs/`), dataloaders,
tasks, CUDA extensions, checkpoints and baselines. None of it is reachable
from the S4D layer used here.

The retained layer is behaviorally unchanged; only imports and helper code not
reached by `S4D` were removed.
