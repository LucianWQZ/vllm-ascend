# Experimental fixed binary tree backend

This DEV backend constructs a different DFlash2 tree with a fixed binary
topology and breadth-first node order. The real-device field fixture passed
at source `710332ebe9e09365a598acddbdfa9c977ecf64b5` for R1/2/8 and N24→15→24
buffer reuse. **Complete-output/state and performance qualification remain
pending.** The default remains MegaTree Best-first; native OFF continues to
use the original MegaTree budget.

For node IDs including root0, non-root node `i` has parent `(i-1)//2`.
The two children use local conditional candidate ranks0 and1. The parent is
looked up by its selected candidate slot, not by its flattened node ID.
Unlike global Best-first, the shape stays fixed when candidate scores change.

The first DEV actions are N15 and N24, excluding root, in physical C48.
The builder constructs exactly B=N nodes. Both actions reuse the existing
H15 drafter, Pool64/common Top64 scores and greedy verifier/state commit.
The full H15 scoring cost remains, even though these binary trees reach only
depth4. Templates for parents, depths, visibility and child links are installed
once during model initialization. Candidate selection and buffer writes run
on device; normal proposals add no D2H read or device synchronization.

Use `tree_spec_config.backend="fixed_binary_bfs"` only with the continuous
ON profile and a fixed N15/N24 diagnostic action or a separately generated
BFS calibration profile. It rejects native OFF, other capacities and N32/N48.
CPU template checks of larger N do not enable those runtime actions.
Model, dtype, TP, attention, cache, synchronous scheduling and context limits
remain the existing narrow tree-runtime limits.

One backend description supplies supported actions, builder dispatch metadata,
collector selection and profile capabilities. Startup verifies the actual
builder class, source checkout and capabilities before accepting a profile;
the frontend and offline reader recheck the worker's active implementation.
The startup source audit includes both builders while preserving the actual
loaded builder identity. A wrong backend, class or checkout is rejected.

The bounded collector accepts `"backend":"fixed_binary_bfs"` in its plan,
with `"budgets":[15,24]`. Its reference stays actual native MegaTree OFF at
the requested reference budget. It never relabels binary BFS as native OFF.
Generated measurement tables record the backend, and the CPU reducer uses
that description. MegaTree and BFS profiles cannot be exchanged. The new
kernel, all production tree kernels and the hybrid recurrent model state are
included in deployment source identity. A single verifier/state kernel change
invalidates the previous profile. Source hashing runs once at startup, never
in proposal selection. Profiles from the preceding source revision require
recalibration; MegaTree measurements cannot be reused as BFS calibration.

Run the actual-device field fixture on an assigned Ascend device:

```bash
python -m pytest -q tests/e2e/pull_request/one_card/test_binary_tree_builder.py
```

It checks real scoring and device construction against an independent host
reference for R1/2/8, including ties and N24→15→24 buffer reuse. It does not
load the model or prove KV/GDN state correctness. Complete CSV fixed-action
services, output/state comparison and backend-specific calibration/reuse must
follow before the backend can be declared supported. No performance result
from MegaTree or the previous finite v1 transfers to this backend.
