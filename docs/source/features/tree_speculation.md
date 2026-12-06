# Experimental DFlash2 MegaTree runtime

This prerequisite ports the net MegaTree changes from the public
[73a7111 commit](https://github.com/chenaoxuan/vllm-ascend/commit/73a7111b764628aec9e3019d398cac0c5bc2ccae)
and [a81cf14 commit](https://github.com/chenaoxuan/vllm-ascend/commit/a81cf14814cdd22eb03417168ffea7115fa43d24)
onto this fork's main commit
`743e1f1cf272575a0ccd74b1f89221bc5045e1a6`. It does not merge the intervening
upstream history. It adds fixed-width tree construction and verification;
AMTB's online budget controller is a separate dependent change.

The experimental tree path requires the public
[chenaoxuan/vllm core commit](https://github.com/chenaoxuan/vllm/commit/c410543d9ffff03f5f6c4a8c0ae1d3ad082c4a15)
`c410543d9ffff03f5f6c4a8c0ae1d3ad082c4a15` and Model Runner V2. This does not
change the ordinary non-tree release compatibility matrix. CPU and isolated
native-field checks alone do not establish full-model support. The dependent
AMTB integration has completed the documented [current-source CSV96
confirmation](adaptive_tree_budgets.md#current-source-csv96-confirmation),
including complete outputs, native retirement/both-TP drain and OFF/ON/static
costs. That evidence covers its profiled finite8 CSV path; it does not qualify
standalone unprofiled execution or general serving, GSM8K, BS1, other models or
Graph modes. Previous experiments on another checkout do not validate this source.

## Install the pinned core

Use an isolated environment with a preinstalled, compatible Ascend toolchain.
The recorded build/model lane used Torch 2.10.0, torch-npu 2.10.0.post7 and
CANN 9.1.0. This is the tested lane, not a general compatibility matrix or a
new clean-machine installation qualification.

There is a build-environment distinction: this pinned core declares
`torch==2.14.0` in `pyproject.toml`'s isolated build requirements, while the
plugin declares Torch 2.10.0 and torch-npu 2.10.0.post7. The recorded installation
used the already prepared environment with `--no-deps --no-build-isolation`
(and `--no-index` for its offline pip invocation). The two flags below reuse
that selected stack; they neither install missing prerequisites nor prove that
ordinary isolated dependency resolution selects the tested environment. Prepare
all matching Python, CANN/compiler and Triton-Ascend dependencies first using
the [source-installation guidance](../getting_started/installation.md).

Fetch the exact public core. For the profiled AMTB lane also apply its documented
[core companion patch](adaptive_tree_budgets.md#installation) before running it:

```bash
git clone https://github.com/chenaoxuan/vllm.git vllm-core
cd vllm-core
git checkout c410543d9ffff03f5f6c4a8c0ae1d3ad082c4a15
VLLM_TARGET_DEVICE=empty python -m pip install --no-deps --no-build-isolation -e .
```

Install the reviewed prerequisite before its dependent AMTB feature; use the
selected plugin checkout containing those changes for the normal native build.
`VLLM_TARGET_DEVICE=empty` selects the plugin-backed core build; it does not
substitute a different core revision or validate a device run.

From that plugin checkout, initialize the public Catlass dependency and verify
its exact revision even if an include directory already exists:

```bash
git submodule update --init --recursive csrc/third_party/catlass
test "$(git -C csrc/third_party/catlass rev-parse HEAD)" = 41bf90da655bba3c66d0acd7e00abe33960ecfd6
SOC_VERSION=ascend910_9382 COMPILE_CUSTOM_KERNELS=1 MAX_JOBS=4 \
    python -m pip install --no-deps --no-build-isolation -e .
```

The example SOC is the recorded build target; select the real compatible hardware
SOC for another machine and revalidate it. Catlass is the public
`https://gitcode.com/cann/catlass.git` dependency pinned by this checkout's gitlink
and `.gitmodules`. An existing include directory can bypass the build script's
fetch step, which is why the revision check is explicit. Network availability
and a fresh-machine build have not been newly tested by this documentation.

Keep `COMPILE_CUSTOM_KERNELS=1` for model execution: the CPU-only packaging
example with it disabled does not build the required extension and vendor
operators. Build the selected checkout's own artifacts; task-local links to
previous build outputs are not installation dependencies. The shared GDN/depth,
current-input FIA and Draft live-page helpers use committed Python/Triton and
existing operators, with no extra private kernel tree. Generated package versions
must come from these actual Git checkouts, not copied version files or overrides.

The core's build uses `setuptools-scm` and writes `vllm/_version.py` from that
checkout's Git metadata. Merely changing `PYTHONPATH` over an existing install
can expose a new source tree with an old generated version file. Do not copy
an old version file, hand-edit the release, or force a version override to
select an API. Record the actual core commit, imported source path, generated
metadata path, and installed distribution location together. The compatibility
adapters use the real upstream module and constructor capabilities where the
API moved, rather than guessing from a stale release string.

## Runtime scope

The initial tree configuration uses a BF16 Qwen3.x hybrid target, a DFlash2
draft checkpoint, 15 draft steps, and a candidate pool of 64. A budget counts
non-root tree nodes: budget 32 permits up to 33 target rows per request.
Pipeline and context parallel sizes must be 1. See
[the configuration reference](../user_guide/configuration/additional_config.md#dflash2-megatree)
for the explicit `tree_spec_config` option; omitting it preserves ordinary
decoding. Model Runner V1 is not supported by this tree path.

This port also carries narrowly identified common state/index correctness
fixes for tree mRoPE, root-only recurrent history, stale acceptance cleanup,
packed GDN state indices, and local-token Mamba admission. These are prerequisites
for the new port's own device validation, not an AMTB performance claim.
The profiled CSV96 comparison also uses the same shared current-shape/state
and attention improvements in every arm. Its result is a bounded full-service
OFF/ON comparison, not attribution of those common changes to the adaptive
controller or qualification of every standalone tree configuration.
