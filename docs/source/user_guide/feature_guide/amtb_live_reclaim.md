# Experimental live tail reclaim

Live reclaim is disabled by default. The bounded implementation supports the
synchronous eager TP2/PP1 MegaTree continuous C48 path with failed-instance exit.
It can release retained native request tails from N24, N32, or N48 to N15 after actual
admission denial or a capacity fallback, once both workers prove a fresh N15/M16
commit, the current owner generation, narrow publication, and a device fence.
The shared C48 backing allocation remains allocated.

Set `live_reclaim: true` in the calibration collection plan. Fixed candidates
record the same enable identity while keeping their fixed action; they do not
install the automatic observer. The generated profile restores the enable flag
when used with the normal ON/profile entry point. A profile from another enable
configuration or source identity is rejected. Full ON evaluation must include
observer activation, subsequent host bookkeeping, and actual transition costs.
The formal automatic-fixed reference uses enable=false and a fixed action; it
skips profile lookup, switching hysteresis, and the automatic reclaim policy.
It still runs lifecycle, capacity, publication, and consumption checks.
Its actual identity and control mode are
validated separately from the enabled fixed calibration measurements.

Profiles also bind the worker's startup `HCCL_OP_EXPANSION_MODE`,
`HCCL_DETERMINISTIC`, `LCCL_DETERMINISTIC`, `HCCL_BUFFSIZE`, `HCCL_ALGO`,
`OMP_NUM_THREADS`, and `FLA_USE_FAST_OPS` settings. Keep these settings fixed
through calibration and deployment. An absent setting is recorded as `default`;
an explicit value is recorded with a `set:` prefix, including an empty value.
Changing a setting requires fresh calibration. The identity records configured
HCCL expansion, without assuming which algorithm the library actually selected.

For TP2, each worker initialization performs one BF16 scalar SUM on its
actual tensor-parallel device group, synchronizes its device, and verifies the
result before model loading and encoder profiling. This common startup path
applies to native OFF, fixed references, fixed calibration, full ON, and
true autoregressive references. Other TP sizes retain their original startup
path. Model/input, multimodal profiling, resource, and budget settings are
unchanged. No collective, synchronization, logging, or observer is added to
ordinary model steps by this startup operation.

Use fresh calibration from this final source, with the same configured execution
environment at deployment. Include the one-time operation in calibration load
cost and start-to-ready accounting; retain the normal steady-state service timer
boundaries and report startup separately. A successful startup prewarm does not
establish the SDK failure's root cause or prove an automatic reclaim or
performance result.

Apply `patches/amtb/vllm-c410-live-reclaim-post-step.patch` to the pinned core in
addition to the existing prefill and calibration-pool patches. These exact core
files and the registered string worker method are included in profile identity.
No insecure callable serialization is required.

The worker reclaim RPC enters `torch.inference_mode()` explicitly. Executor RPC
dispatch does not inherit the inference context of ordinary model execution;
native staged tables can contain tensors created during that execution. Without
this entry context, an automatic reclaim install can fail on an in-place table
write. The failing instance exits; partially changed native state is not treated
as a rolled-back transaction or silently switched to OFF. The regression calls
the real dispatcher and staged writer, including exception propagation.

The N48 extension retains the same ownership, generation, publication, both-TP
fence and failed-instance guards. Three historical device cases checked
N48/M49 to N15/M16 to N48/M49: the no-release control waited, actual release
returned 330 native blocks, a new request reused 165 released blocks while two
older requests remained live, and regrowth restored the 49-slot tables on both
workers. Full outputs and final native drain passed. These forced mechanism
cases do not measure normal automatic-policy gain. The normal development
replay did not trigger release, so its speed cannot be attributed to those
330 blocks. A later independent service did trigger the automatic path and
exposed the inference-context failure described above. That service failed;
its population is development data, and its partial results are not a gain.

This candidate requires fresh final-source calibration, actual supported
wide-to-N15 and N15-to-wide lifecycle checks, complete-token comparison, native
retirement, and independent ON confirmation before a production or performance
claim. Previous-source profiles and performance evidence cannot be relabeled.
