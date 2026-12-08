# Experimental live tail reclaim

Live reclaim is disabled by default. The bounded implementation supports the
synchronous eager TP2/PP1 MegaTree continuous C48 path with failed-instance exit.
It can release retained native request tails from N24 or N32 to N15 after actual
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
does not run the online controller. Its actual identity and control mode are
validated separately from the enabled fixed calibration measurements.

Profiles also bind the worker's startup `HCCL_OP_EXPANSION_MODE`,
`HCCL_DETERMINISTIC`, `LCCL_DETERMINISTIC`, `HCCL_BUFFSIZE`, `HCCL_ALGO`,
`OMP_NUM_THREADS`, and `FLA_USE_FAST_OPS` settings. Keep these settings fixed
through calibration and deployment. An absent setting is recorded as `default`;
an explicit value is recorded with a `set:` prefix, including an empty value.
Changing a setting requires fresh calibration. The identity records configured
HCCL expansion, without assuming which algorithm the library actually selected.

Apply `patches/amtb/vllm-c410-live-reclaim-post-step.patch` to the pinned core in
addition to the existing prefill and calibration-pool patches. These exact core
files and the registered string worker method are included in profile identity.
No insecure callable serialization is required.

This candidate requires fresh final-source calibration, actual N24 to N15 and
N15 to N24 lifecycle checks, complete-token comparison, native retirement, and
independent ON confirmation before a production or performance claim.
