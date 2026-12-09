# Experimental live tail reclaim

Live reclaim is disabled by default. The validated lane is synchronous eager
TP2/PP1 MegaTree/C48 continuous CSV with failed-instance exit. It releases
retained native request tails from N24/32/48 to N15 only after real admission
denial or capacity fallback, a fresh N15/M16 commit, matching owner/generation/
publication and both-worker device fences. C48 backing remains allocated.
The [bounded collector](../../features/adaptive_tree_budget_calibration.md)
can read the initial native OFF48 pool rather than requiring 2176 blocks;
reclaim remains inside that planned pool and never enlarges its tensors.
[Omitted-user-pool startup](../../features/continuous_tree_budget.md#deployment-without-a-user-pool-override)
was separately validated: ON restores its profile-bound pool; native OFF keeps
its own safe planning. This does not establish new reclaim or physical expansion
performance. The separate
[startup-margin mechanism DEV](../../features/adaptive_tree_budget_calibration.md#startup-safety-margin-mechanism-dev)
reserves two blocks before fresh candidate startup; it does not reclaim or
enlarge a running pool.

## Configuration and complete cost

Set `live_reclaim: true` in the calibration plan. Fixed measurements use
`true/fixed_calibration` without an automatic observer; native OFF is
`false/disabled`. A matching profile restores `true/auto` in normal ON.
The formal automatic-fixed control is `false/disabled`: it still performs
lifecycle/capacity/publication checks but differs in reclaim policy, so it
cannot isolate pure decode switching.
The [later explicit-P2198 DEV control](../../features/continuous_tree_budget.md#resource-and-decode-policy-dev)
keeps reclaim `true/auto` and changes only decode preferences to24. Its real
15/24 consumption and complete cost are reported separately; this seen DEV
does not establish an independent dynamic gain.

Use the [three-patch pinned core](../../features/continuous_tree_budget.md#dependencies-and-scope).
The owning EngineCore settled-step callback and registered string worker method
are part of profile identity. No callable serialization is required.
Profiles also bind configured HCCL expansion/determinism/buffer/algorithm,
OMP threads and FLA math. Keep them fixed across all roles; configured mode
does not identify the algorithm actually selected inside the SDK.

Common TP2 startup performs a BF16 scalar SUM on the actual TP group,
synchronizes and verifies it before model loading/profiling. Native OFF,
fixed, calibration, full ON and true AR all pay that startup cost. Other TP
sizes keep their original path; ordinary steps gain no new collective.
Successful startup does not establish the earlier SDK failure's root cause.

Full ON hot wall includes settled-step bookkeeping, activated observer work,
RPC/table readback, synchronization, transitions and waiting. Constructor,
warmup and calibration are separate. Logical downshift does not free pages;
only acknowledged native reclaim or request retirement permits reuse. Failure
after mutation exits the instance; rollback or hot OFF fallback is not claimed.

## Correctness evidence and remaining qualification

The RPC explicitly enters `torch.inference_mode()`. Executor dispatch does not
inherit ordinary model execution's context, while native staged tables can
contain inference tensors. The missing context caused a real in-place write
failure. That population remains failed DEV with gain=null. Regression calls
the real dispatcher/writer and preserves exception propagation.

Historical forced N48→N15→N48 cases returned330 native blocks, reused165 in
a new request while two older requests survived, and regrew49-slot tables on
both workers. Full outputs/drain passed; a no-release control waited.
These counts prove the forced mechanism, not normal automatic-policy gain.

After repair, a real DEV replay installed the observer and closed a healthy
epoch with full-output parity. Current main32/32/15 reuse passed output/drain
but did not install an observer; its extra coverage check stopped before
independent data generation. A separate same-pair regression with the earlier
genuinely calibrated48/32/15 profile then exercised a healthy automatic epoch.
Its exact freed-block count was not recorded. Mechanism coverage does not
replace the frozen current candidate or isolate reclaim gain. Independent
four-role service confirmation establishes full ON/OFF gain, while native24
remains faster; see the [complete results](../../features/continuous_tree_budget.md#independent-service-confirmation).
Final publication-source regression and checks are recorded with
[PR3](https://github.com/LucianWQZ/vllm-ascend/pull/3). Earlier-source profiles/results
are not relabelled as this runtime's qualification.
