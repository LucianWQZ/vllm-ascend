# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Deployment-time calibration and host-only tree budget lookup.

The measurements consumed here come from the real production path, not from
this module. Selection is a bounded calibration heuristic; a generated table
still needs independent, complete service validation. Live reservation and
pending-tree constraints belong to the scheduler, which supplies the feasible
budgets on each proposal. No device tensor or live allocator state is cached.
"""

import json
import math
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path

SCHEMA_VERSION = 1
ONLINE_SCHEMA_VERSION = 2
PACKED_SCHEMA_VERSION = 3
SMALL_C15_PROFILE = "continuous_c15_7_15_top32_v1"
SMALL_C15_BACKEND = "dflash2-megatree-top32-c15-7-15-v1"
PACKED_C15_PROFILE = "continuous_c15_start15_pack64_v2"
PACKED_C15_BACKEND = "dflash2-megatree-top32-c15-start15-pack64-v2"
SMALL_C15_PROFILES = (SMALL_C15_PROFILE, PACKED_C15_PROFILE)
IDENTITY_FIELDS = frozenset(
    (
        "target",
        "draft",
        "backend_revision",
        "device_type",
        "topology",
        "tp",
        "dtype",
        "attention_backend",
        "execution_mode",
        "runtime_versions",
        "resource_limits",
        "workload",
    )
)


def _positive_int(value: int, name: str) -> None:
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def _identity_json(identity: Mapping) -> str:
    if not isinstance(identity, Mapping) or set(identity) != IDENTITY_FIELDS:
        raise ValueError(f"Calibration identity must contain exactly {sorted(IDENTITY_FIELDS)}")
    for name in IDENTITY_FIELDS - {"tp", "runtime_versions", "resource_limits"}:
        if not isinstance(identity[name], str) or not identity[name].strip():
            raise ValueError(f"Calibration identity needs a nonempty {name}")
    _positive_int(identity["tp"], "tp")
    for name in ("runtime_versions", "resource_limits"):
        values = identity[name]
        if not isinstance(values, Mapping) or not values or not all(isinstance(k, str) and k for k in values):
            raise ValueError(f"Calibration identity needs named {name}")
    if not all(isinstance(v, str) and v for v in identity["runtime_versions"].values()):
        raise ValueError("Runtime versions must be nonempty strings")
    limits = identity["resource_limits"]
    if not {"max_model_len", "max_num_seqs", "max_tree_budget"} <= set(limits):
        raise ValueError("Resource identity needs max_model_len, max_num_seqs and max_tree_budget")
    for name, value in limits.items():
        if name == "live_reclaim_enabled":
            if type(value) is not bool:
                raise ValueError("live_reclaim_enabled must be a bool")
        else:
            _positive_int(value, name)
    return json.dumps(dict(identity), sort_keys=True, separators=(",", ":"), allow_nan=False)


@dataclass(frozen=True)
class BudgetPlan:
    """B=N for the direct builders; physical C and draft horizon stay separate."""

    build_budget: int
    verify_budget: int
    storage_capacity: int
    horizon: int

    @property
    def state_slots(self) -> int:
        return self.storage_capacity + 1


@dataclass(frozen=True)
class BackendCapabilities:
    backend: str
    budgets: tuple[int, ...]
    storage_capacity: int
    horizon: int
    candidate_pool: int
    child_topk: int
    max_requests: int

    def plan(self, budget: int) -> BudgetPlan:
        if type(budget) is not int or budget not in self.budgets:
            raise ValueError("Budget is not supported by this backend/storage layout")
        return BudgetPlan(budget, budget, self.storage_capacity, self.horizon)


def megatree_capabilities(storage_capacity: int, *, lifecycle_profile: str | None = None) -> BackendCapabilities:
    """Mirror the actual adaptive_tree input guard, not device qualification.

    The continuous C48 adapter explicitly permits N24. C32 retains its separate
    15/32 layout, while native C24 only permits its fixed N24 path.
    A new backend must provide its own capabilities and device evidence.
    """
    return tree_backend().capabilities(storage_capacity, lifecycle_profile=lifecycle_profile)


@dataclass(frozen=True)
class TreeBackend:
    """One startup description; capabilities do not imply device qualification."""

    name: str
    capability_name: str
    storage_budgets: tuple[tuple[int, tuple[int, ...]], ...]
    experimental: bool = False
    builder_source: str = ""
    builder_class: str = ""

    def capabilities(self, storage_capacity: int, *, lifecycle_profile: str | None = None) -> BackendCapabilities:
        if lifecycle_profile in SMALL_C15_PROFILES:
            if self.name != "megatree" or type(storage_capacity) is not int or storage_capacity != 15:
                raise ValueError("The explicit small continuous profile requires MegaTree C15")
            backend = PACKED_C15_BACKEND if lifecycle_profile == PACKED_C15_PROFILE else SMALL_C15_BACKEND
            return BackendCapabilities(backend, (7, 15), 15, 15, 64, 32, 8)
        if self.name == "megatree" and type(storage_capacity) is int and storage_capacity == 7:
            if lifecycle_profile is not None:
                raise ValueError("Native C7 requires no adaptive lifecycle profile")
            return BackendCapabilities("dflash2-megatree-native-c7-top32-v1", (7,), 7, 15, 64, 32, 8)
        for capacity, budgets in self.storage_budgets:
            if type(storage_capacity) is int and storage_capacity == capacity:
                return BackendCapabilities(self.capability_name, budgets, capacity, 15, 64, 64, 8)
        raise ValueError(f"Unsupported {self.name} storage capacity")

    def validate_builder(self, builder, capabilities, *, lifecycle_profile: str | None = None) -> None:
        actual = type(builder)
        source = Path(actual.build.__code__.co_filename).resolve()
        expected = Path(__file__).resolve().with_name(self.builder_source)
        if actual.__name__ != self.builder_class or source != expected:
            raise ValueError("Tree backend builder class/source mismatch before ready")
        if getattr(builder, "capabilities", None) != capabilities:
            raise ValueError("Tree backend builder capability mismatch before ready")
        if capabilities is not None and capabilities != self.capabilities(
            capabilities.storage_capacity, lifecycle_profile=lifecycle_profile
        ):
            raise ValueError("Tree backend capabilities belong to another backend")
        if lifecycle_profile == SMALL_C15_PROFILE and (
            getattr(builder, "common_child_topk", None) != 32 or builder.common_top64
        ):
            raise ValueError("Small C15 requires its actual common Top32 builder before ready")
        if self.experimental and capabilities is None:
            raise ValueError("Experimental backend requires explicit capabilities")

    def validate_worker(self, row) -> None:
        """Startup/reader check; the source union cannot substitute an active builder."""
        if row.get("backend") != self.name:
            raise ValueError("Actual tree backend differs from requested backend")
        expected = Path(__file__).resolve().with_name(self.builder_source)
        if (
            row.get("loaded_builder_class") != self.builder_class
            or Path(row.get("loaded_builder_source", "")).resolve() != expected
        ):
            raise ValueError("Actual builder class/source differs from the selected checkout backend")
        if row.get("backend_capabilities") is None:
            # The original fixed MegaTree path has no adaptive capabilities.
            # Validate its real geometry instead of inventing Top64 metadata.
            capacity = row.get("physical_capacity")
            self.capabilities(capacity)  # Check the supported benchmark layout.
            if (
                self.name != "megatree"
                or self.experimental
                or row.get("amtb") != "OFF"
                or row.get("profile") is not None
                or row.get("builder_common_top64") is not False
                or row.get("native_state_slots") != capacity + 1
                or row.get("H") != 15
                or row.get("pool") != 64
                or row.get("child_topk") != min(64, max(32, 1 << (capacity - 1).bit_length()))
            ):
                raise ValueError("Actual native MegaTree selector/layout differs from the supported fixed path")
            return
        if row.get("profile") == SMALL_C15_PROFILE and (
            row.get("child_topk") != 32
            or row.get("builder_common_child_topk") != 32
            or row.get("builder_common_top64") is not False
        ):
            raise ValueError("Small C15 requires its actual common Top32 builder")
        actual_caps = dict(row.get("backend_capabilities") or {})
        actual_caps["budgets"] = tuple(actual_caps.get("budgets", ()))
        if actual_caps != asdict(self.capabilities(row["physical_capacity"], lifecycle_profile=row.get("profile"))):
            raise ValueError("Actual builder capabilities differ from the selected backend")


TREE_BACKENDS = (
    TreeBackend(
        "megatree",
        "dflash2-megatree-top64-v1",
        ((15, (15,)), (24, (24,)), (32, (15, 32)), (48, (15, 24, 32, 48))),
        builder_source="mega_tree_builder.py",
        builder_class="DFlash2MegaTreeBuilder",
    ),
    TreeBackend(
        "fixed_binary_bfs",
        "dflash2-fixed-binary-bfs-top64-dev-v1",
        ((48, (15, 24)),),
        experimental=True,
        builder_source="binary_tree_builder.py",
        builder_class="DFlash2BinaryTreeBuilder",
    ),
)


def tree_backend(name: str = "megatree") -> TreeBackend:
    for backend in TREE_BACKENDS:
        if backend.name == name:
            return backend
    raise ValueError("Unknown tree backend; keep native MegaTree OFF")


@dataclass(frozen=True)
class LoadBand:
    name: str
    min_rows: int
    max_rows: int
    max_context: int
    min_context: int = 0
    max_waiting_prefills: int = 0

    def matches(self, rows: int, context: int, waiting_prefills: int) -> bool:
        return (
            self.min_rows <= rows <= self.max_rows
            and self.min_context <= context <= self.max_context
            and waiting_prefills <= self.max_waiting_prefills
        )


@dataclass(frozen=True)
class BudgetMeasurement:
    band: str
    budget: int
    sample_id: str
    wall_seconds: float
    output_tokens: int
    expected_requests: int
    completed_requests: int
    correctness_passed: bool
    actual_max_rows: int
    actual_budget: int
    storage_capacity: int
    full_production_cost: bool = True


@dataclass(frozen=True)
class BudgetRule:
    band: LoadBand
    budget: int


@dataclass(frozen=True)
class ResourceLimits:
    max_tree_budget: int
    max_model_len: int
    max_num_seqs: int


def _resource_limits(identity: Mapping) -> ResourceLimits:
    return ResourceLimits(**{key: identity["resource_limits"][key] for key in ResourceLimits.__dataclass_fields__})


@dataclass(frozen=True)
class OnlineBudgetPolicy:
    """Explicit calibrated anchor and optional isolated-load promotion.

    Budget equality defines a fixed preference with the same host decision
    path. No workload-specific budget or observation count is a default.
    """

    anchor_budget: int
    upshift_budget: int
    minimum_observations: int


@dataclass(frozen=True)
class PackedLoadBudgetPolicy:
    """Default strong preference, with one finite high-load narrowing rule.

    The five-request threshold comes from fixed64 Target projection tiles.
    Whole-service observations establish action eligibility, not state rewards.
    """

    default_budget: int
    small_budget: int
    minimum_requests: int
    minimum_observations: int


@dataclass(frozen=True)
class BudgetProfile:
    capabilities: BackendCapabilities
    identity_json: str
    limits: ResourceLimits
    fallback_budget: int
    rules: tuple[BudgetRule, ...]
    measured_budgets: tuple[int, ...]
    selection_basis: str
    online_policy: OnlineBudgetPolicy | PackedLoadBudgetPolicy | None = None

    def choose(
        self,
        rows: int | None,
        has_prefill: bool | None,
        max_context: int | None = None,
        feasible_budgets: Iterable[int] | None = None,
        waiting_prefills: int = 0,
        admission_pressure: bool | None = None,
    ) -> int | None:
        """Choose one proposal-wide N, preserving the budget-only API."""
        return self._choose_with_preference(
            rows, has_prefill, max_context, feasible_budgets, waiting_prefills, admission_pressure
        )[0]

    def _choose_with_preference(
        self,
        rows: int | None,
        has_prefill: bool | None,
        max_context: int | None = None,
        feasible_budgets: Iterable[int] | None = None,
        waiting_prefills: int = 0,
        admission_pressure: bool | None = None,
    ) -> tuple[int | None, int]:
        """Return effective N and its preference from one host lookup.

        ``feasible_budgets`` already accounts for live peaks, hard limits and
        pending proposals. It must not be inferred from current N alone. An
        existing request still needs a feasible forward-progress plan supplied
        by its lifecycle owner; this function does not release native state.
        """
        if rows is not None and (
            type(rows) is not int or not 0 <= rows <= min(self.capabilities.max_requests, self.limits.max_num_seqs)
        ):
            raise ValueError("Invalid actual proposal request count")
        if has_prefill is not None and type(has_prefill) is not bool:
            raise ValueError("has_prefill must be a host boolean")
        if max_context is not None and (type(max_context) is not int or max_context < 0):
            raise ValueError("max_context must be a host nonnegative integer")
        if max_context is not None and max_context > self.limits.max_model_len:
            raise ValueError("Proposal exceeds the calibrated deployment's context limit")
        if type(waiting_prefills) is not int or waiting_prefills < 0:
            raise ValueError("waiting_prefills must be a host nonnegative integer")
        if admission_pressure is not None and type(admission_pressure) is not bool:
            raise ValueError("Admission pressure must be a host boolean or unknown")
        if admission_pressure is True and waiting_prefills == 0:
            raise ValueError("Admission pressure requires a currently waiting prefill")
        preferred = self.fallback_budget
        if self.online_policy is not None:
            # A stateless lookup cannot authorize generation-bound growth.
            if rows and has_prefill is False:
                preferred = (
                    self.online_policy.default_budget
                    if isinstance(self.online_policy, PackedLoadBudgetPolicy)
                    else self.online_policy.anchor_budget
                )
        elif rows and has_prefill is False and max_context is not None:
            for rule in self.rules:
                if rule.band.matches(rows, max_context, waiting_prefills):
                    preferred = rule.budget
                    break
        # Missing live feasibility is not evidence that storage is available.
        available = () if feasible_budgets is None else tuple(feasible_budgets)
        if any(type(n) is not int or n not in self.capabilities.budgets for n in available):
            raise ValueError("Feasible budgets must be legal backend plans")
        legal = sorted(
            n for n in set(available).intersection(self.measured_budgets) if n <= self.limits.max_tree_budget
        )
        lower = [n for n in legal if n <= preferred]
        return (max(lower) if lower else None), preferred

    def to_dict(self) -> dict:
        result = {
            "schema_version": (
                SCHEMA_VERSION
                if self.online_policy is None
                else PACKED_SCHEMA_VERSION
                if isinstance(self.online_policy, PackedLoadBudgetPolicy)
                else ONLINE_SCHEMA_VERSION
            ),
            "identity": json.loads(self.identity_json),
            "capabilities": asdict(self.capabilities),
            "fallback_budget": self.fallback_budget,
            "rules": [asdict(rule) for rule in self.rules],
            "measured_budgets": list(self.measured_budgets),
            "selection_basis": self.selection_basis,
        }
        if self.online_policy is not None:
            result["online_policy"] = asdict(self.online_policy)
        return result

    @classmethod
    def load(cls, path: str | Path, identity: Mapping, capabilities: BackendCapabilities) -> "BudgetProfile":
        """Reject mismatches before installing a controller or touching state."""
        return cls.from_dict(json.loads(Path(path).read_text()), identity, capabilities)

    @classmethod
    def from_dict(cls, data: Mapping, identity: Mapping, capabilities: BackendCapabilities) -> "BudgetProfile":
        """Load JSON configuration content against an independent live identity."""
        required = {
            "schema_version",
            "identity",
            "capabilities",
            "fallback_budget",
            "rules",
            "measured_budgets",
            "selection_basis",
        }
        if not isinstance(data, dict) or not required <= set(data):
            raise ValueError("Incomplete calibration profile")
        version = data["schema_version"]
        if type(version) is not int or version not in (SCHEMA_VERSION, ONLINE_SCHEMA_VERSION, PACKED_SCHEMA_VERSION):
            raise ValueError("Unsupported calibration profile version")
        if (version in (ONLINE_SCHEMA_VERSION, PACKED_SCHEMA_VERSION)) != (data.get("online_policy") is not None):
            raise ValueError("Online budget policy requires its explicit schema version")
        if data.get("waiting_decode_budget") is not None:
            raise ValueError("Unsupported waiting-decode policy in this public profile")
        if _identity_json(data["identity"]) != _identity_json(identity):
            raise ValueError("Calibration profile identity mismatch; recalibrate or keep native OFF")
        try:
            stored_caps = dict(data["capabilities"])
            stored_caps["budgets"] = tuple(stored_caps["budgets"])
            if BackendCapabilities(**stored_caps) != capabilities:
                raise ValueError("Calibration backend capability mismatch")
            rules = tuple(BudgetRule(LoadBand(**rule["band"]), rule["budget"]) for rule in data["rules"])
            profile = cls(
                capabilities,
                _identity_json(identity),
                _resource_limits(identity),
                data["fallback_budget"],
                rules,
                tuple(data["measured_budgets"]),
                data["selection_basis"],
                None
                if version == SCHEMA_VERSION
                else (
                    PackedLoadBudgetPolicy(**data["online_policy"])
                    if version == PACKED_SCHEMA_VERSION
                    else OnlineBudgetPolicy(**data["online_policy"])
                ),
            )
        except (KeyError, TypeError) as error:
            raise ValueError("Malformed calibration profile") from error
        _validate_profile(profile)
        return profile


def validate_load_bands(bands: Iterable[LoadBand], max_rows: int, max_context: int) -> None:
    """Reject ambiguous or unsupported calibration plans before loading models."""
    _positive_int(max_rows, "max_rows")
    _positive_int(max_context, "max_context")
    bands = tuple(bands)
    if not bands:
        raise ValueError("Nonempty calibration load bands required")
    names = set()
    for band in bands:
        if not isinstance(band.name, str) or not band.name or band.name in names:
            raise ValueError("Calibration bands need unique names")
        names.add(band.name)
        if (
            type(band.min_rows) is not int
            or type(band.max_rows) is not int
            or not 1 <= band.min_rows <= band.max_rows <= max_rows
            or type(band.min_context) is not int
            or type(band.max_context) is not int
            or not 0 <= band.min_context <= band.max_context <= max_context
            or type(band.max_waiting_prefills) is not int
            or band.max_waiting_prefills < 0
        ):
            raise ValueError("Invalid calibration load band or budget")
    for index, a in enumerate(bands):
        for b in bands[index + 1 :]:
            if max(a.min_rows, b.min_rows) <= min(a.max_rows, b.max_rows) and max(a.min_context, b.min_context) <= min(
                a.max_context, b.max_context
            ):
                raise ValueError("Calibration bands overlap")


def _validate_profile(profile: BudgetProfile) -> None:
    caps = profile.capabilities
    identity = json.loads(profile.identity_json)
    _identity_json(identity)
    hard_limit = identity["resource_limits"]["max_tree_budget"]
    if identity["resource_limits"].get("live_reclaim_enabled", False) and profile.fallback_budget != 15:
        raise ValueError("Live reclaim requires the measured N15 safe fallback")
    if caps.backend == SMALL_C15_BACKEND:
        if profile.fallback_budget != 7 or identity["resource_limits"].get("live_reclaim_enabled", False):
            raise ValueError("Small C15 requires fallback7 and no live reclaim")
        if profile.online_policy is not None and (
            not isinstance(profile.online_policy, OnlineBudgetPolicy)
            or (
                profile.online_policy.anchor_budget,
                profile.online_policy.upshift_budget,
                profile.online_policy.minimum_observations,
            )
            != (7, 15, 2)
        ):
            raise ValueError("Small C15 v1 permits only the explicit safe R1 7-to-15 policy")
    if caps.backend == PACKED_C15_BACKEND:
        if profile.fallback_budget != 15 or identity["resource_limits"].get("live_reclaim_enabled", False):
            raise ValueError("Packed C15 requires fallback15 and no live reclaim")
        if profile.online_policy is not None and profile.online_policy != PackedLoadBudgetPolicy(15, 7, 5, 2):
            raise ValueError("Packed C15 v2 permits only default15 and stable high-load7 at R>=5")
    if profile.limits != _resource_limits(identity):
        raise ValueError("Cached limits differ from the deployment identity")
    if profile.selection_basis not in ("complete-service-calibration", "cost-only-conservative"):
        raise ValueError("Unknown calibration evidence kind")
    if not profile.measured_budgets or len(set(profile.measured_budgets)) != len(profile.measured_budgets):
        raise ValueError("Profile must contain unique legal measured budgets")
    for n in (*profile.measured_budgets, profile.fallback_budget):
        caps.plan(n)
        if n > hard_limit:
            raise ValueError("Calibration exceeds the customer's hard budget limit")
    if profile.fallback_budget not in profile.measured_budgets or any(
        rule.budget not in profile.measured_budgets for rule in profile.rules
    ):
        raise ValueError("Fallback and rules need calibration evidence")
    policy = profile.online_policy
    if policy is not None:
        packed = isinstance(policy, PackedLoadBudgetPolicy)
        if caps.backend != (PACKED_C15_BACKEND if packed else SMALL_C15_BACKEND):
            raise ValueError("Online policy requires its explicit qualified C15 backend")
        if not isinstance(policy, (OnlineBudgetPolicy, PackedLoadBudgetPolicy)):
            raise ValueError("Online budget policy must use its explicit fields")
        names = (
            ("default_budget", "small_budget", "minimum_requests", "minimum_observations")
            if packed
            else ("anchor_budget", "upshift_budget", "minimum_observations")
        )
        for name in names:
            _positive_int(getattr(policy, name), name)
        if policy.minimum_observations > 64:
            raise ValueError("Online observation count must be in 1..64")
        actions = (
            {policy.default_budget, policy.small_budget} if packed else {policy.anchor_budget, policy.upshift_budget}
        )
        if (
            not actions <= set(profile.measured_budgets)
            or max(actions) > hard_limit
            or (not packed and policy.anchor_budget > policy.upshift_budget)
        ):
            raise ValueError("Online anchor and upshift need legal measured budget evidence")
        if profile.selection_basis != "complete-service-calibration":
            raise ValueError("Online budget policy requires complete-service calibration")
    validate_load_bands(
        (rule.band for rule in profile.rules),
        min(caps.max_requests, profile.limits.max_num_seqs),
        profile.limits.max_model_len,
    )
    if profile.selection_basis == "cost-only-conservative" and any(
        rule.budget != profile.fallback_budget for rule in profile.rules
    ):
        raise ValueError("Cost-only data cannot select a throughput policy")


def calibrate_profile(
    identity: Mapping,
    capabilities: BackendCapabilities,
    bands: Iterable[LoadBand],
    measurements: Iterable[BudgetMeasurement],
    *,
    fallback_budget: int,
    relative_tolerance: float = 0.02,
    max_samples: int = 48,
) -> tuple[BudgetProfile, dict]:
    """Reduce a small, retained measurement table without retrying models.

    Full-service samples must include prepare, control, build, verification,
    commit, output delivery and required drain. The external calibration runner
    owns its wall-time/call budget. Failed samples remain in the summary and
    disqualify that candidate; they are never replaced or silently discarded.
    """
    identity_json = _identity_json(identity)
    capabilities.plan(fallback_budget)
    if (
        type(relative_tolerance) not in (int, float)
        or not math.isfinite(relative_tolerance)
        or not 0 <= relative_tolerance < 1
    ):
        raise ValueError("Invalid relative measurement tolerance")
    _positive_int(max_samples, "max_samples")
    bands, samples = tuple(bands), tuple(measurements)
    if not bands or not samples or len(samples) > max_samples:
        raise ValueError("Calibration requires a bounded, nonempty measurement population")
    validate_load_bands(
        bands,
        min(capabilities.max_requests, identity["resource_limits"]["max_num_seqs"]),
        identity["resource_limits"]["max_model_len"],
    )
    grouped = defaultdict(lambda: defaultdict(list))
    for sample in samples:
        capabilities.plan(sample.budget)
        if sample.budget > identity["resource_limits"]["max_tree_budget"]:
            raise ValueError("Calibration exceeds the customer's hard budget limit")
        if sample.band not in {band.name for band in bands} or not sample.sample_id:
            raise ValueError("Measurement needs a known band and frozen input identity")
        if (
            type(sample.wall_seconds) not in (int, float)
            or not math.isfinite(sample.wall_seconds)
            or sample.wall_seconds <= 0
        ):
            raise ValueError("Measurement wall time must be finite and positive")
        _positive_int(sample.expected_requests, "expected_requests")
        if type(sample.output_tokens) is not int or sample.output_tokens < 0:
            raise ValueError("output_tokens must include all measured output, including zero on failure")
        if type(sample.completed_requests) is not int or not 0 <= sample.completed_requests <= sample.expected_requests:
            raise ValueError("Invalid completed request count")
        if type(sample.correctness_passed) is not bool or type(sample.full_production_cost) is not bool:
            raise ValueError("Correctness and timing declarations must be booleans")
        if type(sample.actual_max_rows) is not int or not 0 <= sample.actual_max_rows <= capabilities.max_requests:
            raise ValueError("Measurement must report the actual executed request count")
        if type(sample.actual_budget) is not int or not 0 <= sample.actual_budget <= capabilities.storage_capacity:
            raise ValueError("Measurement must report the actually consumed non-root budget")
        if type(sample.storage_capacity) is not int or sample.storage_capacity != capabilities.storage_capacity:
            raise ValueError("Different physical capacities need separate calibration conditions")
        grouped[sample.band][sample.budget].append(sample)
    rules, calibrated, summary = [], set(), {}
    complete_basis = all(sample.full_production_cost for sample in samples)
    for band in bands:
        candidates = grouped[band.name]
        if not candidates or fallback_budget not in candidates:
            raise ValueError("Every calibration band needs the known safe fallback measurement")
        expected = Counter((s.sample_id, s.expected_requests, s.output_tokens) for s in candidates[fallback_budget])
        eligible, details = {}, {}
        for budget, rows in candidates.items():
            same_work = Counter((s.sample_id, s.expected_requests, s.output_tokens) for s in rows) == expected
            passed = all(
                s.correctness_passed and s.completed_requests == s.expected_requests and s.output_tokens > 0
                for s in rows
            )
            in_band = all(band.min_rows <= s.actual_max_rows <= band.max_rows for s in rows)
            consumed = all(s.actual_budget == budget for s in rows)
            wall, tokens = sum(s.wall_seconds for s in rows), sum(s.output_tokens for s in rows)
            details[str(budget)] = {
                "samples": len(rows),
                "wall_seconds": wall,
                "output_tokens": tokens,
                "same_work": same_work,
                "correctness_passed": passed,
                "actual_max_rows_in_band": in_band,
                "actual_budget_matches": consumed,
                "tokens_per_second": tokens / wall,
            }
            if same_work and passed and in_band and consumed:
                eligible[budget] = tokens / wall
                calibrated.add(budget)
        if fallback_budget not in eligible:
            raise ValueError(
                "Safe fallback failed correctness, completion, actual-load or budget-consumption qualification"
            )
        best = max(eligible.values())
        selected = min(n for n, rate in eligible.items() if rate >= best * (1 - relative_tolerance))
        if not complete_basis:
            selected = fallback_budget
        rules.append(BudgetRule(band, selected))
        summary[band.name] = {"selected_budget": selected, "candidates": details}
    basis = "complete-service-calibration" if complete_basis else "cost-only-conservative"
    if not complete_basis:
        calibrated = {fallback_budget}
    profile = BudgetProfile(
        capabilities,
        identity_json,
        _resource_limits(identity),
        fallback_budget,
        tuple(rules),
        tuple(sorted(calibrated)),
        basis,
    )
    _validate_profile(profile)
    return profile, {
        "selection_basis": basis,
        "sample_count": len(samples),
        "summed_measurement_seconds": sum(sample.wall_seconds for sample in samples),
        "relative_tolerance": relative_tolerance,
        "bands": summary,
        "independent_service_confirmation_required": True,
    }
