# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Narrow fixed-budget node selection, independent of adaptive reservations."""

from collections.abc import Mapping

FIXED_NODE_PROFILE = "fixed_nodes24_v1"
FIXED_NODE_BUDGET = 24
FIXED_NODE_PROFILE15 = "fixed_nodes15_v1"
FIXED_NODE_PROFILES = {FIXED_NODE_PROFILE: 24, FIXED_NODE_PROFILE15: 15}


def resolve_node_selector(config) -> str:
    """Keep native defaults; the explicit node-only profile enables selection."""

    def value(name, default=None):
        return config.get(name, default) if isinstance(config, Mapping) else getattr(config, name, default)

    selector = value("amtb_node_selector")
    if selector is None:
        return (
            "history_direct_v1"
            if (value("amtb") == "ON" and value("amtb_profile") in FIXED_NODE_PROFILES)
            else "native"
        )
    if selector not in (
        "native",
        "history_direct_v1",
        "conditional_execution_identity_v1",
        "history_pair15_v1",
    ):
        raise ValueError("Unknown MegaTree node selector")
    if selector == "history_pair15_v1" and (
        value("amtb") != "ON" or value("amtb_profile") != FIXED_NODE_PROFILE15
    ):
        raise ValueError("History gate requires fixed N15 ON")
    return selector


def validate_fixed_node_profile(config) -> None:
    """Validate an object or benchmark mapping before any model work starts."""

    def value(name, default=None):
        return config.get(name, default) if isinstance(config, Mapping) else getattr(config, name, default)

    if (
        value("amtb_profile") not in FIXED_NODE_PROFILES
        or value("amtb") != "ON"
        or value("backend", "megatree") != "megatree"
        or value("budget") != FIXED_NODE_PROFILES.get(value("amtb_profile"))
        or value("candidate_size", 64) != 64
        or resolve_node_selector(config) not in ("native", "history_direct_v1", "history_pair15_v1", "conditional_execution_identity_v1")
    ):
        raise ValueError(
            "The fixed-node profile requires MegaTree ON, matching C15/C24 and an explicit supported selector"
        )
    if any(
        value(name) is not None for name in ("amtb_fixed_budget", "amtb_max_budget", "amtb_calibration_profile")
    ) or value("amtb_live_reclaim", False):
        raise ValueError("The fixed-node profile has no budget controller, calibration table, hard cap or reclaim")
