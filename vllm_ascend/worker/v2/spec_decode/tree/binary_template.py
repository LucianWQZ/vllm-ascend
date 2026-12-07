# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Host-only binary BFS templates and independent DEV reference.

Templates are copied to the assigned device at builder initialization. The
reference is for fixtures only; production never reads candidates on host.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class BinaryTemplate:
    budget: int
    capacity: int
    depths: tuple[int, ...]
    parents: tuple[int, ...]
    visibility: tuple[tuple[bool, ...], ...]
    first_child: tuple[int, ...]
    next_sibling: tuple[int, ...]


def binary_template(budget: int, capacity: int = 48) -> BinaryTemplate:
    """Any prefix is ancestor-closed; runtime actions are qualified separately."""
    if type(budget) is not int or type(capacity) is not int or not 1 <= budget <= capacity <= 48:
        raise ValueError("Binary template requires integer 1 <= N <= C <= 48")
    # Match the current padded writer: unused physical columns point to root0.
    # GDN topology preparation may read all C columns before query truncation.
    parents = tuple((node - 1) // 2 if node <= budget else 0 for node in range(1, capacity + 1))
    depths = tuple((node + 1).bit_length() - 1 if node <= budget else 0 for node in range(1, capacity + 1))
    visible = []
    for node in range(1, capacity + 1):
        ancestors, current = set(), node if node <= budget else 0
        while current:
            ancestors.add(current)
            current = parents[current - 1]
        visible.append(tuple(column in ancestors for column in range(1, capacity + 1)))
    first = tuple(2 * node + 1 if 2 * node + 1 <= budget else -1 for node in range(capacity + 1))
    sibling = tuple(node + 1 if node % 2 and node < budget else -1 for node in range(capacity + 1))
    return BinaryTemplate(budget, capacity, depths, parents, tuple(visible), first, sibling)


def binary_bfs_reference(candidate_ids, sorted_child_slots, budget: int, capacity: int = 48):
    """Build one host fixture from [H,K] IDs and [H,K,K] conditional slots."""
    template = binary_template(budget, capacity)
    tokens, selected = [0] * capacity, [0] * (capacity + 1)
    for node in range(1, budget + 1):
        parent = template.parents[node - 1]
        depth = template.depths[node - 1] - 1
        rank = 0 if node % 2 else 1
        slot = sorted_child_slots[depth][selected[parent]][rank]
        selected[node] = slot
        tokens[node - 1] = candidate_ids[depth][slot]
    return dict(
        tokens=tokens,
        depths=list(template.depths),
        parents=list(template.parents),
        num_nodes=budget,
        visibility=[list(row) for row in template.visibility],
        first_child=list(template.first_child),
        next_sibling=list(template.next_sibling),
    )
