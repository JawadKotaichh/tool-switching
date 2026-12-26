"""Exact comparison of job/tool incidence structures.

A matrix is a bipartite graph whose job and tool sides must never be swapped.
Hashes only group candidates. Equality always comes from an exact bijection that
is checked edge by edge.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from hashlib import blake2b

from .common import require


def reduced(matrix):
    """Drop unused tools. Benchmark files themselves are never changed."""
    used = [t for t in range(len(matrix[0])) if any(row[t] for row in matrix)]
    return [[row[t] for t in used] for row in matrix]


def used_tools(matrix):
    return sum(any(column) for column in zip(*matrix))


def adjacency(matrix):
    jobs, tools = len(matrix), len(matrix[0]) if matrix else 0
    edges = [[] for _ in range(jobs + tools)]
    for j, row in enumerate(matrix):
        for t, value in enumerate(row):
            if value:
                edges[j].append(jobs + t)
                edges[jobs + t].append(j)
    return edges


def signature(matrix):
    """Weisfeiler-Lehman hash: equal for isomorphic matrices, not a proof of isomorphism."""
    edges = adjacency(matrix)
    jobs = len(matrix)

    def name(value):
        return blake2b(repr(value).encode(), digest_size=16).hexdigest()

    colors = [name(("job" if v < jobs else "tool", len(edges[v]))) for v in range(len(edges))]
    classes = len(set(colors))
    while True:
        colors = [name((colors[v], sorted(colors[u] for u in edges[v]))) for v in range(len(edges))]
        if len(set(colors)) == classes:
            break
        classes = len(set(colors))
    return name((jobs, len(edges) - jobs, sorted(colors)))


def _refine(left, right, a, b):
    """Refine both colorings together. None means the color counts differ."""
    count = len(set(a))
    while True:
        a_keys = [(a[v], tuple(sorted(a[u] for u in left[v]))) for v in range(len(left))]
        b_keys = [(b[v], tuple(sorted(b[u] for u in right[v]))) for v in range(len(right))]
        if Counter(a_keys) != Counter(b_keys):
            return None
        names = {key: i for i, key in enumerate(sorted(set(a_keys)))}
        a, b = [names[key] for key in a_keys], [names[key] for key in b_keys]
        if len(names) == count:
            return a, b
        count = len(names)


def isomorphism(first, second):
    """Return a verified (job map, tool map), or None when no bijection exists."""
    jobs, tools = len(first), len(first[0])
    if (jobs, tools) != (len(second), len(second[0])):
        return None
    left, right = adjacency(first), adjacency(second)

    def search(a, b):
        refined = _refine(left, right, a, b)
        if refined is None:
            return None
        a, b = refined
        cells = defaultdict(list)
        for v, color in enumerate(a):
            cells[color].append(v)
        open_cells = [(len(cell), cell[0], color) for color, cell in cells.items() if len(cell) > 1]
        if not open_cells:
            target = {color: v for v, color in enumerate(b)}
            return [target[color] for color in a]
        _, pivot, color = min(open_cells)
        fresh = len(cells)
        a = a.copy()
        a[pivot] = fresh
        for candidate in range(len(b)):
            if b[candidate] == color:
                trial = b.copy()
                trial[candidate] = fresh
                found = search(a, trial)
                if found is not None:
                    return found
        return None

    side = [0] * jobs + [1] * tools
    mapping = search(side, side.copy())
    if mapping is None:
        return None
    job_map, tool_map = mapping[:jobs], [v - jobs for v in mapping[jobs:]]
    require(sorted(job_map) == list(range(jobs)) and sorted(tool_map) == list(range(tools))
            and all(first[j][t] == second[job_map[j]][tool_map[t]] for j in range(jobs) for t in range(tools)),
            "Isomorphism search returned an invalid bijection")
    return job_map, tool_map


def same_structure(first, second, *, capacity=False, dimensions=False):
    """Compare two (matrix, C) pairs at the requested level."""
    (a, c1), (b, c2) = first, second
    if capacity and c1 != c2:
        return False
    if dimensions:
        return isomorphism(a, b) is not None
    return isomorphism(reduced(a), reduced(b)) is not None


def group(records):
    """Map each ID to the smallest ID with the same reduced structure, ignoring C.

    ``records`` holds (instance_id, matrix) pairs.
    """
    buckets = defaultdict(list)
    for instance_id, matrix in sorted(records, key=lambda item: item[0]):
        small = reduced(matrix)
        classes = buckets[signature(small)]
        for representative, members in classes:
            if isomorphism(representative, small) is not None:
                members.append(instance_id)
                break
        else:
            classes.append((small, [instance_id]))
    return {member: members[0] for classes in buckets.values() for _, members in classes for member in members}
