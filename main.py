"""Exact minimum set cover, per instance in a batch.

Method: bitmask reductions plus a decision search. Dominated subsets
are dropped, then element dominance keeps only elements whose family
of covering subsets is minimal (covering those automatically covers
the rest), and the reduced instance splits into connected components
that are solved independently. Each component gets a greedy upper
bound (three deterministic tie-breaking variants) and a packing lower
bound (a maximal set of elements no two of which share a subset, so
each needs its own subset). The exact answer is found by testing
coverability with k subsets for k from the lower bound upward: a
depth-first search branching on the uncovered element with the fewest
covering subsets, pruned by the packing bound, by a capacity bound
(remaining elements against the largest gains available in the slots
left), and by memoising remaining masks already shown uncoverable
with a given number of slots. The first k that succeeds is the exact
minimum; if none below the greedy bound succeeds, the greedy bound is
the minimum.

Input: the single file in the input directory holds T instances; each
is a line "U M" followed by M subset lines "k e1 ... ek". One answer
line per instance (fewest subsets, or -1 if uncoverable) is written
to the matching file in the output directory.
"""

import os
import sys

sys.setrecursionlimit(10000)


def maximal(masks):
    """Drop empty masks and masks contained in another kept mask."""
    kept = []
    for m in sorted(set(masks), key=int.bit_count, reverse=True):
        if m and not any(m | k == k for k in kept):
            kept.append(m)
    return kept


def solve_component(full, masks, cover, together):
    width = max(m.bit_count() for m in masks)
    # Greedy upper bound, three deterministic tie-breaking variants.
    best = None
    for mode in range(3):
        left, count = full, 0
        while left:
            if mode == 0:
                pick = max(masks, key=lambda s: (s & left).bit_count())
            elif mode == 1:
                pick = max(masks,
                           key=lambda s: ((s & left).bit_count(),
                                          -s.bit_count()))
            else:
                pick = max(masks,
                           key=lambda s: (s & left).bit_count() ** 2
                           / s.bit_count())
            left &= ~pick
            count += 1
        if best is None or count < best:
            best = count

    def packing_lb(left, slots):
        """Elements pairwise sharing no subset; each needs its own."""
        free, lower = left, 0
        while free:
            bit = free & -free
            free &= ~together[bit.bit_length() - 1]
            lower += 1
            if lower > slots:
                return lower
        return lower

    lower = max(packing_lb(full, best), -(-full.bit_count() // width))
    if lower >= best:
        return best
    # Greedy seeded with each subset covering the rarest element of
    # the component, with reverse-delete of redundant picks. A tighter
    # upper bound shrinks the range of k the decision search must try.
    rarest = (full & -full).bit_length() - 1
    for seed in cover[rarest]:
        left, picks = full & ~seed, [seed]
        while left:
            pick = max(masks, key=lambda s: (s & left).bit_count())
            picks.append(pick)
            left &= ~pick
        i = len(picks) - 1
        while i >= 0:
            rest = 0
            for j, p in enumerate(picks):
                if j != i:
                    rest |= p
            if rest & full == full:
                picks.pop(i)
            i -= 1
        if len(picks) < best:
            best = len(picks)
            if best <= lower:
                return best
    seen = {}  # remaining mask -> most slots already shown uncoverable

    def dfs(left, slots):
        if not left:
            return True
        if slots <= 0:
            return False
        count = left.bit_count()
        if count > slots * width:
            return False
        if seen.get(left, -1) >= slots:
            return False
        if packing_lb(left, slots) > slots:
            seen[left] = slots
            return False
        if slots <= 6:
            gains = sorted(((s & left).bit_count() for s in masks),
                           reverse=True)
            if sum(gains[:slots]) < count:
                seen[left] = slots
                return False
            min_gain = count - sum(gains[:slots - 1])
        else:
            min_gain = 1
        # Lowest set bit: an uncovered element with the fewest
        # covering subsets (elements are renumbered by frequency).
        pivot = (left & -left).bit_length() - 1
        for take in maximal(s & left for s in cover[pivot]):
            if take.bit_count() < min_gain:
                break
            if dfs(left ^ take, slots - 1):
                return True
        if seen.get(left, -1) < slots:
            seen[left] = slots
        return False

    for k in range(lower, best):
        if dfs(full, k):
            return k
    return best


def solve_one(U, masks):
    masks = maximal(masks)
    reqs = []
    for i in range(U):
        r = frozenset(j for j, s in enumerate(masks) if s >> i & 1)
        if not r:
            return -1
        reqs.append(r)
    # Element dominance: keep only minimal covering families. If every
    # kept element is covered, any dropped element is covered too,
    # because some kept element's family is a subset of its family.
    kept = []
    for r in sorted(set(reqs), key=len):
        if not any(old <= r for old in kept):
            kept.append(r)
    # Rebuild masks over the kept elements.
    new_masks = []
    for j in range(len(masks)):
        m = 0
        for i, r in enumerate(kept):
            if j in r:
                m |= 1 << i
        new_masks.append(m)
    masks = maximal(new_masks)
    n = len(kept)
    # Renumber elements by increasing covering frequency. Covering
    # families never change during the search (branching only removes
    # covered elements), so the lowest set bit of a remaining mask is
    # always an uncovered element with the fewest covering subsets.
    freq = [0] * n
    for s in masks:
        u = s
        while u:
            bit = u & -u
            freq[bit.bit_length() - 1] += 1
            u ^= bit
    remap = [0] * n
    for new_i, old_i in enumerate(sorted(range(n), key=freq.__getitem__)):
        remap[old_i] = new_i
    renumbered = []
    for s in masks:
        m, u = 0, s
        while u:
            bit = u & -u
            m |= 1 << remap[bit.bit_length() - 1]
            u ^= bit
        renumbered.append(m)
    masks = renumbered
    cover, together = [], []
    for i in range(n):
        bit = 1 << i
        lst = [s for s in masks if s & bit]
        cover.append(lst)
        t = 0
        for s in lst:
            t |= s
        together.append(t)
    remaining = (1 << n) - 1
    answer = 0
    while remaining:
        # Connected component of the lowest remaining element: elements
        # linked by sharing a subset. Components are independent.
        part = remaining & -remaining
        while True:
            expanded = part
            for s in masks:
                if s & part:
                    expanded |= s
            if expanded == part:
                break
            part = expanded
        pool = [s for s in masks if s & part]
        answer += solve_component(part, pool, cover, together)
        remaining ^= part
    return answer


def main():
    idir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    odir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    try:
        names = [n for n in os.listdir(idir) if n.endswith(".in")]
    except OSError:
        names = []
    if names:
        name = names[0]
        with open(os.path.join(idir, name), "rb") as fh:
            data = fh.read()
    else:
        name, data = "stdin.in", sys.stdin.buffer.read()
    nums = list(map(int, data.split()))
    pos = 0
    total = nums[pos] if nums else 0
    pos += 1
    out = []
    for _ in range(total):
        U, M = nums[pos], nums[pos + 1]
        pos += 2
        masks = []
        for _ in range(M):
            k = nums[pos]
            pos += 1
            m = 0
            for e in nums[pos:pos + k]:
                m |= 1 << e
            pos += k
            masks.append(m)
        out.append(str(solve_one(U, masks)))
    text = "\n".join(out) + ("\n" if out else "")
    if names:
        with open(os.path.join(odir, name[:-3] + ".out"), "w") as fh:
            fh.write(text)
    else:
        sys.stdout.write(text)


main()
