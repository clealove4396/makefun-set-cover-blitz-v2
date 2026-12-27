"""Exact minimum set cover, per instance in a batch.

Method: bitmask reductions plus a decision search. Dominated subsets
are dropped, then element dominance keeps only elements whose family
of covering subsets is minimal (covering those automatically covers
the rest), and the reduced instance splits into connected components
that are solved independently. Each component gets a greedy upper
bound (three deterministic tie-breaking variants, plus greedy seeded
with each subset covering the rarest element and reverse-deleted)
and lower bounds from a packing of elements no two of which share a
subset and from the largest subset sizes. The exact answer is found
by testing coverability with k subsets for k from the lower bound
upward: a depth-first search branching on the uncovered element with
the fewest covering subsets, pruned by the packing bound, by a
capacity bound (remaining elements against the largest gains
available in the slots left), and by memoising remaining masks
already shown uncoverable with a given number of slots. Gains of all
subsets against a remaining mask are computed together by packing
one byte per subset into a big integer and summing per-element
packed vectors through 6-bit chunk tables. The first k that succeeds
is the exact minimum; if none below the greedy bound succeeds, the
greedy bound is the minimum.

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
        if m:
            for k in kept:
                if m | k == k:
                    break
            else:
                kept.append(m)
    return kept


def solve_component(full, masks, cover, together):
    sizes = [s.bit_count() for s in masks]
    width = max(sizes)
    count_full = full.bit_count()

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

    # Greedy upper bound (largest gain first).
    left, best = full, 0
    while left:
        pick, bg = None, -1
        for s in masks:
            gain = (s & left).bit_count()
            if gain > bg:
                pick, bg = s, gain
        left &= ~pick
        best += 1
    # Lower bounds: packing, and fewest largest subsets whose sizes
    # could cover the component (root capacity bound).
    lower = packing_lb(full, best)
    if lower < best:
        acc = 0
        for k, sz in enumerate(sorted(sizes, reverse=True), 1):
            acc += sz
            if acc >= count_full:
                if k > lower:
                    lower = k
                break
    if lower >= best:
        return best

    nm = len(masks)
    # Packed gain vectors: byte j of the sum counts how many elements
    # of the remaining mask subset j covers. Only safe while gains
    # fit in a byte and the packed integers stay modest; otherwise
    # gains fall back to per-subset bit counts.
    tables = None
    if width < 250 and nm <= 256:
        nbits = full.bit_length()
        packed = [0] * nbits
        for j, s in enumerate(masks):
            bj = 1 << (8 * j)
            u = s
            while u:
                bit = u & -u
                packed[bit.bit_length() - 1] += bj
                u ^= bit
        packed += [0] * (-nbits % 6)
        tables = []
        for base in range(0, nbits, 6):
            tab = [0] * 64
            for v in range(1, 64):
                bit = v & -v
                tab[v] = tab[v ^ bit] + packed[base + bit.bit_length() - 1]
            tables.append(tab)

    tabs7 = None
    if tables is not None and len(tables) <= 7:
        tabs7 = tuple(tables + [[0] * 64] * (7 - len(tables)))

    def gains_bytes(left):
        g = 0
        u = left
        for tab in tables:
            g += tab[u & 63]
            u >>= 6
        return g.to_bytes(nm, "little")

    def greedy_pick(left):
        """Subset with the largest gain against left."""
        if tables is not None:
            gb = gains_bytes(left)
            return masks[gb.index(max(gb))]
        return max(masks, key=lambda s: (s & left).bit_count())

    # Two more greedy tie-breaking variants.
    for mode in (1, 2):
        left, count = full, 0
        while left:
            if tables is not None:
                gb = gains_bytes(left)
                pick, bg, bs = None, 0, 1
                for j, gain in enumerate(gb):
                    sz = sizes[j]
                    if mode == 1:
                        better = gain > bg or (gain == bg and sz < bs)
                    else:
                        better = gain * gain * bs > bg * bg * sz
                    if better:
                        pick, bg, bs = masks[j], gain, sz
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
            if count >= best:
                break
        if count < best:
            best = count
            if best <= lower:
                return best
    # Greedy seeded with each subset covering the rarest element of
    # the component, with reverse-delete of redundant picks. A tighter
    # upper bound shrinks the range of k the decision search must try.
    rarest = (full & -full).bit_length() - 1
    nbits = full.bit_length()
    for seed in cover[rarest]:
        left, picks = full & ~seed, [seed]
        while left:
            pick = greedy_pick(left)
            picks.append(pick)
            left &= ~pick
        counts = [0] * nbits
        for p in picks:
            u = p & full
            while u:
                bit = u & -u
                counts[bit.bit_length() - 1] += 1
                u ^= bit
        kept = 0
        for p in reversed(picks):
            u, redundant = p & full, True
            while u:
                bit = u & -u
                if counts[bit.bit_length() - 1] < 2:
                    redundant = False
                    break
                u ^= bit
            if redundant:
                u = p & full
                while u:
                    bit = u & -u
                    counts[bit.bit_length() - 1] -= 1
                    u ^= bit
            else:
                kept += 1
        if kept < best:
            best = kept
            if best <= lower:
                return best
    seen = {}  # remaining mask -> most slots already shown uncoverable

    def dfs(left, slots, count, cover=cover, together=together,
            seen=seen, tables=tables, tabs7=tabs7, nm=nm,
            width=width, masks=masks):
        if not left:
            return True
        if slots <= 0 or count > slots * width:
            return False
        prev = seen.get(left, -1)
        if prev >= slots:
            return False
        free, pack = left, 0
        while free:
            bit = free & -free
            free &= ~together[bit.bit_length() - 1]
            pack += 1
            if pack > slots:
                seen[left] = slots
                return False
        if slots <= 6:
            if tabs7 is not None:
                t0, t1, t2, t3, t4, t5, t6 = tabs7
                g = (t0[left & 63] + t1[(left >> 6) & 63]
                     + t2[(left >> 12) & 63] + t3[(left >> 18) & 63]
                     + t4[(left >> 24) & 63] + t5[(left >> 30) & 63]
                     + t6[(left >> 36) & 63])
                gains = sorted(g.to_bytes(nm, "little"))
            elif tables is not None:
                g, u = 0, left
                for tab in tables:
                    g += tab[u & 63]
                    u >>= 6
                gains = sorted(g.to_bytes(nm, "little"))
            else:
                gains = sorted((s & left).bit_count() for s in masks)
            top = sum(gains[-slots:])
            if top < count:
                seen[left] = slots
                return False
            if slots == 1:
                return True
            min_gain = count - top + (gains[-slots] if nm >= slots
                                      else gains[0])
            if min_gain < 1:
                min_gain = 1
        else:
            min_gain = 1
        # Lowest set bit: an uncovered element with the fewest
        # covering subsets (elements are renumbered by frequency).
        pivot = (left & -left).bit_length() - 1
        takes = [((t := s & left).bit_count(), t) for s in cover[pivot]]
        takes.sort(reverse=True)
        kept = []
        for gain, take in takes:
            if gain < min_gain:
                break
            for k in kept:
                if take | k == k:
                    break
            else:
                kept.append(take)
                if dfs(left ^ take, slots - 1, count - gain):
                    return True
        if prev < slots:
            seen[left] = slots
        return False

    for k in range(lower, best):
        if dfs(full, k, count_full):
            return k
    return best


def solve_one(U, masks):
    if U == 0:
        return 0
    masks = maximal(masks)
    # Covering family of each element, as a bitmask over subsets.
    reqs = [0] * U
    for j, s in enumerate(masks):
        bj = 1 << j
        u = s
        while u:
            bit = u & -u
            e = bit.bit_length() - 1
            if e < U:
                reqs[e] |= bj
            u ^= bit
    if 0 in reqs:
        return -1
    # Element dominance: keep only minimal covering families. If every
    # kept element is covered, any dropped element is covered too,
    # because some kept element's family is a subset of its family.
    kept = []
    for r in sorted(set(reqs), key=int.bit_count):
        for old in kept:
            if old | r == r:
                break
        else:
            kept.append(r)
    # Rebuild masks over the kept elements.
    new_masks = [0] * len(masks)
    for i, r in enumerate(kept):
        bi = 1 << i
        u = r
        while u:
            bit = u & -u
            new_masks[bit.bit_length() - 1] |= bi
            u ^= bit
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
    cover = [[] for _ in range(n)]
    together = [0] * n
    for s in masks:
        m, u = 0, s
        while u:
            bit = u & -u
            m |= 1 << remap[bit.bit_length() - 1]
            u ^= bit
        renumbered.append(m)
        u = m
        while u:
            bit = u & -u
            e = bit.bit_length() - 1
            cover[e].append(m)
            together[e] |= m
            u ^= bit
    masks = renumbered
    remaining = (1 << n) - 1
    answer = 0
    while remaining:
        # Connected component of the lowest remaining element: elements
        # linked by sharing a subset. Components are independent.
        seed = (remaining & -remaining).bit_length() - 1
        part = 1 << seed
        stack = [seed]
        pool_seen = set()
        while stack:
            e = stack.pop()
            for s in cover[e]:
                if s not in pool_seen:
                    pool_seen.add(s)
                    new = s & ~part
                    part |= s
                    while new:
                        bit = new & -new
                        stack.append(bit.bit_length() - 1)
                        new ^= bit
        pool = [s for s in masks if s in pool_seen]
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
