import os, sys
sys.setrecursionlimit(10000)

def maximal(masks):
    kept = []
    for m in sorted(set(masks), key=int.bit_count, reverse=True):
        if m and not any(m | k == k for k in kept):
            kept.append(m)
    return kept

def solve_component(full, masks, cover, together):
    width = max(m.bit_count() for m in masks)
    left, best = full, 0
    while left:
        pick = max(masks, key=lambda s: (s & left).bit_count())
        left &= ~pick
        best += 1
    seen = {}
    def dfs(left, used):
        nonlocal best
        if not left:
            if used < best:
                best = used
            return
        slots = best - used - 1
        if slots < 0:
            return
        count = left.bit_count()
        if count > slots * width:
            return
        if seen.get(left, 99) <= used:
            return
        seen[left] = used
        # packing lower bound
        free, lower = left, 0
        while free:
            bit = free & -free
            free &= ~together[bit]
            lower += 1
            if lower > slots:
                return
        if slots <= 6:
            gains = sorted(((s & left).bit_count() for s in masks), reverse=True)
            if sum(gains[:slots]) < count:
                return
            min_gain = count - sum(gains[:slots - 1]) if slots else count + 1
        else:
            min_gain = 1
        # branch on uncovered element with fewest covering sets
        pivot, fewest = None, 999
        u = left
        while u:
            bit = u & -u
            c = len(cover[bit])
            if c < fewest:
                fewest, pivot = c, bit
                if c <= 2:
                    break
            u ^= bit
        choices = maximal(s & left for s in cover[pivot])
        for take in choices:
            if take.bit_count() < min_gain:
                break
            dfs(left ^ take, used + 1)
    dfs(full, 0)
    return best

def solve_one(U, masks):
    masks = maximal(masks)
    reqs = []
    for i in range(U):
        r = frozenset(j for j, s in enumerate(masks) if s >> i & 1)
        if not r:
            return -1
        reqs.append(r)
    # element dominance: keep only minimal requirement sets
    kept = []
    for r in sorted(set(reqs), key=len):
        if not any(old <= r for old in kept):
            kept.append(r)
    # rebuild masks over kept elements
    new_masks = []
    for j in range(len(masks)):
        m = 0
        for i, r in enumerate(kept):
            if j in r:
                m |= 1 << i
        new_masks.append(m)
    masks = maximal(new_masks)
    n = len(kept)
    cover, together = {}, {}
    for i in range(n):
        bit = 1 << i
        cover[bit] = [s for s in masks if s & bit]
        t = 0
        for s in cover[bit]:
            t |= s
        together[bit] = t
    remaining = (1 << n) - 1
    answer = 0
    while remaining:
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
        data = open(os.path.join(idir, name), "rb").read()
    else:
        name, data = "stdin.in", sys.stdin.buffer.read()
    nums = list(map(int, data.split()))
    pos = 0
    T = nums[pos] if nums else 0
    pos += 1
    out = []
    for _ in range(T):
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
        with open(os.path.join(odir, name[:-3] + ".out"), "w") as f:
            f.write(text)
    else:
        sys.stdout.write(text)

main()
