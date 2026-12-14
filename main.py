"""Exact minimum vertex cover for batches of small graphs (N <= 40).

Minimum vertex cover = N - maximum independent set. MIS is solved with
bitmask branch-and-bound: degree-0/1/2 reductions, component splitting,
max-degree branching, a greedy clique-cover upper bound, and memoisation.
"""
import os
import sys


def solve_graph(n, adj):
    memo = {}

    def popcount(x):
        return bin(x).count("1")

    def clique_cover_bound(p):
        # Greedy partition of p into cliques; the number of cliques bounds MIS.
        k = 0
        while p:
            low = p & -p
            v = low.bit_length() - 1
            cand = p & adj[v]
            p ^= low
            while cand:
                lw = cand & -cand
                u = lw.bit_length() - 1
                p ^= lw
                cand &= adj[u]
            k += 1
            p &= ~0  # no-op, keeps intent explicit
        return k

    def mis(p):
        if not p:
            return 0
        hit = memo.get(p)
        if hit is not None:
            return hit
        orig = p
        taken = 0
        # Reductions until stable.
        changed = True
        while changed and p:
            changed = False
            q = p
            while q:
                low = q & -q
                q ^= low
                if not (p & low):
                    continue
                v = low.bit_length() - 1
                nb = adj[v] & p
                if not nb:
                    p ^= low
                    taken += 1
                    changed = True
                elif not (nb & (nb - 1)):
                    p &= ~(low | nb)
                    taken += 1
                    changed = True
                else:
                    rest = nb & (nb - 1)
                    if not (rest & (rest - 1)):
                        # degree 2: take v if its two neighbours are adjacent
                        a = (nb & -nb).bit_length() - 1
                        if adj[a] & rest:
                            p &= ~(low | nb)
                            taken += 1
                            changed = True
        if not p:
            memo[orig] = taken
            return taken
        # Component containing the lowest vertex.
        low = p & -p
        comp = low
        frontier = low
        while frontier:
            nxt = 0
            f = frontier
            while f:
                lw = f & -f
                f ^= lw
                nxt |= adj[lw.bit_length() - 1]
            nxt &= p & ~comp
            comp |= nxt
            frontier = nxt
        if comp != p:
            res = taken + mis(comp) + mis(p & ~comp)
            memo[orig] = res
            return res
        # Connected: branch on max-degree vertex.
        best_v = -1
        best_d = -1
        q = p
        while q:
            lw = q & -q
            q ^= lw
            v = lw.bit_length() - 1
            d = popcount(adj[v] & p)
            if d > best_d:
                best_d = d
                best_v = v
        if best_d <= 2:
            # Every vertex has degree exactly 2: a cycle.
            res = taken + popcount(p) // 2
            memo[orig] = res
            return res
        bit = 1 << best_v
        with_v = 1 + mis(p & ~(bit | adj[best_v]))
        rest = p & ~bit
        # Cheap size bound first, then the greedy clique-cover bound.
        if popcount(rest) <= with_v or clique_cover_bound(rest) <= with_v:
            without_v = 0
        else:
            without_v = mis(rest)
        res = taken + (with_v if with_v >= without_v else without_v)
        memo[orig] = res
        return res

    return n - mis((1 << n) - 1)


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    names = sorted(os.listdir(in_dir))
    ins = [x for x in names if x.endswith(".in")]
    name = ins[0] if ins else names[0]
    ident = name[:-3] if name.endswith(".in") else name
    with open(os.path.join(in_dir, name), "rb") as fh:
        data = fh.read().split()
    vals = list(map(int, data))
    t = vals[0]
    pos = 1
    out = []
    sys.setrecursionlimit(10000)
    for _ in range(t):
        n = vals[pos]
        m = vals[pos + 1]
        pos += 2
        # n + 1 slots accept 0- or 1-based labels: the unused extra slot is
        # an isolated vertex, always in the MIS, so it cancels out of the cover.
        adj = [0] * (n + 1)
        for _ in range(m):
            u = vals[pos]
            v = vals[pos + 1]
            pos += 2
            if u != v:
                adj[u] |= 1 << v
                adj[v] |= 1 << u
        out.append(str(solve_graph(n + 1, adj)))
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, ident + ".out"), "w") as fh:
        fh.write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
