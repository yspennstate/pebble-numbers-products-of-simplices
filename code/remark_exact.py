"""Exact support for Remark 3.5: on one generic realization of type (2,2,2) and one of type (2,2,2,2), enumerate every
partition of the facet grid {0,1}^r into lines (perfect matchings of the r-cube), and for every partition that fails to
cover, exhibit a point of P covered by none of its simplices, checked in exact rational arithmetic.
The number of partitions without such a point is an upper bound for the number of minimum covers.
usage: python3 remark_exact.py SEED"""
import itertools, random, sys
from fractions import Fraction as F
import numpy as np
from indep_pc import det_exact, bary_exact, hull_facets
from indep_pc2 import realize


def matchings(r):
    verts = list(itertools.product((0, 1), repeat=r))
    idx = {v: i for i, v in enumerate(verts)}
    out = []
    def rec(used, cur):
        free = [v for v in verts if v not in used]
        if not free:
            out.append(list(cur)); return
        v = free[0]
        for i in range(r):
            w = list(v); w[i] ^= 1; w = tuple(w)
            if w not in used:
                rec(used | {v, w}, cur + [(v, i)])
    rec(frozenset(), [])
    return out


def simplex_of(edge, groups):
    v, i = edge                      # line through grid point v in direction i
    # sigma_ell: all vertices except, for each group j != i, the omitted vertex g_j = groups[j][v[j]]
    omit = {groups[j][v[j]] for j in range(len(groups)) if j != i}
    n = sum(len(g) for g in groups)
    return [k for k in range(n) if k not in omit]


def run(r, seed):
    rng = random.Random(seed)
    V, groups = realize((2,) * r, rng, 350)
    d = len(V[0])
    Vn = np.array(V, float)
    # candidate points: many random interior rational points
    pts = []
    for _ in range(20000):
        w = [rng.random() ** 2 for _ in V]; s = sum(w)
        pts.append([F(round(sum(w[k] * V[k][c] for k in range(len(V))) / s * 1000), 1000) for c in range(d)])
    def inside_exact(S, x):
        lam = bary_exact([V[k] for k in S], x)
        return all(l >= 0 for l in lam)
    # interior of P: strictly inside some simplex of P
    simplices = [S for S in itertools.combinations(range(len(V)), d + 1)
                 if det_exact([[V[S[j]][c] - V[S[0]][c] for j in range(1, d + 1)] for c in range(d)]) != 0]
    inv = {S: np.linalg.inv(np.vstack([Vn[list(S)].T, np.ones(d + 1)])) for S in simplices}
    M = matchings(r)
    good = 0
    for m in M:
        sims = [tuple(simplex_of(e, groups)) for e in m]
        witness = None
        for x in pts:
            xf = np.array([float(c) for c in x] + [1.0])
            if any(np.min(inv[S] @ xf) > 1e-9 for S in sims):
                continue
            # float says uncovered: confirm exactly that x is in P and in none of the partition's simplices
            if any(all(l > 0 for l in bary_exact([V[k] for k in S], x)) for S in simplices) and \
                    not any(inside_exact(S, x) for S in sims):
                witness = x; break
        if witness is None:
            good += 1
    print(f"type (2^{r}) seed {seed}: partitions {len(M)}, with an exact uncovered point {len(M) - good}, "
          f"so at most {good} minimum covers; vertices {V}", flush=True)


if __name__ == "__main__":
    seed = int(sys.argv[1])
    run(3, seed)
    run(4, seed)
