"""Second independent check for rows 64/65 (uses only indep_pc.py helpers, not the Codex scripts).
 (a) c >= A/M directly: min-cover ILP over K random interior samples (a cover of P covers every sample).
 (b) enumerate ALL sample-covers of size A/M (ILP + no-good cuts); check each one is a partition of the facet grid
     into full lines of maximal length, and count them. Claims: unique largest group -> 1; geometric free sums
     (no jitter) -> every maximal-line partition (2 for D2xD2, 9 for D1^3, 21 for D2^3).
 (c) realizations far from the free sum (vertex jitter up to 35 pct of the radius, combinatorial type asserted).
 (d) free joins: pentagon * segment (expect 3), square * square (expect 4), triangle * hexagon? (expect 1*4 = 4).
usage: python3 indep_pc2.py K seed"""
import itertools, random, sys, math
from fractions import Fraction as F
import numpy as np
import scipy.sparse as sp
from scipy.optimize import milp, LinearConstraint, Bounds
from indep_pc import det_exact, free_sum, hull_facets


def incidence(V, K, rng):
    n, d = len(V), len(V[0])
    simp = [S for S in itertools.combinations(range(n), d + 1)
            if det_exact([[V[S[j]][i] - V[S[0]][i] for j in range(1, d + 1)] for i in range(d)]) != 0]
    Vn = np.array(V, float)
    inv = [np.linalg.inv(np.vstack([Vn[list(S)].T, np.ones(d + 1)])) for S in simp]
    cols = []
    _, facets = hull_facets(V)
    # half the samples uniform-ish, half near facet barycentres (pushed slightly inward)
    cen = Vn.mean(axis=0)
    while len(cols) < K:
        if rng.random() < 0.5:
            w = np.array([rng.random() ** 3 for _ in range(n)]); x = w @ Vn / w.sum()
        else:
            f = facets[rng.randrange(len(facets))]
            w = np.array([rng.random() + 0.05 for _ in f]); y = w @ Vn[list(f)] / w.sum()
            x = y + (cen - y) * rng.uniform(1e-4, 0.05)
        xf = np.append(x, 1.0)
        rows, amb = [], False
        for si in range(len(simp)):
            lam = inv[si] @ xf
            if np.min(np.abs(lam)) < 1e-9:
                amb = True; break
            if np.min(lam) > 0:
                rows.append(si)
        if not amb and rows:
            cols.append(rows)
    I = [si for rows in cols for si in rows]
    J = [pi for pi, rows in enumerate(cols) for _ in rows]
    Mat = sp.csr_matrix((np.ones(len(I)), (J, I)), shape=(K, len(simp)))   # samples x simplices
    return simp, facets, Mat


def min_cover(Mat, ns, extra=()):
    cons = [LinearConstraint(Mat, 1, np.inf)] + list(extra)
    r = milp(np.ones(ns), constraints=cons, integrality=np.ones(ns), bounds=Bounds(0, 1), options={"time_limit": 900})
    if r.status != 0:
        return None
    return [i for i in range(ns) if r.x[i] > 0.5]


def all_min_covers(Mat, ns, size, cap=400):
    sols, cuts = [], []
    while len(sols) < cap:
        fix = LinearConstraint(np.ones((1, ns)), size, size)
        s = min_cover(Mat, ns, [fix] + cuts)
        if s is None:
            break
        sols.append(s)
        row = np.zeros((1, ns)); row[0, s] = 1
        cuts.append(LinearConstraint(row, -np.inf, size - 1))
    return sols


def grid_partition(cover, simp, groups):
    """cover is a partition of the facet grid into full maximal lines?  each simplex = one vertex omitted from a
    group of maximal size? -> it contains the facets of one line; the lines must partition the grid"""
    M = max(len(g) for g in groups)
    gid = {}
    for gi, g in enumerate(groups):
        for v in g:
            gid[v] = gi
    seen = set()
    for si in cover:
        S = set(simp[si])
        missing = [v for v in range(sum(len(g) for g in groups)) if v not in S]
        # a simplex holding a full line omits one vertex in every group but one, which it holds whole
        full = [gi for gi, g in enumerate(groups) if set(g) <= S]
        if len(full) != 1 or len(groups[full[0]]) != M or len(missing) != len(groups) - 1:
            return False
        if any(sum(1 for v in missing if gid[v] == gi) != 1 for gi in range(len(groups)) if gi != full[0]):
            return False
        line = []
        for k in groups[full[0]]:
            line.append(frozenset(missing + [k]))
        for f in line:
            if f in seen:
                return False
            seen.add(f)
    A = 1
    for g in groups:
        A *= len(g)
    return len(seen) == A


def realize(ms, rng, jit):
    while True:
        V, groups = free_sum(ms, rng, jit=jit)
        _, facets = hull_facets(V)
        A = 1
        for m in ms:
            A *= m
        if len(facets) == A and all(all(len(set(g) - set(f)) == 1 for g in groups) for f in facets) \
                and len({tuple(v) for v in V}) == len(V):
            try:
                import scipy.spatial
                if len(scipy.spatial.ConvexHull(np.array(V, float)).vertices) == len(V):
                    return V, groups
            except Exception:
                pass


def report(name, V, groups, expect, K, rng, count=True):
    simp, facets, Mat = incidence(V, K, rng)
    c = min_cover(Mat, len(simp))
    line = f"{name}: simplices {len(simp)} samples {K} | min sample-cover {len(c)} (expect {expect})"
    if count:
        sols = all_min_covers(Mat, len(simp), expect)
        np_ = sum(grid_partition(s, simp, groups) for s in sols) if groups else None
        line += f" | sample-covers of size {expect}: {len(sols)}" + (f", of which grid partitions {np_}" if groups else "")
    print(line, flush=True)


if __name__ == "__main__":
    K = int(sys.argv[1]); rng = random.Random(int(sys.argv[2]))
    # geometric free sums, no jitter
    for ms in [(2, 3), (3, 3), (2, 2, 2), (2, 2, 3), (3, 3, 3)]:
        V, groups = free_sum(ms, rng, jit=0)
        A = 1
        for m in ms:
            A *= m
        report("free sum " + "x".join(map(str, ms)), V, groups, A // max(ms), K, rng)
    # far realizations
    for ms in [(2, 2, 2), (3, 3), (2, 2, 3), (2, 2, 2, 2)]:
        for t in range(2):
            V, groups = realize(ms, rng, 350)
            A = 1
            for m in ms:
                A *= m
            report("far realization " + "x".join(map(str, ms)) + f" #{t}", V, groups, A // max(ms), K, rng)
    # free joins: A in coordinates (x1,x2,...) at last coords 0; B in further coordinates at height 1 in an extra axis
    def join(PA, PB):
        da, db = len(PA[0]), len(PB[0])
        V = [list(a) + [0] * db + [0] for a in PA] + [[0] * da + list(b) + [1000] for b in PB]
        return V
    pent = [[round(1000 * math.cos(2 * math.pi * k / 5 + 0.1)), round(1000 * math.sin(2 * math.pi * k / 5 + 0.1))] for k in range(5)]
    seg = [[-1000], [1000]]
    sq = [[1000, 37], [-23, 1000], [-1000, 11], [5, -1000]]
    hexa = [[round(1000 * math.cos(2 * math.pi * k / 6 + 0.2)), round(1000 * math.sin(2 * math.pi * k / 6 + 0.2))] for k in range(6)]
    tri = [[1000, 0], [-500, 870], [-500, -870]]
    report("join pentagon*segment", join(pent, seg), None, 3, K, rng, count=False)
    report("join square*square", join(sq, sq), None, 4, K, rng, count=False)
    report("join triangle*hexagon", join(tri, hexa), None, 4, K, rng, count=False)
