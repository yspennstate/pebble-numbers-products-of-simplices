"""Independent check of p(P) = c(P) = A/M for polytopes dual to products of simplices, and of p = c = min(m+, m-) for
d-polytopes with d+2 vertices (rows 64/65). Not built on the Codex construction:
 - LOWER: K random interior points; a max set with no vertex d-simplex containing two of them is found by ILP over the
   float incidence; the chosen set is then re-checked EXACTLY (Fractions): every chosen point is off every simplex
   boundary, and no nondegenerate vertex d-simplex contains two. That is a pebble set, so p(P) >= its size.
 - UPPER: pull from a vertex v of a largest group: the simplices conv(v, F) over facets F not containing v. Check
   EXACTLY that their volumes sum to vol(P) (vol(P) by coning the hull facets from an interior point), so they cover P
   and c(P) <= their number.  p <= c always (each simplex of a cover holds at most one pebble).
 - SEARCH: the ILP is also free to find a LARGER independent set than A/M on the samples; it must not.
usage: python3 indep_pc.py [K] [seed]"""
import itertools, random, sys
from fractions import Fraction as F
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.spatial import ConvexHull


def det_exact(rows):
    m = [list(map(F, r)) for r in rows]
    n, d = len(m), F(1)
    for c in range(n):
        p = next((r for r in range(c, n) if m[r][c] != 0), None)
        if p is None:
            return F(0)
        if p != c:
            m[c], m[p] = m[p], m[c]; d = -d
        d *= m[c][c]
        for r in range(c + 1, n):
            f = m[r][c] / m[c][c]
            if f:
                for k in range(c, n):
                    m[r][k] -= f * m[c][k]
    return d


def bary_exact(S, x):
    """barycentric coordinates of x in simplex S (list of d+1 points), exact"""
    d = len(x)
    base = S[0]
    A = [[F(S[j + 1][i]) - F(base[i]) for j in range(d)] for i in range(d)]
    b = [F(x[i]) - F(base[i]) for i in range(d)]
    D = det_exact(A)
    lam = []
    for j in range(d):
        Aj = [row[:j] + [b[i]] + row[j + 1:] for i, row in enumerate(A)]
        lam.append(det_exact(Aj) / D)
    return [1 - sum(lam)] + lam


def free_sum(ms, rng, R=1000, jit=60):
    d = sum(m - 1 for m in ms)
    V, groups, off = [], [], 0
    for m in ms:
        g = []
        for k in range(m):
            v = [0] * d
            if k < m - 1:
                v[off + k] = R
            else:
                for t in range(m - 1):
                    v[off + t] = -R // (m - 1)
            g.append(len(V)); V.append(v)
        groups.append(g); off += m - 1
    V = [[c + rng.randint(-jit, jit) for c in v] for v in V]
    return V, groups


def hull_facets(V):
    h = ConvexHull(np.array(V, float))
    fs = set()
    for s in h.simplices:
        fs.add(tuple(sorted(int(i) for i in s)))
    return h, sorted(fs)


def analyse(name, V, groups, expect, K, rng):
    n, d = len(V), len(V[0])
    h, facets = hull_facets(V)
    # combinatorial type check for products: every facet omits exactly one vertex of each group
    if groups:
        A = 1
        for g in groups:
            A *= len(g)
        ok = len(facets) == A and all(all(len(set(g) - set(f)) == 1 for g in groups) for f in facets)
        assert ok, (name, "not dual to the product", len(facets))
    simp = [S for S in itertools.combinations(range(n), d + 1)
            if det_exact([[V[S[j]][i] - V[S[0]][i] for j in range(1, d + 1)] for i in range(d)]) != 0]
    # samples: random rational convex combinations
    pts = []
    Vn = np.array(V, float)
    inv = {}
    for S in simp:
        M = np.vstack([Vn[list(S)].T, np.ones(d + 1)])
        inv[S] = np.linalg.inv(M)
    while len(pts) < K:
        w = [rng.random() ** 3 for _ in range(n)]
        s = sum(w)
        x = [F(round(sum(w[k] * V[k][i] for k in range(n)) / s * 1000), 1000) for i in range(d)]
        xf = np.array([float(c) for c in x] + [1.0])
        rows, amb = [], False
        for si, S in enumerate(simp):
            lam = inv[S] @ xf
            if np.min(np.abs(lam)) < 1e-7:
                amb = True; break
            if np.min(lam) > 0:
                rows.append(si)
        if not amb and rows:
            pts.append((x, rows))
    # ILP: max sum y, each simplex holds at most one chosen point
    import scipy.sparse as sp
    I, J = [], []
    for pi, (_, rows) in enumerate(pts):
        for si in rows:
            I.append(si); J.append(pi)
    Amat = sp.csr_matrix((np.ones(len(I)), (I, J)), shape=(len(simp), K))
    res = milp(-np.ones(K), constraints=LinearConstraint(Amat, -np.inf, 1), integrality=np.ones(K),
               bounds=Bounds(0, 1), options={"time_limit": 600})
    chosen = [pi for pi in range(K) if res.x is not None and res.x[pi] > 0.5]
    # exact re-check of the chosen set
    cnt = [0] * len(simp)
    for pi in chosen:
        x = pts[pi][0]
        inside = False
        for si, S in enumerate(simp):
            lam = bary_exact([V[k] for k in S], x)
            assert all(l != 0 for l in lam), "chosen point on a simplex boundary"
            if all(l > 0 for l in lam):
                cnt[si] += 1; inside = True
        assert inside, "chosen point is not interior to P"
    assert max(cnt) <= 1 and sum(cnt) >= len(chosen), "exact check: a simplex holds two chosen points"
    # upper bound: pulling triangulation from a vertex of a largest group (product case) or best vertex (general)
    def cone_vol(apex, faces):
        return sum(abs(det_exact([[V[f[j]][i] - V[apex][i] for j in range(d)] for i in range(d)])) for f in faces)
    cen = [F(sum(V[k][i] for k in range(n)), n) for i in range(d)]
    volP = sum(abs(det_exact([[F(V[f[j]][i]) - cen[i] for j in range(d)] for i in range(d)])) for f in facets)
    best = None
    for v in range(n):
        faces = [f for f in facets if v not in f]
        if cone_vol(v, faces) == volP and (best is None or len(faces) < best):
            best = len(faces)
    print(f"{name}: n {n} d {d} simplices {len(simp)} samples {K} | exact pebble set {len(chosen)} "
          f"(ILP status {res.status}) | pulling triangulation {best} | expected {expect} | "
          f"{'OK' if len(chosen) == best == expect else 'MISMATCH'}", flush=True)


def circuit_signs(V):
    n, d = len(V), len(V[0])
    # affine dependence: kernel of the (d+1) x n matrix [V^T; 1]
    M = [[F(V[k][i]) for k in range(n)] for i in range(d)] + [[F(1)] * n]
    # solve by exact elimination: null vector
    rows, cols = len(M), n
    m = [r[:] for r in M]
    piv, r = [], 0
    for c in range(cols):
        p = next((i for i in range(r, rows) if m[i][c] != 0), None)
        if p is None:
            continue
        m[r], m[p] = m[p], m[r]
        pv = m[r][c]
        m[r] = [x / pv for x in m[r]]
        for i in range(rows):
            if i != r and m[i][c] != 0:
                f = m[i][c]
                m[i] = [a - f * b for a, b in zip(m[i], m[r])]
        piv.append(c); r += 1
    free = [c for c in range(cols) if c not in piv]
    assert len(free) == 1
    z = [F(0)] * n
    z[free[0]] = F(1)
    for i, c in enumerate(piv):
        z[c] = -m[i][free[0]]
    return sum(1 for x in z if x > 0), sum(1 for x in z if x < 0)


if __name__ == "__main__":
    K = int(sys.argv[1]) if len(sys.argv) > 1 else 1500
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    rng = random.Random(seed)
    for ms in [(2, 2, 2), (2, 3), (3, 3), (2, 2, 3), (2, 4), (2, 2, 2, 2), (3, 4), (2, 3, 3), (3, 3, 3), (2, 2, 2, 2, 2)]:
        V, groups = free_sum(ms, rng)
        A = 1
        for m in ms:
            A *= m
        analyse("dual of prod " + "x".join(f"D{m-1}" for m in ms), V, groups, A // max(ms), K, rng)
    # d+2 vertices: random points in convex position, any sign pattern
    for d in (3, 4):
        for trial in range(4):
            while True:
                V = [[rng.randint(-1000, 1000) for _ in range(d)] for _ in range(d + 2)]
                try:
                    h = ConvexHull(np.array(V, float))
                except Exception:
                    continue
                if len(h.vertices) == d + 2:
                    break
            mp, mm = circuit_signs(V)
            analyse(f"d={d} with d+2 vertices, signs ({mp},{mm})", V, None, min(mp, mm), K, rng)
    # a pyramid over a quadrilateral: zero coefficient at the apex
    V = [[0, 0, 0], [1000, 0, 0], [1100, 900, 0], [-100, 1000, 0], [400, 300, 800]]
    mp, mm = circuit_signs(V)
    analyse(f"pyramid over quadrilateral, signs ({mp},{mm})", V, None, min(mp, mm), K, rng)
