# Pebble numbers and simplicial covers of polytopes dual to products of simplices

Yitzchak Shmalo, December 2026.

DOI: https://doi.org/10.5281/zenodo.25175311

De Loera, Peterson and Su defined the pebble number p(P) and the covering number c(P) of a convex polytope P and asked
what these numbers are for specific polytopes. The paper shows that p(P) = c(P) = m_1 ... m_r / max_i m_i for every
polytope whose face lattice is dual to that of a product of simplices of dimensions m_1 - 1, ..., m_r - 1, in every
realization, and describes all covers of this size. For a d-dimensional cross-polytope the value is 2^(d-1). Every
d-polytope with d + 2 vertices has p = c = min(m_+, m_-), where m_+ and m_- count the positive and negative coefficients
of its affine dependence. Both numbers are multiplicative under free joins when they agree on the factors.

## Files

- `main.tex`, [`main.pdf`](main.pdf): the paper.
- `code/indep_pc.py`: on explicit integer realizations, finds a pebble set by integer programming over random interior
  points and rechecks it in exact rational arithmetic, and checks the coning triangulation by exact volumes.
  Output: `code/indep_pc_3000_2.out` (`python3 indep_pc.py 3000 2`).
- `code/indep_pc2.py`: minimum sample covers, enumeration of all minimum sample covers and their grid structure, far
  realizations and free joins. Output: `code/indep_pc2_6000_3.out` (`python3 indep_pc2.py 6000 3`).

The scripts need Python 3 with NumPy and SciPy (1.9 or later, for `milp`). Run them from the `code` folder.

## License

Text: CC BY 4.0. Code: MIT.
