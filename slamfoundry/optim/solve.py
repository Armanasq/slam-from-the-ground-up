"""The nonlinear least-squares core (design C.2): Levenberg-Marquardt on any set of factors, normal equations with a
cached block structure, elimination of one variable type by the Schur complement, and a report that says how the solve
ended and which directions the measurements do not see.

Minimises F(x) = sum over blocks of rho(|L r|) over the variables of a Problem. Conventions are those of
slamfoundry.factors: right perturbations, whitened residuals, one kernel per factor. Unknowns are stacked type by type in
the order of `manifolds`, the eliminated type last; inside a type, variable by variable.

What it assumes, and what breaks first: the start must lie in the basin of the answer (LM is local; for a pose graph
certify.chordal_start gives a good one); residuals must be smooth along the step (not at Log's jump at pi, nor for a point
crossing the camera plane, which no factor reports); and coordinates should be near the origin, because a position at 10^6 m carries 1e-10 m of rounding.
"""
import os
from functools import partial
import numpy as np
import scipy.sparse as sp
from scipy.linalg import cho_factor, cho_solve, svdvals
from scipy.sparse.linalg import splu
from . import factors as fa
from .. import _native
from .certify import _below
from ..core import lie
from .opt import L2, SolveReport, at_minimum, extent


class Problem:
    """manifolds {type: lie.Group or int}, a list of factors, and what is held constant: fixed {type: indices}, or
    {type: (n, dim) bool mask} to hold single tangent coordinates (the scale of a monocular map). eliminate names a
    type that no factor touches twice (points, inverse depths); it is solved by the Schur complement."""

    by_block = False              # without elimination: order the variables as blocks, not their scalars one by one (pose_graph)

    def __init__(self, manifolds, factors, fixed=None, eliminate=None):
        self.manifolds, self.factors = dict(manifolds), list(factors)
        self.fixed, self.eliminate = fixed or {}, eliminate
        self._structure = None
        for f in self.factors:
            if sum(t == eliminate for t, _ in f.keys) > 1:
                raise ValueError(f"{type(f).__name__} touches two '{eliminate}' variables, so they cannot be eliminated")

    def structure(self, values):
        """The cached block structure, rebuilt only when the number of variables changes. Factors, their keys and
        `fixed` must not be edited after the first solve: make a new Problem."""
        n = {t: len(values[t]) for t in self.manifolds}
        if self._structure is None or self._structure.n != n:
            self._structure = _Structure(self, n)
        return self._structure

    def block_costs(self, values):
        """rho(|L r|) of every block, factor after factor."""
        return np.concatenate([f.kernel.rho(np.linalg.norm(f.residual(values), axis=1)) for f in self.factors])

    def cost(self, values):
        return float(self.block_costs(values).sum())

    def retract(self, values, dx):
        """values (+) dx, dx a dict {type: (n, dim)}."""
        return {**values, **{t: fa.retract(M, values[t], dx[t]) for t, M in self.manifolds.items()}}


# ---------------- linearisation ----------------

def _weighted(f, values, free):
    """Whitened r (m, d) and J (m, d, D), all keys side by side, times sqrt(w) with w = rho'(u)/u of each block (IRLS,
    eq-irls), and with the columns of held coordinates set to zero."""
    r, J = f.linearize(values)
    J = np.concatenate([j * free[t][i][:, None, :] if not free[t].all() else j for j, (t, i) in zip(J, f.keys)], 2)
    if f.kernel == L2:
        return r, J
    sw = np.sqrt(f.kernel.weight(np.linalg.norm(r, axis=1)))[:, None]
    return r * sw, J * sw[:, :, None]


class _Structure:
    """Where every product of Jacobian blocks lands in H = J^T J and g = J^T r. Built once; each iteration then only
    sums numbers into place (np.bincount). H is stored in three parts: H_kk, the kept variables (a value per scalar of
    each non-zero block); H_ke, one row of length e per kept scalar and eliminated variable that meet; and H_ee, one
    e x e block per eliminated variable."""

    def __init__(self, prob, n):
        self.n, self.elim, self.chol, self.form = n, prob.eliminate, None, None
        self.dims = {t: fa.dim(M) for t, M in prob.manifolds.items()}
        self.kept = [t for t in prob.manifolds if t != self.elim]
        self.free = {t: _free(prob.fixed.get(t, ()), n[t], self.dims[t]) for t in n}
        ends = np.cumsum([0] + [n[t] * self.dims[t] for t in self.kept])
        self.off, self.N = dict(zip(self.kept, ends)), int(ends[-1])       # first scalar of each kept type
        if self.elim:
            self.off[self.elim] = self.N
        self._kept_blocks(prob.factors)
        if self.elim:
            self._elim_blocks(prob.factors)
        else:
            self._order(prob.by_block)

    def __getstate__(self):
        return {**self.__dict__, "chol": None, "form": None}              # compiled, rebuilt at the next step

    def _start(self, key):
        t, i = key
        return self.off[t] + self.dims[t] * i                              # first scalar of each variable

    def _slots(self, f):
        """(slot, slice of f's stacked Jacobian columns) of every key."""
        ends = np.cumsum([0] + [self.dims[t] for t, _ in f.keys])
        return [(k, slice(a, b)) for k, (a, b) in enumerate(zip(ends[:-1], ends[1:]))]

    def _kept_blocks(self, factors):
        found = {}                                    # (type, type) -> [(factor, slices, block key)]
        for t in self.kept:                           # every diagonal block exists, touched by a factor or not
            s = self._start((t, np.arange(self.n[t])))
            found[t, t] = [(None, None, s * self.N + s)]
        for q, f in enumerate(factors):
            for (a, sa) in self._slots(f):
                for (b, sb) in self._slots(f):
                    ta, tb = f.keys[a][0], f.keys[b][0]
                    if self.elim not in (ta, tb):
                        found.setdefault((ta, tb), []).append(
                            (q, (sa, sb), self._start(f.keys[a]) * self.N + self._start(f.keys[b])))
        self.kk = [[] for _ in factors]               # per factor: (slices, target of every scalar)
        rows, cols, size = [], [], 0
        for (ta, tb), items in found.items():
            uniq, inv = np.unique(np.concatenate([k for *_, k in items]), return_inverse=True)
            da, db = self.dims[ta], self.dims[tb]
            r = (uniq // self.N)[:, None, None] + np.arange(da)[:, None]
            c = (uniq % self.N)[:, None, None] + np.arange(db)
            r, c = np.broadcast_arrays(r, c)
            rows.append(r.ravel()); cols.append(c.ravel())
            at = 0
            for q, sl, k in items:
                if q is not None:
                    self.kk[q].append((sl, (size + inv[at:at + len(k), None] * da * db + np.arange(da * db)).ravel()))
                at += len(k)
            size += len(uniq) * da * db
        self.rows, self.cols = np.concatenate(rows), np.concatenate(cols)
        self.diag = np.empty(self.N, int)
        on = np.flatnonzero(self.rows == self.cols)
        self.diag[self.rows[on]] = on

    def _elim_blocks(self, factors, chunk=64):
        """H_ke as rows (kept scalar kr, eliminated variable kp), sorted into chunks of eliminated variables that see
        nearby kept variables, so that each chunk's part of the Schur complement is one small dense product."""
        e, n = self.dims[self.elim], self.n[self.elim]
        self.ke, self.ee, keys, sizes = [None] * len(factors), [None] * len(factors), [], []
        for q, f in enumerate(factors):
            el = [(k, s) for k, s in self._slots(f) if f.keys[k][0] == self.elim]
            if not el:
                continue
            p = f.keys[el[0][0]][1]
            self.ee[q] = (el[0][1], (p[:, None] * e * e + np.arange(e * e)).ravel())
            kr = [(self._start(f.keys[k])[:, None] + np.arange(s.stop - s.start)) for k, s in self._slots(f) if k != el[0][0]]
            cols = np.concatenate([np.arange(s.start, s.stop) for k, s in self._slots(f) if k != el[0][0]] or [[]]).astype(int)
            self.ke[q] = (cols, el[0][1])
            keys.append((np.concatenate(kr, 1) * n + p[:, None]).ravel() if kr else np.zeros(0, int))
            sizes.append((q, len(keys[-1])))
        uniq, inv = np.unique(np.concatenate(keys), return_inverse=True)
        kr, kp = uniq // n, uniq % n
        first = np.full(n, self.N)
        np.minimum.at(first, kp, kr)
        place = np.empty(n, int)
        place[np.argsort(first, kind="stable")] = np.arange(n)             # eliminated variable -> its place in line
        order = np.argsort(place[kp], kind="stable")
        rank = np.empty_like(order)
        rank[order] = np.arange(len(order))
        self.kr, self.kp = kr[order], kp[order]
        types = {t for f in factors if any(t == self.elim for t, _ in f.keys) for t, _ in f.keys if t != self.elim}
        self.cameras = None                             # (type, variable, eliminated variable) of each pair: the form of core/ba.h
        if e == 3 and len(types) == 1:
            t = types.pop()
            d = self.dims[t]                            # a pair's d rows stand together, in the order of the type's scalars
            self.cameras = t, (self.kr[::d] - self.off[t]) // d, self.kp[::d].copy()
        at = 0
        for q, k in sizes:
            self.ke[q] += ((rank[inv[at:at + k]][:, None] * e + np.arange(e)).ravel(),)
            at += k
        where = place[self.kp]
        cuts = np.searchsorted(where, np.arange(0, n + chunk, chunk))
        self.chunks = []
        for a, b in zip(cuts[:-1], cuts[1:]):
            if b > a:
                u, pos = np.unique(self.kr[a:b], return_inverse=True)
                self.chunks.append((slice(a, b), u, pos, where[a:b] % chunk, int(where[b - 1] % chunk) + 1))

    def _order(self, by_block):
        """A fill-reducing order found once, and the CSC pattern of H in that order. The compiled Cholesky factorisation keeps
        its symbolic step as well; SuperLU, which runs without it, repeats that on every call. by_block: order the graph of the
        variables, which is d times smaller than that of their scalars and needs as little memory to order."""
        if by_block:
            sizes = np.concatenate([np.full(self.n[t], self.dims[t]) for t in self.kept])
            nv, var = len(sizes), np.repeat(np.arange(len(sizes)), sizes)          # the variable of every scalar
            pairs = np.unique(var[self.rows] * nv + var[self.cols])
            self.place = np.empty(self.N, int)
            self.place[np.argsort(_minimum_degree(*np.divmod(pairs, nv), nv)[var], kind="stable")] = np.arange(self.N)
        else:
            self.place = _minimum_degree(self.rows, self.cols, self.N)
        P = sp.csc_matrix((np.arange(1, len(self.rows) + 1), (self.place[self.rows], self.place[self.cols])), shape=(self.N, self.N))
        P.sort_indices()
        self.csc = P.data - 1, P.indices, P.indptr

    # ---------------- the form of the reduced matrix ----------------

    def choose(self, sparse=None):
        """self.form: how the reduced matrix S of an elimination is kept, False for dense or (its blocks, where H_kk goes, _Sparse,
        the pattern of F by rows, None) for its non-zero blocks, one block for each pair of kept variables that a factor or an eliminated
        variable joins. The blocks of S on and above the diagonal stand one after another, each row by row,
        and nothing is made with an entry for each single number of S but _Sparse's own pattern. The first item: (the length of S, and
        without the kernels (the variable of every kept unknown, where(r, c): the places in S of unknowns r, c whose variables stand in this
        order)); the second, where H_kk goes: (which of its numbers, their places).
        Where the eliminated variables have 3 coordinates, touch one kept type only and the kernels of ba are there, the fourth item is None and
        the fifth (kernel, ptr, cols, place): the pairs of ba.schur_pattern over that type, and where the numbers of the kernel's blocks go in S.
        The kernel is held there so that a form and its use agree, also for a report's weakest() called inside _native.off().
        sparse None: by the rule of _may_pay and _pays; True or False: as asked."""
        if isinstance(sparse, str):
            raise ValueError(f"sparse is None, True or False, not {sparse!r}")
        self.form = False
        kernel = _native.load("ba") if self.elim and self.cameras else None     # the rule is another one where it assembles S
        if not self.elim or (sparse is not None and not sparse) or (sparse is None and not _may_pay(self.N, 0.0, bool(kernel))):
            return
        sizes = np.concatenate([np.full(self.n[t], self.dims[t]) for t in self.kept])
        nv, var = len(sizes), np.repeat(np.arange(len(sizes)), sizes)           # the variable of every kept scalar
        meet = sp.csr_matrix((np.ones(len(self.kr)), (var[self.kr], self.kp)), shape=(nv, self.n[self.elim]))
        own = sp.csr_matrix((np.ones(len(self.rows)), (var[self.rows], var[self.cols])), shape=(nv, nv))
        G = (meet @ meet.T + own).tocoo()                                       # sums of counts: nothing cancels
        if sparse is None and not _may_pay(self.N, (sizes[G.row] * sizes[G.col]).sum() / self.N ** 2, bool(kernel)):
            return
        G = sp.triu(G, format="csr")
        G.sort_indices()
        i, j = np.repeat(np.arange(nv), np.diff(G.indptr)), G.indices
        area = sizes[i] * sizes[j]
        at, size = np.cumsum(area) - area, int(area.sum())                      # where each block starts in S
        try:
            matrix = _Sparse(i, j, sizes, at, sizes[j], budget() if sparse is None else available())
        except MemoryError:
            if sparse:
                raise
            return
        if sparse is None and not _pays(matrix):
            return
        keys, first, e = i * nv + j, np.cumsum(sizes) - sizes, self.dims[self.elim]

        def where(r, c):
            v, w = var[r], var[c]
            return at[np.searchsorted(keys, v * nv + w)] + (r - first[v]) * sizes[w] + (c - first[w])
        upper = var[self.rows] <= var[self.cols]                                # H_kk's blocks below the diagonal are not read
        F = pairs = None
        if kernel:
            t, cam, pt = self.cameras
            C, d = self.n[t], self.dims[t]
            seen = sp.csr_matrix((np.ones(len(cam)), (pt, cam)), shape=(self.n[self.elim], C))
            up = sp.triu(seen.T @ seen + sp.identity(C), format="csr")          # sums of counts: nothing cancels
            up.sort_indices()
            v = var[self.off[t]]                                                # the first variable of the cameras' type
            block = np.searchsorted(keys, (v + np.repeat(np.arange(C), np.diff(up.indptr))) * nv + v + up.indices)
            place = (at[block][:, None] + np.arange(d * d)).ravel().astype(np.int32)    # kept with the structure: int32 as _Sparse's indices
            pairs = kernel, up.indptr.astype(np.int64), up.indices.astype(np.int64), place
        else:
            F = sp.csr_matrix((np.arange(1, len(self.kr) * e + 1), (np.repeat(self.kr, e), (self.kp[:, None] * e + np.arange(e)).ravel())),
                              shape=(self.N, self.n[self.elim] * e))            # its numbers: where each of F's goes
        self.form = (size, None if kernel else (var, where)), (upper, where(self.rows[upper], self.cols[upper])), matrix, F, pairs

    # ---------------- every iteration ----------------

    def assemble(self, prob, values):
        """H and g at values: (Hkk, Hke, Hee, gk, ge), the last of Hke, Hee and ge None without elimination. A held
        coordinate gets 1 on the diagonal and zeros elsewhere, so its step is 0."""
        e = self.dims[self.elim] if self.elim else 0
        n = self.n[self.elim] if self.elim else 0
        Hkk, Hke, Hee = np.zeros(len(self.rows)), np.zeros((len(self.kr), e)) if e else None, np.zeros((n, e, e))
        g = np.zeros(self.N + n * e)
        for q, f in enumerate(prob.factors):
            r, J = _weighted(f, values, self.free)
            JT = np.swapaxes(J, 1, 2)
            if e and self.ee[q]:                        # of J^T J only the blocks with a place, one by one: faster than all of it, then cut
                def block(a, b):
                    return JT[:, a] @ J[:, :, b]
            else:                                       # they are all of it
                H = JT @ J

                def block(a, b):
                    return H[:, a, b]
            for (sa, sb), at in self.kk[q]:
                Hkk += np.bincount(at, block(sa, sb).ravel(), len(Hkk))
            if e and self.ee[q]:
                (s, at), (cols, _, kat) = self.ee[q], self.ke[q]
                Hee += np.bincount(at, block(s, s).ravel(), Hee.size).reshape(Hee.shape)
                Hke += np.bincount(kat, block(cols, s).ravel(), Hke.size).reshape(Hke.shape)
            gf = (JT @ r[..., None])[..., 0]
            at = np.concatenate([self._start(k)[:, None] + np.arange(self.dims[k[0]]) for k in f.keys], 1)
            g += np.bincount(at.ravel(), gf.ravel(), len(g))
        held = ~np.concatenate([self.free[t].ravel() for t in self.kept])
        Hkk[self.diag[held]] = 1.0
        if e:
            Hee[:, np.arange(e), np.arange(e)] += ~self.free[self.elim]
        return Hkk, Hke, Hee, g[:self.N], g[self.N:].reshape(n, e)

    def gradient_and_scale(self, H):
        """g and D = diag(H), stacked. A variable no factor sees gets D = 1: damped in place, its step is 0."""
        D = np.r_[H[0][self.diag], np.einsum("pii->pi", H[2]).ravel()]
        return np.r_[H[3], H[4].ravel()], np.where(D > 0, D, 1.0)

    def step(self, H, mu, D):
        """Solve (H + mu diag(D)) dx = -g; returns dx, stacked. Raises LinAlgError or RuntimeError when the damped
        matrix is not positive definite."""
        return self.factor(H, mu, D)(-np.r_[H[3], H[4].ravel()])

    def factor(self, H, mu, D):
        """Factorise H + mu diag(D), once; returns solve(b) for any stacked b. Raises like step. With the compiled
        factorisation, solve holds until the next call of factor or step on this structure, and raises after it."""
        Hkk, Hke, Hee, *_ = H
        Hkk = Hkk.copy()
        Hkk[self.diag] += mu * D[:self.N]
        if self.elim:
            e = Hee.shape[1]
            return self._schur(Hkk, Hke, Hee + mu * D[self.N:].reshape(-1, e, 1) * np.eye(e))
        data, ind, ptr = self.csc

        def ordered(b):
            out = np.empty(self.N)
            out[self.place] = b
            return out
        kernel = _native.load("chol")
        if kernel:
            self.chol = self.chol or kernel.Cholesky(ptr, ind)
        back = _cholesky(Hkk[data], ind, ptr, self.chol if kernel else None)
        return lambda b: back(ordered(b))[self.place]

    def _schur(self, Hkk, Hke, Hee):
        """Eliminate: with H_ee = A A^T block by block and F = H_ke A^-T, the reduced matrix is S = H_kk - F F^T
        and the right-hand side b_k - F A^-1 b_e; then x_e = A^-T (A^-1 b_e - F^T x_k). # eq-ba-schur
        S is scaled to a unit diagonal before its Cholesky factorisation, which changes only the rounding: a focal
        length and a rotation differ by orders of magnitude. S is dense or block-sparse, see choose. Where the kernels
        of ba assemble it, F is never formed: they take H_ke itself and V^-1 = H_ee^-1, and x_e = V^-1 (b_e - H_ke^T x_k)."""
        if self.form is None:
            self.choose()
        n, e = len(Hee), Hee.shape[1]
        compiled = bool(self.form) and self.form[4] is not None
        if compiled:
            Ai, F = self.form[4][0].inverse(Hee), Hke                      # V^-1 and H_ke where the lines below have A^-1 and F
            cameras = self._sparse_factor(Hkk, F, Ai)
        else:
            Ai = np.linalg.inv(np.linalg.cholesky(Hee))                    # A^-1
            F = np.einsum("ri,rji->rj", Hke, Ai[self.kp])
            cameras = self._sparse_factor(Hkk, F) if self.form else self._dense_factor(Hkk, F, e)

        def solve(b):
            y = np.einsum("pij,pj->pi", Ai, b[self.N:].reshape(n, e))
            rhs = b[:self.N] - np.bincount(self.kr, np.sum(F * y[self.kp], 1), self.N)
            xk = cameras(rhs)
            Ft = np.stack([np.bincount(self.kp, F[:, k] * xk[self.kr], n) for k in range(e)], 1)
            xe = y - np.einsum("pij,pj->pi", Ai, Ft) if compiled else np.einsum("pji,pj->pi", Ai, y - Ft)
            return np.r_[xk, xe.ravel()]
        return solve

    def _sparse_factor(self, Hkk, F, Vi=None):
        """solve(rhs) = S^-1 rhs with S = H_kk - F F^T at the pattern of choose. With Vi, F is H_ke and the kernel
        ba.schur_blocks makes -H_ke V^-1 H_ke^T, its blocks on and above the diagonal, which are all that is read."""
        (size, blocks), (upper, own), matrix, at, pairs = self.form
        S = np.zeros(size)
        if Vi is None:
            Fs = sp.csr_matrix((F.ravel()[at.data - 1], at.indices, at.indptr), shape=at.shape)
            FF = (Fs @ Fs.T).tocoo()
            var, where = blocks
            up = var[FF.row] <= var[FF.col]
            S[where(FF.row[up], FF.col[up])] = -FF.data[up]
        else:
            t, cam, pt = self.cameras
            C, d = self.n[t], self.dims[t]
            kernel, ptr, cols, place = pairs
            S[place] = kernel.schur_blocks(np.zeros((C, d, d)), Vi, F.reshape(-1, d, 3), cam, pt, np.zeros((C, d)),
                                           np.zeros((len(Vi), 3)), ptr, cols)[0].ravel()
        S[own] += Hkk[upper]
        return matrix.factor(S)

    def _dense_factor(self, Hkk, F, e):
        _dense_fits(self.N)
        S = np.zeros((self.N, self.N))
        S[self.rows, self.cols] = Hkk
        for sl, u, pos, col, width in self.chunks:
            B = np.zeros((len(u), width, e))
            B[pos, col] = F[sl]
            B = B.reshape(len(u), -1)
            S[u[:, None], u] -= B @ B.T
        d = np.diag(S)
        if not (d > 0).all():
            raise np.linalg.LinAlgError("reduced matrix has a non-positive diagonal")
        q = 1.0 / np.sqrt(d)
        S *= q                                                 # in place, columns first: S is symmetric to the last bit, so that S.T, which
        S *= q[:, None]                                        # stands as LAPACK wants it, has the lower triangle of S q_i q_j, without a copy
        c = cho_factor(S.T, lower=True, overwrite_a=True)
        return lambda rhs: q * cho_solve(c, q * rhs)

    def split(self, dx):
        """Stacked step -> {type: (n, dim)}."""
        return {t: dx[self.off[t]:self.off[t] + self.n[t] * d].reshape(-1, d) for t, d in self.dims.items()}


# ---------------- one sparse matrix, factorised many times ----------------

# When the reduced matrix of an elimination, n unknowns square, is kept sparse (measured, "The reduced camera matrix" in
# docs/native-kernels.md): from _FROM unknowns on, where the factor holds at most _SHARE n^2 numbers. That is where the kernels
# of ba assemble S (ba.solve, and solve() for points that one type sees). Where SciPy does, the sparse form pays later, from
# _FROM_NUMPY on where at most _SHARE_NUMPY of the blocks are filled. Above _DENSE_TO unknowns the dense form needs more
# than 4 GB with what is made on the way, and is left as soon as the sparse one is the smaller; where that does not pay, or its factor would
# take more than budget(), ba.solve leaves S unformed.
_FROM, _SHARE = 600, 0.25
_FROM_NUMPY, _SHARE_NUMPY = 1800, 0.1
_DENSE_TO = 12000


def budget():
    """Bytes that a factorisation may take where a rule chooses the form of a reduced matrix: SLAMFOUNDRY_MEMORY in GB, 4 without it. It is not
    asked how much is free, because another form rounds differently, and a result must not depend on what else runs on the machine."""
    text = os.environ.get("SLAMFOUNDRY_MEMORY", "4")
    try:
        gb = float(text)
    except ValueError:
        gb = np.nan
    if not 0 < gb < np.inf:
        raise ValueError(f"SLAMFOUNDRY_MEMORY is a number of GB above 0, not {text!r}")
    return 1e9 * gb


def available():
    """Bytes that this machine can still give, as Linux estimates them; inf elsewhere. What would need more is refused with a
    MemoryError before it is asked for, since Linux grants the memory and ends the process when it is used."""
    try:
        with open("/proc/meminfo") as f:
            return next(1024.0 * int(line.split()[1]) for line in f if line.startswith("MemAvailable"))
    except (OSError, StopIteration):
        return np.inf


def _dense_to():
    """The most unknowns for which a rule keeps a reduced matrix dense: two copies of it have to fit in budget()."""
    return min(_DENSE_TO, int(np.sqrt(budget() / 16)))


def _dense_fits(n):
    """MemoryError where two dense copies of a matrix of n unknowns need more than there is. Only a large one is looked at."""
    if n > _dense_to() and 16.0 * n * n > available():
        raise MemoryError(f"the reduced matrix of {n} unknowns needs {16e-9 * n * n:.1f} GB dense, and {1e-9 * available():.1f} GB are free")


def _may_pay(n, fill, compiled=True):
    """Whether it is worth looking for the sparse form of a reduced matrix of n unknowns, `fill` of whose blocks are not
    zero; compiled: whether kernels assemble it, where they are built. The factor holds at least the lower half of the
    blocks, so a fuller matrix cannot pass _pays."""
    if n > _dense_to():
        return fill <= 0.5
    if not compiled or _native.load("chol") is None:
        return n >= _FROM_NUMPY and fill <= _SHARE_NUMPY
    return n >= _FROM and fill <= 2 * _SHARE


def _pays(matrix):
    """The second half of the rule, for a _Sparse that _may_pay: its symbolic step tells the size of the factor."""
    return matrix.chol is None or matrix.n > _dense_to() or matrix.chol.n_L <= _SHARE * matrix.n ** 2


def _minimum_degree(rows, cols, n, sizes=None):
    """The place of each of n unknowns in SuperLU's minimum-degree order of the symmetric pattern that has a number at
    (rows, cols), each pair once, every diagonal one among them. With sizes, the unknowns being blocks of so many scalars: that,
    and how many numbers the factor of the whole matrix has at least."""
    d = np.where(rows == cols, 1.0 + np.bincount(rows, minlength=n)[rows], 1e-3)
    A = sp.csc_matrix((d, (rows, cols)), shape=(n, n))
    lu = splu(A, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0, options=dict(SymmetricMode=True))
    place = lu.perm_c.copy()                                                    # as a view it keeps the factor alive
    if sizes is None:
        return place
    width = np.empty(n)
    width[place] = sizes
    return place, float(width @ (abs(lu.L) > 0) @ width - (width * (width - 1) / 2).sum())


def _cholesky(data, ind, ptr, chol, lower=False):
    """Factorise the symmetric positive definite matrix of the CSC pattern (ptr, ind) with the values data, in the order it
    has; returns solve(b). chol: the compiled factorisation of this pattern, which reads the lower triangle and whose solve
    holds until the next factorisation; None for SuperLU, and then lower says that only the lower triangle is given.
    Raises LinAlgError when the matrix is not positive definite."""
    n = len(ptr) - 1
    if chol is not None:
        number = chol.factor(data)                              # of this very factor, so that no other thread's can be taken for it
        if not number:
            raise np.linalg.LinAlgError("normal matrix is not positive definite")
        return lambda b: chol.again(b, number)
    A = sp.csc_matrix((data, ind, ptr), shape=(n, n))
    if lower:
        A = (A + sp.tril(A, -1).T).tocsc()
    lu = splu(A, permc_spec="NATURAL", diag_pivot_thresh=0.0, options=dict(SymmetricMode=True))
    if not (lu.U.diagonal() > 0).all():
        raise np.linalg.LinAlgError("normal matrix is not positive definite")
    return lu.solve


class _Sparse:
    """A symmetric positive definite matrix of one pattern made of blocks, factorised many times: the reduced matrix of an
    elimination (ba.solve, solve()) where most of its blocks are zero. Variable v has sizes[v] unknowns, those of one variable
    after another. Block k joins the variables i[k] and j[k], each pair once and every variable with itself: its entry (a, b) is
    values[at[k] + a * step[k] + b], and of a block (v, v) only a <= b is read. The variables are put in a minimum-degree order,
    their unknowns staying together, and the symbolic step of the factorisation is done once, here.
    most: the bytes that the factorisation may take. MemoryError where it would need more, before anything of its size is made;
    ValueError where the matrix has more numbers than its 32-bit indices can count."""

    def __init__(self, i, j, sizes, at, step, most=np.inf):
        nv, n = len(sizes), int(sizes.sum())
        if not np.array_equal(np.sort(i[i == j]), np.arange(nv)):
            raise ValueError("a diagonal block is missing from the pattern")
        B = sp.csr_matrix((np.ones(len(i)), (i, j)), shape=(nv, nv))
        B = (B + B.T).tocoo()
        rank, least = _minimum_degree(B.row, B.col, nv, sizes)                  # the place of each variable; numbers in the factor
        kernel = _native.load("chol")

        def fits(need):
            if need > most:
                raise MemoryError(f"the sparse factor of {n} unknowns needs {1e-9 * need:.1f} GB, {1e-9 * most:.1f} GB are allowed")
        fits(least * (8 if kernel else 24))                                     # SuperLU keeps L and U, and an index with each number
        numbers = float((sizes[i] * sizes[j]).sum())
        if max(numbers, at.max() + sizes.max() ** 2) >= 2 ** 31:
            raise ValueError(f"a matrix of {numbers:.1e} numbers is too large for the sparse form, whose indices have 32 bits")
        width = np.empty(nv, int)
        width[rank] = sizes                                                     # unknowns of the variable at each place
        start = np.cumsum(width) - width                                        # and the first of them
        self.n, self.place = n, np.repeat(start[rank] - (np.cumsum(sizes) - sizes), sizes) + np.arange(n)
        flip = rank[i] > rank[j]                                                # the lower triangle in the new order is kept:
        c, r = np.where(flip, j, i), np.where(flip, i, j)                       # of each block the column and the row variable
        order = np.lexsort((rank[r], rank[c]))
        c, r, flip, at, step = (x[order] for x in (c, r, flip, at, step))
        diag = np.flatnonzero(c == r)                                           # the first block of each column variable
        under = np.cumsum(sizes[r]) - sizes[r]                                  # rows of the blocks above this one in its columns
        under -= np.repeat(under[diag], np.diff(np.r_[diag, len(c)]))
        length = np.repeat(np.add.reduceat(sizes[r], diag), width) - (np.arange(n) - np.repeat(start, width))
        self.ptr = np.r_[0, np.cumsum(length)].astype(np.int32)                 # CSC
        self.ind, self.take = np.empty(self.ptr[-1], np.int32), np.empty(self.ptr[-1], np.int32)
        shape = sizes[c] * (sizes.max() + 1) + sizes[r]
        for one in np.unique(shape):                                            # all blocks of one shape, a chunk at a time
            alike = np.flatnonzero(shape == one)
            a, b = np.arange(sizes[c[alike[0]]])[:, None], np.arange(sizes[r[alike[0]]])
            for k in (alike[m:m + 1024] for m in range(0, len(alike), 1024)):
                to = self.ptr[start[rank[c[k]]][:, None, None] + a] - a + under[k][:, None, None] + b
                row = np.broadcast_to(start[rank[r[k]]][:, None, None] + b, to.shape)
                down = step[k][:, None, None]
                value = at[k][:, None, None] + np.where(flip[k][:, None, None], b * down + a, a * down + b)
                keep = (c[k] != r[k])[:, None, None] | (b >= a)
                self.ind[to[keep]], self.take[to[keep]] = row[keep], value[keep]
        self.diag = self.ptr[:-1]
        self.chol = kernel.Cholesky(self.ptr, self.ind) if kernel else None
        if kernel:
            fits(self.chol.bytes)                                               # with the largest front and the stack, still not asked for

    def factor(self, values, free=None):
        """Factorise the matrix that has `values` at (rows, cols), scaled to a unit diagonal (which changes only the
        rounding); returns solve(b). An unknown outside free is held: its row, column and x are zero. With the compiled
        factorisation, solve holds until the next call of factor. Raises LinAlgError when the matrix is not positive
        definite."""
        data = np.ravel(values)[self.take]
        held = np.zeros(self.n, bool)
        if free is not None:
            held[self.place] = ~free
            data[held[self.ind] | np.repeat(held, np.diff(self.ptr))] = 0.0
            data[self.diag[held]] = 1.0
        d = data[self.diag]
        if not (d > 0).all():
            raise np.linalg.LinAlgError("reduced matrix has a non-positive diagonal")
        q = 1.0 / np.sqrt(d)
        data *= q[self.ind]
        data *= np.repeat(q, np.diff(self.ptr))
        back = _cholesky(data, self.ind, self.ptr, self.chol, lower=True)

        def solve(b):
            y = np.empty(self.n)
            y[self.place] = b
            y[held] = 0.0
            return (q * back(q * y))[self.place]
        return solve


def _free(fixed, n, d):
    """(n, d) bool, False where held; fixed is a list of indices or an (n, d) bool mask of held coordinates."""
    fixed = np.asarray(fixed)
    if fixed.dtype == bool and fixed.shape == (n, d):
        return ~fixed
    m = np.ones((n, d), bool)
    m[fixed.astype(int)] = False
    return m


# ---------------- Levenberg-Marquardt ----------------

def solve(prob, values, max_iter=100, tau=1e-3, g_tol=1e-10, dx_tol=1e-10, f_tol=0.0, rank=True, sparse=None):
    """Minimise prob from values; returns (values, SolveReport); read its status first. # eq-gn-step
    Each step solves (H + mu D) dx = -g with D = diag(H) (Marquardt) and mu_0 = tau. The gain ratio r is the fall of the cost
    over the fall that the model promised. After an accepted step mu falls to a tenth if r > 3/4 and to a third if r > 1/4.
    Where such a fall was too bold and steps had to be rejected, the next 4 accepted steps (then 16, 64, ...) follow Nielsen's
    careful rule [@madsen2004nlls]. That rule alone (opt.solve) leaves mu as it is at r = 1/2: on a graph of 10000 poses it stood
    at 0.3, and the cost was three times what another start reaches after 300 steps.
    A step is accepted only if the cost falls; the fall is summed block by block. Where the model promises less than 1e-9 of
    the cost, rounding decides whether it falls, and the gradient is asked instead: smaller, and the step is taken; not
    smaller, and the solve is over ("cost"). A failed factorisation or a cost that is not finite is a rejected step, recorded
    in the report, and raises mu: no step is ever invented.
    tau = 1e-3 suits a start that may be far off. Near the answer (a graph that was solved before and grew) 1e-7 saves steps.
    Stops when max |g_i| / sqrt(H_ii) <= g_tol, |dx| <= dx_tol (its units are mixed), or an accepted step lowers the
    cost by at most f_tol of it (0 runs to rounding; bundle adjustment, whose valley is flat, wants 1e-12). rank=False skips the rank test, which can cost more than the solve.
    None of these is a claim of success: heavy damping also makes dx small. `converged` is decided afterwards, on a
    fresh linearisation at the answer (opt.at_minimum).
    sparse: with prob.eliminate, the reduced matrix of the kept variables is dense or its non-zero blocks, factorised by a
    sparse Cholesky. None lets the measured rule of docs/native-kernels.md choose; True or False forces one."""
    st = prob.structure(values)
    st.choose(sparse)
    rep = SolveReport(held=int(sum((~m).sum() for m in st.free.values())))
    rep.unknowns = sum(m.size for m in st.free.values()) - rep.held
    rho = prob.block_costs(values)
    rep.cost.append(float(rho.sum()))
    mu, nu, careful, calm, H = tau, 2.0, 0, 4, st.assemble(prob, values)
    scaled = lambda g, D: np.abs(g / np.sqrt(D)).max()
    for it in range(max_iter):
        g, D = st.gradient_and_scale(H)
        if not (np.isfinite(rep.cost[-1]) and np.isfinite(g).all()):
            break
        if scaled(g, D) <= g_tol:
            rep.stop = "gradient"
            break
        stop = H_new = None
        while stop is None:
            try:
                dx = st.step(H, mu, D)
            except (np.linalg.LinAlgError, RuntimeError) as err:
                rep.failures.append((it, str(err)))
                dx, gain = None, -np.inf
            else:
                new = prob.retract(values, st.split(dx))
                rho_new = prob.block_costs(new)
                gain = float(np.sum(rho - rho_new))
                if not np.isfinite(gain):
                    rep.failures.append((it, "the cost is not finite after the step"))
                    gain = -np.inf
                promised = 0.5 * dx @ (mu * D * dx - g)
                if max(abs(gain), promised) <= 1e-9 * rep.cost[-1]:
                    H_new = st.assemble(prob, new)
                    if scaled(*st.gradient_and_scale(H_new)) >= scaled(g, D):
                        stop = "cost" if nu == 2.0 else "step"              # small by itself, or by the damping of rejections
                        break
                    gain = promised
            if gain > 0:
                break
            rep.rejected += 1
            mu, nu = mu * nu, 2 * nu
            if dx is not None and np.linalg.norm(dx) <= dx_tol:
                stop = "step"
            elif mu > 1e30:
                stop = "singular" if dx is None else "damping"
        if stop:
            rep.stop = stop
            break
        ratio = gain / promised                                             # eq-gain
        values, rho = new, rho_new
        rep.accepted += 1
        rep.cost.append(float(rho.sum()))
        rep.mu.append(mu)
        if nu > 2.0:                                                        # mu had been lowered too far
            careful, calm = calm, 4 * calm
        if careful or ratio <= 0.25:
            careful, fall = max(careful - 1, 0), max(1 / 3, 1 - (2 * ratio - 1) ** 3)
        else:
            fall = 0.1 if ratio > 0.75 else 1 / 3
        mu, nu = max(mu * fall, 1e-20 * tau), 2.0
        H = H_new or st.assemble(prob, values)
        if np.linalg.norm(dx) <= dx_tol:
            rep.stop = "step"
            break
        if gain <= f_tol * rep.cost[-2]:
            rep.stop = "cost"
            break
    g, D = st.gradient_and_scale(H)
    if not (np.isfinite(rep.cost[-1]) and np.isfinite(g).all()):     # at the start or after the last step; the rank test would raise
        rep.stop, rep.finite = "not finite", bool(np.isfinite(rep.cost[-1]))
        rep.failures.append((rep.accepted, _not_finite(prob, values)))
        return values, rep
    rep.singular = rep.stop == "singular"
    rep.normal_at(partial(_normal_matrix, prob, values))
    rep.factor_at(partial(_factor, st, H, D), partial(_layout, st, prob.manifolds, values))
    rep.converged = at_minimum(g, D, rep.cost[-1], lambda m: st.step(H, m, D), g_tol, dx_tol)
    if rank:
        rep.nullity, rep.nullity_from, rep.nullity_sure = nullity(prob, values)
    if all(f.kernel == L2 for f in prob.factors):
        rep.chi2 = 2 * rep.cost[-1]
        rep.dof = sum(f.residual(values).size for f in prob.factors) - rep.unknowns + (rep.nullity or 0)
    return values, rep


def _free_of(st):
    """bool over the stacked unknowns: False where a coordinate is held."""
    return np.concatenate([st.free[t].ravel() for t in st.kept + ([st.elim] if st.elim else [])])


def _factor(st, H, D):
    """SolveReport.weakest's factorisation: that of the last normal equations, at the answer. Over the free unknowns: a held one
    stands in H with 1 on the diagonal and nothing else."""
    free = _free_of(st)
    for mu in (1e-12, 1e-8):
        try:
            whole = st.factor(H, mu, D)
        except (np.linalg.LinAlgError, RuntimeError):
            continue

        def solve(b, whole=whole):
            x = np.zeros(len(free))
            x[free] = b
            return whole(x)[free]
        return solve, D[free], mu
    return None


def _layout(st, manifolds, values):
    """SolveReport.weakest's variables, (type, index), and the size of the problem in each of their tangent coordinates. One length
    for all positions: the largest extent among the translations of the poses and the eliminated points (in a map with
    world-to-camera poses the translations alone may hardly differ). 1 rad and 1 for a log scale; other numbers have no size."""
    types = st.kept + ([st.elim] if st.elim else [])
    group = {t: getattr(manifolds[t], "name", "") for t in types}
    spans = []
    for t in types:
        x = np.asarray(values[t])
        if group[t] in ("SE(2)", "SE(3)", "Sim(3)"):
            m = 2 if group[t] == "SE(2)" else 3
            spans.append(extent(x[:, :m, m]))
        elif t == st.elim and not group[t] and x.ndim == 2 and x.shape[1] in (2, 3):
            spans.append(extent(x))
    length = max((e for e in spans if np.isfinite(e)), default=np.inf)
    names, block, size = [], [], []
    for t in types:
        n, d = st.n[t], st.dims[t]
        one = np.full(d, np.inf)
        if t == st.elim and not group[t] and d in (2, 3):
            one[:] = length
        elif group[t] in ("SO(3)", "SO(2)"):
            one[:] = 1.0
        elif group[t] == "SE(2)":                                           # (rho, theta)
            one[:] = length, length, 1.0
        elif group[t] in ("SE(3)", "Sim(3)"):                               # (rho, theta, and Sim(3)'s log scale)
            one[:3], one[3:] = length, 1.0
        block.append(len(names) + np.repeat(np.arange(n), d))
        names += [(t, i) for i in range(n)]
        size.append(np.tile(one, n))
    free = _free_of(st)
    return names, np.concatenate(block)[free], np.concatenate(size)[free]


def _normal_matrix(prob, values):
    J = jacobian(prob, values)
    return J.T @ J


def _not_finite(prob, values):
    """Which factor broke, in words: the first residual or Jacobian that holds NaN or inf at values."""
    for q, f in enumerate(prob.factors):
        r, J = f.linearize(values)
        for what, a in [("residual", r)] + [(f"Jacobian of its key {k} ({t})", j) for k, (j, (t, _)) in enumerate(zip(J, f.keys))]:
            bad = np.flatnonzero(~np.isfinite(a).reshape(len(a), -1).all(1))
            if len(bad):
                return f"factor {q}, {type(f).__name__}: the {what} is not finite in {len(bad)} of {len(a)} measurements, first {bad[0]}"
    return "the normal matrix overflows"


# ---------------- the gauge ----------------

def jacobian(prob, values):
    """The whitened, kernel-weighted Jacobian of all free unknowns, sparse CSR (rows, unknowns)."""
    st = prob.structure(values)
    rows, cols, vals, at = [], [], [], 0
    for f in prob.factors:
        J = _weighted(f, values, st.free)[1]
        m, d, _ = J.shape
        c = np.concatenate([st._start(k)[:, None] + np.arange(st.dims[k[0]]) for k in f.keys], 1)
        r, c = np.broadcast_arrays(at + np.arange(m * d).reshape(m, d, 1), c[:, None, :])
        rows.append(r.ravel()); cols.append(c.ravel()); vals.append(J.ravel())
        at += m * d
    order = st.kept + ([st.elim] if st.elim else [])
    free = np.concatenate([st.free[t].ravel() for t in order])
    J = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(at, len(free)))
    return J[:, np.flatnonzero(free)]


def nullity(prob, values, dense_below=2000):
    """Number of directions in the tangent space at values that change no residual to first order: the dimension of the
    null space of J, its columns scaled to unit length so that metres, radians and pixels count alike. # eq-nullity
    Returns (nullity, "svd" or "ldl", sure).
    LDL: by Sylvester's law of inertia the negative pivots of H - sigma I, H = J^T J, count the eigenvalues below sigma.
    Rounding leaves a true zero near 1e-16 |H|, so the count is taken at sigma = 1e-14 |H|, and again at 1e-12 |H|: an
    eigenvalue between the two is a weak direction close to where H cannot tell it from an unseen one, and `sure` is
    False. (Measured: the far end of an odometry chain of 10000 poses with no closure has five such directions; the
    count at 1e-14 was still right.)
    SVD: below `dense_below` unknowns the singular values of J decide, at numpy's matrix_rank tolerance; they see
    eigenvalues of H down to 1e-26, so a long chain's weak modes are not mistaken for gauge. `sure` is then whether
    the LDL count agrees."""
    J = jacobian(prob, values)
    norm = np.sqrt(np.asarray(J.multiply(J).sum(0)).ravel())
    J = J @ sp.diags(1.0 / np.where(norm > 0, norm, 1.0))
    n = J.shape[1]
    H = (J.T @ J).tocsc()
    top = abs(H).sum(0).max()
    ldl, weak = (_below(H, sp.identity(n, format="csc"), s * top) for s in (1e-14, 1e-12))
    if n > dense_below or J.shape[0] * n > 2e7:
        return ldl, "ldl", ldl == weak
    s = svdvals(J.toarray())
    k = n - int((s > max(J.shape) * np.finfo(float).eps * s[0]).sum())
    return k, "svd", k == ldl


# ---------------- slamfoundry 1 problems on this core ----------------

def from_pose_graph(g, kernel=L2):
    """A graph.PoseGraph or opt.PoseGraph as a Problem with one variable type "x" (values {"x": X}): the same
    factors, noise, holds and Jacobian choice, one kernel on the relative-pose factors. opt.solve(g, X) keeps slamfoundry
    1's numbers; solve(from_pose_graph(g), {"x": X}) finds the same minimum with other rounding."""
    G = {3: lie.SE2, 6: lie.SE3}[g.G.dim if hasattr(g, "G") else 6]
    col = lambda fs, k: np.array([f[k] for f in fs])
    fs = [fa.Between(G, "x", col(g.factors, 0), col(g.factors, 1), col(g.factors, 2), fa.Noise(col(g.factors, 3)),
                     kernel, g.exact)]
    if g.priors:
        fs.append(fa.Prior(G, "x", col(g.priors, 0), col(g.priors, 1), fa.Noise(col(g.priors, 2))))
    return Problem({"x": G}, fs, {"x": np.setdiff1d(np.arange(g.n), g.free)})


def pose_graph(g, X, kernel=L2, **kw):
    """solve on a graph.PoseGraph or opt.PoseGraph, called as opt.solve is: poses X (n, k, k) in, (X, SolveReport) out, `kernel`
    on the relative-pose factors; other arguments are solve's. For a caller of opt.solve, or of robust.gnc (solver=pose_graph),
    that wants the compiled assembly and factorisation: the same minimum, several times sooner, other rounding. Where a graph
    is held weakly, as a long one by a single loop, the gradient reaches its rounding while the poses are still micrometres
    off. opt.solve's other arguments (method, update, scaling, keep_path) are not here. The report is solve's: dof is None
    under a kernel."""
    prob = from_pose_graph(g, kernel)
    prob.by_block = True
    values, rep = solve(prob, {"x": X}, rank=False, **kw)
    if kernel is L2 and hasattr(g, "question_noise"):                         # opt.solve's warning about an L that is no whitener
        g.question_noise(values["x"], rep.chi2, rep.dof)
    return values["x"], rep
