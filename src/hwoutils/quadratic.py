"""Dense real linearized models in square-root coordinates."""

import warnings
from dataclasses import replace

import equinox as eqx
import jax
import jax.numpy as jnp
from jax.scipy.linalg import solve_triangular

from hwoutils.constants import two_pi
from hwoutils.numerics import _checked, eps
from hwoutils.precision import promoted_dtype, require_float64


class Layout(eqx.Module):
    """Ordered scalar parameter names shared by independent blocks.

    Attributes:
        names: Unique scalar labels in column order.
    """

    names: tuple[str, ...] = eqx.field(static=True, converter=tuple)

    def __check_init__(self):
        """Reject ambiguous coordinates."""
        if len(set(self.names)) != len(self.names):
            raise ValueError("Parameter names must be unique")


def _cutoff(rtol):
    """Validate a user-specified relative rank threshold."""
    value = jnp.asarray(rtol)
    if value.ndim or jnp.iscomplexobj(value):
        raise ValueError("Expected a real scalar rank cutoff")
    return _checked(
        value,
        jnp.isfinite(value) & (value >= 0),
        "Expected a finite nonnegative rank cutoff",
    )


def rank_mask(values, size, rtol=None):
    """Select resolved singular values, in unit-column coordinates.

    Args:
        values: Singular values.
        size: Largest matrix dimension.
        rtol: Relative cutoff, or None for the default policy.

    Returns:
        Boolean mask in input order.
    """
    cutoff = size * eps(values) if rtol is None else _cutoff(rtol)
    return jnp.abs(values) > cutoff * jnp.maximum(
        1, jnp.max(jnp.abs(values), initial=0)
    )


def _norm(x):
    """Euclidean norm with a zero subgradient at zero."""
    square = x @ x
    return jnp.where(square == 0, 0, jnp.sqrt(jnp.where(square == 0, 1, square)))


def _supported(vt, mask, rhs, size):
    """Check each right side against the unresolved right singular vectors."""
    null = jnp.where(mask[:, None], 0, vt @ rhs)
    slack = size * eps(vt) * jnp.linalg.norm(rhs, axis=0)
    return jnp.all(jnp.linalg.norm(null, axis=0) <= slack)


def _inverse(a, s, size, rtol):
    """Use the same absolute floor as rank_mask in the fixed-rank inverse."""
    cutoff = size * eps(a) if rtol is None else _cutoff(rtol)
    peak = jax.lax.stop_gradient(jnp.max(jnp.abs(s), initial=0))
    relative = cutoff / jnp.where(peak > 0, jnp.minimum(peak, 1), 1)
    return jnp.linalg.pinv(a, rtol=relative)


@jax.custom_jvp
def _square_qr(matrix):
    """Rotate square rows without requiring every retained pivot to be live."""
    q, r = jnp.linalg.qr(matrix)
    return q, r


@_square_qr.defjvp
def _square_qr_jvp(primals, tangents):
    """Differentiate the orthogonal basis only along resolved pivots."""
    (matrix,), (tangent,) = primals, tangents
    q, r = _square_qr(matrix)
    # Q.T dA = Omega R + dR. Solve from the leftmost pivot forward.
    # A zero pivot leaves the basis arbitrary. Keep that rotation fixed
    # and let dR carry the remaining tangent, preserving d(QR) = dA.
    diagonal = jnp.diag(r)
    resolved = jnp.abs(diagonal) > matrix.shape[0] * eps(r) * jnp.linalg.norm(r, axis=0)
    safe = jnp.where(resolved, r, jnp.eye(r.shape[0], dtype=r.dtype))
    rotated = q.T @ tangent
    velocity = solve_triangular(safe.T, jnp.where(resolved, rotated, 0).T, lower=True)
    lower = jnp.tril(velocity.T, -1)
    omega = lower - lower.T
    return (q, r), (q @ omega, rotated - omega @ r)


def _stack_penalties(left, right):
    """Keep penalty rows in a basis separate from the data for projection."""
    if left is None:
        return right
    if right is None:
        return left
    return jnp.linalg.qr(jnp.vstack((left, right)), mode="r")


class Quadratic(eqx.Module):
    """Local cost c0 - g.T @ d + d.T @ H @ d / 2 in float64.

    Construct from whitened rows, optionally including prior rows, or from
    information when only products are available. A score override changes
    the linear term independently of the transformed residual. The offset
    carries constants from profiling such models.

    Attributes:
        layout: Static parameter order.
        R: Upper triangular design or None.
        z: Rotated target vector or None.
        rho: Norm of the residual outside the retained rows or None.
        g: Negative cost gradient.
    """

    layout: Layout
    R: jax.Array | None
    z: jax.Array | None
    rho: jax.Array | None
    g: jax.Array
    _information: jax.Array | None
    _offset: jax.Array
    _norms: jax.Array | None = None
    _rows: jax.Array | None = None
    _data: "Quadratic | None" = None
    _mixed: bool = eqx.field(static=True, default=False)
    _penalty: jax.Array | None = None

    def __check_init__(self):
        """Check the representation and dimensions."""
        require_float64(
            "Quadratic",
            self.g,
            self.R,
            self.z,
            self.rho,
            self._information,
            self._offset,
        )
        n = len(self.layout.names)
        if self._norms is None:
            raise ValueError("Missing column norms")
        if self.g.shape != (n,) or self._offset.shape != ():
            raise ValueError("Expected one score per parameter and a scalar offset")
        if self.R is None:
            if (
                self.z is not None
                or self.rho is not None
                or self._information is None
                or self._information.shape != (n, n)
            ):
                raise ValueError("Expected a square information matrix")
        elif (
            self.R.shape != (n, n)
            or self.z is None
            or self.z.shape != (n,)
            or self.rho is None
            or self.rho.shape != ()
            or self._information is not None
        ):
            raise ValueError("Inconsistent square-root dimensions")

    @classmethod
    def from_whitened(
        cls,
        columns,
        residual=None,
        *,
        layout=None,
        g=None,
        prior_root=None,
        prior_rhs=None,
        c0_offset=0.0,
    ):
        """Compress ||columns @ d - residual|| and optional prior rows by QR.

        Args:
            columns: Whitened design of shape (rows, parameters).
            residual: Whitened data minus model, default zero.
            layout: Parameter order, default sequential decimal names.
            g: Optional total score in layout order, including prior force.
            prior_root: Optional prior design with the same column order.
            prior_rhs: Target vector for prior rows, default zero.
            c0_offset: Data cost constant in addition to the squared residual.

        Returns:
            Compressed square-root model.
        """
        a = jnp.asarray(columns, dtype=promoted_dtype(columns))
        m, n = a.shape
        y = jnp.zeros(m, a.dtype) if residual is None else jnp.asarray(residual)
        if y.shape != (m,):
            raise ValueError("Expected one residual per row")
        data = None
        penalty = None
        if prior_root is not None:
            p = jnp.asarray(prior_root, dtype=promoted_dtype(prior_root))
            penalty = jnp.linalg.qr(p, mode="r") if p.shape[0] > n else p
            t = (
                jnp.zeros(p.shape[0], a.dtype)
                if prior_rhs is None
                else jnp.asarray(prior_rhs)
            )
            if t.shape != (p.shape[0],):
                raise ValueError("Expected one prior target per prior row")
            data = cls.from_whitened(
                a,
                y,
                layout=layout,
                c0_offset=c0_offset,
                g=None if g is None else jnp.asarray(g) - p.T @ t,
            )
            a, y = jnp.vstack((a, p)), jnp.concatenate((y, t))
        elif prior_rhs is not None:
            raise ValueError("prior_rhs needs prior_root")
        rows = a.shape[0]
        norms = jax.lax.stop_gradient(jnp.linalg.norm(a, axis=0))
        if rows < n:
            # A square orthogonal change of row basis preserves the cost
            # for every input. Freeze that rotation for differentiation:
            # QR of a zero-padded wide design has a singular derivative.
            q, _ = jnp.linalg.qr(jax.lax.stop_gradient(a[:, :rows]))
            r = jnp.pad(q.T @ a, ((0, n - rows), (0, 0)))
            r = r + jax.lax.stop_gradient(jnp.triu(r) - r)
            z = jnp.pad(q.T @ y, (0, n - rows))
            rho = jnp.zeros((), a.dtype)
        else:
            q, r = _square_qr(a) if rows == n else jnp.linalg.qr(a, mode="reduced")
            z = q.T @ y
            rho = _norm(y - q @ z)
        score = r.T @ z if g is None else jnp.asarray(g)
        return cls(
            layout or Layout(tuple(map(str, range(n)))),
            r,
            z,
            rho,
            score,
            None,
            jnp.asarray(c0_offset, dtype=a.dtype),
            norms,
            jnp.asarray(rows, dtype=jnp.int32),
            data,
            _penalty=penalty,
        )

    @classmethod
    def from_information(cls, H, g=None, *, layout=None, c0=0.0):
        """Retain a symmetric product or observed Hessian without inventing a root.

        Args:
            H: Symmetric information in layout order.
            g: Optional score in layout order.
            layout: Parameter order, default sequential decimal names.
            c0: Cost at the expansion point.

        Returns:
            Information-only model.
        """
        h = jnp.asarray(H, dtype=promoted_dtype(H))
        n = h.shape[0]
        score = jnp.zeros(n, h.dtype) if g is None else jnp.asarray(g)
        return cls(
            layout or Layout(tuple(map(str, range(n)))),
            None,
            None,
            None,
            score,
            h,
            jnp.asarray(c0, h.dtype),
            jax.lax.stop_gradient(jnp.sqrt(jnp.abs(jnp.diag(h)))),
            jnp.asarray(n, dtype=jnp.int32),
        )

    @property
    def data(self) -> "Quadratic":
        """Prior-free factor, including data constants and independent score.

        Prior removal does not commute with elimination. Select data on the
        joint factor before reducing it if a prior was present.
        """
        if self._mixed:
            raise ValueError("Select data before reducing a factor with priors")
        return self if self._data is None else self._data

    def with_prior(self, prior: "Quadratic") -> "Quadratic":
        """Stack a penalty while keeping the data rows separately.

        Args:
            prior: Independent prior in the same layout.

        Returns:
            Combined factor with its unpenalized data view.
        """
        total = self._sum(prior)
        if self._mixed:
            return replace(total, _mixed=True)
        return replace(
            total, _data=self.data, _penalty=_stack_penalties(self._penalty, prior.R)
        )

    @property
    def H(self):
        """Information in the coordinates of the layout."""
        return self._information if self.R is None else self.R.T @ self.R

    @property
    def c0(self):
        """Cost at zero displacement."""
        if self.R is None:
            return self._offset
        return self._offset + (self.z @ self.z + self.rho**2) / 2

    def rank(self, rtol=None):
        """Numerical rank of the supplied rows, including any prior.

        Args:
            rtol: Relative cutoff, or None for the default policy.

        Returns:
            Number of resolved directions.
        """
        if self.R is None:
            raise ValueError("Rank requires a root")
        a = self.R / jnp.where(self._norms > 0, self._norms, 1)
        s = jnp.linalg.svd(a, compute_uv=False)
        return rank_mask(s, jnp.maximum(self._rows, self.g.size), rtol).sum()

    def principal_cosines(self, left, right):
        """Cosines between two column groups, zero padded for null directions.

        Use a data-only quadratic for data-only angles.

        Args:
            left: First group of column indices.
            right: Second group of column indices.

        Returns:
            Cosines in decreasing order.
        """
        if self.R is None:
            raise ValueError("Angles require a root")
        bases = []
        for indices in (left, right):
            ix = jnp.asarray(indices, dtype=jnp.int32)
            norms = self._norms[ix]
            a = self.R[:, ix] / jnp.where(norms > 0, norms, 1)
            u, s, _ = jnp.linalg.svd(a, full_matrices=False)
            bases.append(u * rank_mask(s, jnp.maximum(self._rows, self.g.size)))
        return jnp.linalg.svd(bases[0].T @ bases[1], compute_uv=False)

    def solve(self, rhs):
        """Solve a nonsingular system for one or more right sides.

        Args:
            rhs: Vector or matrix with parameters on the first axis.

        Returns:
            Solution with the shape of rhs.
        """
        if self.R is None:
            return jnp.linalg.solve(self.H, rhs)
        return solve_triangular(self.R, solve_triangular(self.R.T, rhs, lower=True))

    def covariance(self, *, rtol=None):
        """Inverse, or a truncated pseudoinverse with explicit relative cutoff.

        Args:
            rtol: Relative cutoff, or None for the default policy.

        Returns:
            Square covariance in layout order.
        """
        if rtol is None:
            return self.solve(jnp.eye(self.g.size, dtype=self.g.dtype))
        rtol = _cutoff(rtol)
        if self.R is None:
            return jnp.linalg.pinv(self.H, rtol=rtol, hermitian=True)
        inverse = jnp.linalg.pinv(self.R, rtol=rtol)
        return inverse @ inverse.T

    def step(self):
        """Return the optimum displacement and predicted cost decrease.

        Returns:
            Displacement and half the score dotted with it.
        """
        d = self.solve(self.g)
        return d, self.g @ d / 2

    def logdet(self):
        """Log absolute determinant of the information.

        Returns:
            Scalar natural log absolute determinant.
        """
        if self.R is None:
            return jnp.linalg.slogdet(self.H)[1]
        return 2 * jnp.log(jnp.abs(jnp.diag(self.R))).sum()

    def add(self, other):
        """Stack independent factors in identical coordinates.

        Both contribute data. Use with_prior to mark a penalty explicitly.

        Args:
            other: Independent quadratic with the same layout.

        Returns:
            Joint model with summed scores.
        """
        total = self._sum(other)
        if self._mixed or other._mixed:
            return replace(total, _mixed=True)
        if self._data is not None or other._data is not None:
            return replace(
                total,
                _data=self.data._sum(other.data),
                _penalty=_stack_penalties(self._penalty, other._penalty),
            )
        return total

    def _sum(self, other):
        """Add costs without assigning prior roles."""
        if self.layout.names != other.layout.names:
            raise ValueError("Parameter layouts differ")
        if self.R is None or other.R is None:
            g = self.g + other.g
            block = Quadratic.from_information(
                self.H + other.H, g, layout=self.layout, c0=self.c0 + other.c0
            )
            return replace(block, _norms=jnp.hypot(self._norms, other._norms))
        block = Quadratic.from_whitened(
            jnp.vstack((self.R, other.R)),
            jnp.concatenate((self.z, other.z)),
            layout=self.layout,
        )
        g = block.g + (self._extra_score + other._extra_score)
        rho = _norm(jnp.stack((self.rho, other.rho, block.rho)))
        return Quadratic(
            self.layout,
            block.R,
            block.z,
            rho,
            g,
            None,
            self._offset + other._offset,
            jnp.hypot(self._norms, other._norms),
            self._rows + other._rows,
        )

    @property
    def _extra_score(self):
        """Linear term independent of the row target."""
        return self.g - self.R.T @ self.z

    def recenter(self, delta) -> "Quadratic":
        """Express the same cost about a new origin.

        Args:
            delta: Displacement of the new origin in layout order.

        Returns:
            Cost of delta + u as a function of u.
        """
        delta = jnp.asarray(delta)
        if delta.shape != self.g.shape:
            raise ValueError("Expected one displacement per parameter")
        data = None if self._data is None else self._data.recenter(delta)
        if self.R is None:
            change = self.H @ delta
            return replace(
                self,
                g=self.g - change,
                _data=data,
                _offset=self.c0 + delta @ (change / 2 - self.g),
            )
        shift = self.R @ delta
        # The part of the score independent of z also moves the constant.
        return replace(
            self,
            z=self.z - shift,
            g=self.R.T @ (self.z - shift) + self._extra_score,
            _offset=self._offset - delta @ self._extra_score,
            _data=data,
        )

    def substitute(self, delta, transform, *, layout: Layout) -> "Quadratic":
        """Restrict the cost to d = delta + transform @ u.

        Args:
            delta: Origin in the input coordinates.
            transform: Matrix of shape (input size, output size).
            layout: Names of the coordinates of u.

        Returns:
            Cost in u without any change of density.
        """
        return self.recenter(delta)._linear(jnp.asarray(transform), layout)

    def embed(self, layout: Layout) -> "Quadratic":
        """Insert zero columns and permute by name.

        Args:
            layout: Target containing every input name.

        Returns:
            Cost independent of all newly introduced parameters.
        """
        indices = [layout.names.index(name) for name in self.layout.names]
        ix = jnp.asarray(indices, dtype=jnp.int32)
        selection = jnp.eye(len(layout.names), dtype=self.g.dtype)[ix]
        return self._linear(selection, layout)

    def _linear(self, transform, layout):
        """Apply a linear substitution to both data and prior."""
        if transform.shape != (self.g.size, len(layout.names)):
            raise ValueError("Transform dimensions disagree with layouts")
        data = None if self._data is None else self._data._linear(transform, layout)
        # Measure cancellation against the contributions before summation.
        norms = jax.lax.stop_gradient(self._norms @ jnp.abs(transform))
        if self.R is None:
            return replace(
                self,
                layout=layout,
                _information=transform.T @ self.H @ transform,
                _norms=norms,
                g=transform.T @ self.g,
                _data=data,
            )
        block = Quadratic.from_whitened(
            self.R @ transform, self.z, layout=layout, c0_offset=self._offset
        )
        return replace(
            block,
            g=block.g + transform.T @ self._extra_score,
            rho=_norm(jnp.stack((self.rho, block.rho))),
            _norms=norms,
            _penalty=None if self._penalty is None else self._penalty @ transform,
            _rows=self._rows,
            _data=data,
            _mixed=self._mixed,
        )

    def _partition(self, keep):
        """Split coordinates in requested and complementary layout order."""
        keep = tuple(keep)
        if len(set(keep)) != len(keep) or any(k < 0 or k >= self.g.size for k in keep):
            raise ValueError("Invalid or repeated parameter index")
        return keep, tuple(k for k in range(self.g.size) if k not in keep)

    def condition(self, keep):
        """Fix omitted coordinates to zero and retain the requested order.

        Args:
            keep: Static sequence of retained parameter indices.

        Returns:
            Restricted model ordered as requested.
        """
        keep, _ = self._partition(keep)
        layout = Layout(tuple(self.layout.names[k] for k in keep))
        ix = jnp.asarray(keep, dtype=jnp.int32)
        data = None if self._data is None else self._data.condition(keep)
        if self.R is None:
            return replace(
                self,
                layout=layout,
                _information=self.H[ix][:, ix],
                _norms=self._norms[ix],
                g=self.g[ix],
                _data=data,
            )
        block = Quadratic.from_whitened(self.R[:, ix], self.z, layout=layout)
        return Quadratic(
            layout,
            block.R,
            block.z,
            _norm(jnp.stack((self.rho, block.rho))),
            block.g + self._extra_score[ix],
            None,
            self._offset,
            self._norms[ix],
            self._rows,
            data,
            self._mixed,
            None if self._penalty is None else self._penalty[:, ix],
        )

    def marginalize(self, keep, *, rtol=None):
        """Deprecated alias for profile.

        Args:
            keep: Retained indices.
            rtol: Relative rank cutoff.

        Returns:
            Profiled cost.
        """
        warnings.warn(
            "marginalize is deprecated. Use profile for minimization or "
            "integrate for a Gaussian integral.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.profile(keep, rtol=rtol)

    def profile(self, keep, *, rtol=None):
        """Profile omitted coordinates, dropping the integration normalization.

        Indices are static. A singular nuisance block must support the score
        and every coupling to the retained coordinates. Negative nuisance
        curvature or an unsupported force makes the profile unbounded.

        Args:
            keep: Static sequence of retained parameter indices.
            rtol: Relative cutoff, or None for the default policy.

        Returns:
            Profile model ordered as requested.
        """
        return self._eliminate(keep, rtol, integrate=False)

    def integrate(self, keep, *, rtol=None) -> "Quadratic":
        """Integrate exp(-cost) over omitted unconstrained coordinates.

        Args:
            keep: Static retained indices in output order.
            rtol: Relative cutoff for the proper eliminated block.

        Returns:
            Negative log integral including the Gaussian volume factor.
        """
        return self._eliminate(keep, rtol, integrate=True)

    def _eliminate(self, keep, rtol, *, integrate):
        """Eliminate once, using the same pivots for the cost and volume."""
        keep, omit = self._partition(keep)
        if not omit:
            if rtol is not None:
                self = _checked(self, _cutoff(rtol) >= 0, "Invalid rank cutoff")
            return self.condition(keep)
        mixed = self._mixed or self._data is not None
        n = len(omit)
        normalizer = n * jnp.log(two_pi) / 2 if integrate else 0
        layout = Layout(tuple(self.layout.names[k] for k in keep))
        i = jnp.asarray(keep, dtype=jnp.int32)
        j = jnp.asarray(omit)
        scale = jnp.where(self._norms[j] > 0, self._norms[j], 1)
        size = jnp.maximum(self._rows, self.g.size)
        if self.R is None:
            a = self.H[j][:, j] / jnp.outer(scale, scale)
            b = self.H[j][:, i] / scale[:, None]
            score = self.g[j] / scale
            rhs = jnp.column_stack((b, score))
            eig, basis = jnp.linalg.eigh(jax.lax.stop_gradient(a))
            mask = rank_mask(eig, size, rtol)
            regular = jnp.all(mask & (eig > 0))
            constant = self.c0
            if integrate:
                a = _checked(a, regular, "Gaussian integral requires proper directions")
                x = jnp.linalg.solve(a, rhs)
                constant = (
                    constant
                    + jnp.linalg.slogdet(a)[1] / 2
                    + jnp.log(scale).sum()
                    - normalizer
                )
            else:
                negative = (eig < 0) & rank_mask(eig, size)
                bounded = ~jnp.any(negative) & _supported(basis.T, mask, rhs, size)
                a = _checked(a, bounded, "Profile is unbounded in omitted directions")
                x = _inverse(a, eig, size, rtol) @ rhs
            h = self.H[i][:, i] - b.T @ x[:, :-1]
            result = Quadratic.from_information(
                (h + h.T) / 2,
                self.g[i] - b.T @ x[:, -1],
                layout=layout,
                c0=constant - score @ x[:, -1] / 2,
            )
            return replace(
                result, _norms=self._norms[i], _rows=self._rows, _mixed=mixed
            )

        a, b = self.R[:, j] / scale, self.R[:, i]
        # Eliminate the row target algebraically. Only an independent
        # linear term requires a correction to the minimum.
        extra = self._extra_score
        score = extra[j] / scale
        _, s, vt = jnp.linalg.svd(jax.lax.stop_gradient(a), full_matrices=False)
        mask = rank_mask(s, size, rtol)
        regular = jnp.all(mask)
        if not integrate:
            score = _checked(
                score,
                _supported(vt, mask, score[:, None], size),
                "Profile is unbounded in omitted directions",
            )
        identity = jnp.eye(self.g.size, dtype=a.dtype)

        def full():
            # vmap evaluates both branches, including their derivatives.
            matrix = jnp.where(regular, jnp.column_stack((a, b)), identity)
            q, r = _square_qr(matrix)
            z = q.T @ self.z
            t = solve_triangular(r[:n, :n].T, score, lower=True)
            offset = self._offset - t @ (z[:n] + t / 2)
            if integrate:
                logdet = jnp.log(jnp.abs(jnp.diag(r[:n, :n]))).sum()
                offset = offset + logdet + jnp.log(scale).sum() - normalizer
            return (
                r[n:, n:],
                z[n:],
                r[n:, n:].T @ z[n:] + (extra[i] - r[:n, n:].T @ t),
                offset,
                self.rho,
            )

        def deficient():
            # pinv has a fixed-rank derivative even at repeated singular values.
            inverse = _inverse(a, s, size, rtol)
            t = inverse.T @ score
            y = a @ (inverse @ self.z)
            projected = b - a @ (inverse @ b)
            block = Quadratic.from_whitened(
                jnp.where(regular, identity[:, n:], projected), self.z - y
            )
            return (
                block.R,
                block.z,
                block.g + (extra[i] - b.T @ t),
                self._offset - t @ (self.z + t / 2),
                _norm(jnp.stack((self.rho, block.rho))),
            )

        if integrate:
            r, z, g, offset, rho = _checked(
                full(),
                regular,
                "Gaussian integral requires proper directions (no flat columns)",
            )
        else:
            r, z, g, offset, rho = jax.lax.cond(regular, full, deficient)
        return Quadratic(
            layout,
            r,
            z,
            rho,
            g,
            None,
            offset,
            self._norms[i],
            self._rows,
            _mixed=mixed,
        )

    def _proper(self, rtol=None):
        """Require positive curvature in every direction, independent of units."""
        if self.R is None:
            scale = jnp.where(self._norms > 0, self._norms, 1)
            eig = jnp.linalg.eigvalsh(self.H / jnp.outer(scale, scale))
            valid = jnp.all(
                (eig > 0) & rank_mask(eig, jnp.maximum(self._rows, self.g.size), rtol)
            )
        else:
            valid = self.rank(rtol) == self.g.size
        return _checked(
            self,
            valid,
            "Gaussian directions must be proper (no flat or negative curvature)",
        )

    def conditional(self, keep, values) -> tuple[jax.Array, jax.Array]:
        """Recover eliminated coordinates given a retained displacement.

        Args:
            keep: Retained parameter indices in the order of values.
            values: Displacements of the retained coordinates.

        Returns:
            Conditional mean and covariance in original omitted-column order.
        """
        keep, omit = self._partition(keep)
        values = jnp.asarray(values)
        if values.shape != (len(keep),):
            raise ValueError("Expected one value per retained parameter")
        delta = (
            jnp.zeros_like(self.g).at[jnp.asarray(keep, dtype=jnp.int32)].set(values)
        )
        conditional = self.recenter(delta).condition(omit)._proper()
        return conditional.solve(conditional.g), conditional.covariance()

    def pushforward(self, transform, *, layout: Layout, offset=None) -> "Quadratic":
        """Push the density to offset + transform @ d, preserving total mass.

        Requires a proper Gaussian and independent output rows. Use variance
        for an individual estimand of an improper model.

        Args:
            transform: Matrix of shape (output size, input size).
            layout: Names of the output coordinates.
            offset: Translation in output coordinates, default zero.

        Returns:
            Negative log density with respect to the output volume element.
        """
        matrix = jnp.asarray(transform)
        m = len(layout.names)
        if matrix.shape != (m, self.g.size) or m > self.g.size:
            raise ValueError("Expected one independent row per output")
        source = self._proper()
        if source.R is None:
            mean, decrease = source.step()
            minimum = source.c0 - decrease
        else:
            extra = source._extra_score
            correction = solve_triangular(source.R.T, extra, lower=True)
            mean = solve_triangular(source.R, source.z + correction)
            minimum = (
                source._offset
                + source.rho**2 / 2
                - correction @ (source.z + correction / 2)
            )
        center = matrix @ mean
        if offset is not None:
            offset = jnp.asarray(offset)
            if offset.shape != (m,):
                raise ValueError("Expected one offset per output")
            center = center + offset
        # The columns of W have Gram matrix equal to the output covariance.
        # Invert its triangular root without ever squaring its condition number.
        root = source.R if source.R is not None else jnp.linalg.cholesky(source.H).T
        w = solve_triangular(root.T, matrix.T, lower=True)
        norms = jnp.linalg.norm(w, axis=0)
        singular = jnp.linalg.svd(w / jnp.where(norms > 0, norms, 1), compute_uv=False)
        w = _checked(
            w,
            jnp.all(rank_mask(singular, self.g.size)),
            "Pushforward needs independent output rows",
        )
        _, upper = jnp.linalg.qr(w)
        design = solve_triangular(upper.T, jnp.eye(m, dtype=self.g.dtype), lower=True)
        # Match the integral of the two densities, including input constants.
        volume = (source.logdet() - (self.g.size - m) * jnp.log(two_pi)) / 2
        minimum = minimum + volume + jnp.log(jnp.abs(jnp.diag(upper))).sum()
        target = design @ center
        if self.R is None:
            result = Quadratic.from_information(
                design.T @ design,
                design.T @ target,
                layout=layout,
                c0=minimum + target @ target / 2,
            )
        else:
            result = Quadratic.from_whitened(
                design, target, layout=layout, c0_offset=minimum
            )
        return replace(result, _mixed=self._mixed or self._data is not None)

    def variance(self, weights, *, rtol=None) -> jax.Array:
        """Variance of a linear estimand, infinite if it sees a null direction.

        Args:
            weights: One coefficient per parameter.
            rtol: Relative cutoff on the unit-column root.

        Returns:
            Squared width on the supported subspace or positive infinity.
        """
        if self.R is None:
            raise ValueError("Estimability requires a root")
        weights = jnp.asarray(weights)
        if weights.shape != self.g.shape:
            raise ValueError("Expected one weight per parameter")
        if jnp.iscomplexobj(weights):
            raise ValueError("Expected real weights")
        weights = _checked(
            weights, jnp.all(jnp.isfinite(weights)), "Expected finite weights"
        )
        scale = jnp.where(self._norms > 0, self._norms, 1)
        a = self.R / scale
        _, s, vt = jnp.linalg.svd(jax.lax.stop_gradient(a), full_matrices=False)
        size = jnp.maximum(self._rows, self.g.size)
        mask = rank_mask(s, size, rtol)
        scaled = weights / scale
        structural = jnp.all(self.R == 0, axis=0)
        supported = jnp.all(~structural | (weights == 0)) & _supported(
            vt, mask, scaled[:, None], size
        )
        solution = _inverse(a, s, size, rtol).T @ scaled
        return jnp.where(supported, solution @ solution, jnp.inf)

    def absorbed_fraction(self, signals, nuisance) -> dict[str, jax.Array]:
        """Report the fraction of each signal's information absorbed by a fit.

        Uses data columns for the cross products and signal power, and all
        rows (including penalties) for the nuisance solve. A zero signal has
        no defined fraction. Dependent nuisance columns share one subspace.

        Args:
            signals: Sequence of signal names in the layout.
            nuisance: Disjoint sequence of nuisance names in the layout.

        Returns:
            Absorbed information fraction keyed by signal name.
        """
        data = self.data
        if self.R is None or data.R is None:
            raise ValueError("Absorption requires a root")
        signals, nuisance = tuple(signals), tuple(nuisance)
        names = self.layout.names
        indices = tuple(names.index(name) for name in signals + nuisance)
        self._partition(indices)
        i = jnp.asarray(indices[: len(signals)], dtype=jnp.int32)
        j = jnp.asarray(indices[len(signals) :], dtype=jnp.int32)
        p = data.R[:, i]
        power = jnp.sum(p**2, axis=0)
        power = _checked(power, jnp.all(power > 0), "Signal has zero data power")
        scale = jnp.where(self._norms[j] > 0, self._norms[j], 1)
        a = data.R[:, j]
        if self._penalty is not None:
            a = jnp.vstack((a, self._penalty[:, j]))
            p = jnp.pad(p, ((0, self._penalty.shape[0]), (0, 0)))
        # Project in one row basis. Forming cross products before solving
        # amplifies roundoff for nearly collinear nuisance columns.
        u, s, _ = jnp.linalg.svd(a / scale, full_matrices=False)
        mask = rank_mask(s, jnp.maximum(self._rows, self.g.size))
        projection = jnp.where(mask[:, None], u.T @ p, 0)
        fractions = jnp.sum(projection**2, axis=0) / power
        return dict(zip(signals, fractions, strict=True))

    def equilibrate(self):
        """Return a unit absolute diagonal model and its coordinate divisors.

        Returns:
            Rescaled quadratic and per-coordinate divisors.
        """
        scale = jnp.sqrt(jnp.abs(jnp.diag(self.H)))
        scale = jnp.where(scale > 0, scale, 1)
        data = (
            None
            if self._data is None
            else self._data._linear(jnp.diag(1 / scale), self.layout)
        )
        if self.R is None:
            return replace(
                self,
                _information=self.H / jnp.outer(scale, scale),
                _norms=self._norms / scale,
                g=self.g / scale,
                _data=data,
            ), scale
        return Quadratic(
            self.layout,
            self.R / scale,
            self.z,
            self.rho,
            (self.R / scale).T @ self.z + self._extra_score / scale,
            None,
            self._offset,
            self._norms / scale,
            self._rows,
            data,
            self._mixed,
            None if self._penalty is None else self._penalty / scale,
        ), scale

    def resolution(self, data):
        """Map injected displacements to fitted ones for a given data block.

        Args:
            data: Unpenalized measurement model.

        Returns:
            Square response matrix.
        """
        if self.layout.names != data.layout.names:
            raise ValueError("Parameter layouts differ")
        return self.solve(data.H)

    def logdet_gain(self, prior):
        """Gaussian entropy reduction relative to a proper prior, in nats.

        Args:
            prior: Prior model with the same layout.

        Returns:
            Scalar gain in nats.
        """
        if self.layout.names != prior.layout.names:
            raise ValueError("Parameter layouts differ")
        return (self.logdet() - prior.logdet()) / 2
