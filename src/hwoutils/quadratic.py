"""Dense real linearized models in square-root coordinates."""

import equinox as eqx
import jax
import jax.numpy as jnp
from jax.scipy.linalg import solve_triangular

from hwoutils import linalg
from hwoutils.numerics import safe_norm
from hwoutils.precision import require_float64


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
    ):
        """Compress ||columns @ d - residual|| and optional prior rows by QR.

        Args:
            columns: Whitened design of shape (rows, parameters).
            residual: Whitened data minus model, default zero.
            layout: Parameter order, default sequential decimal names.
            g: Optional score in layout order.
            prior_root: Optional prior design with the same column order.
            prior_rhs: Target vector for prior rows, default zero.

        Returns:
            Compressed square-root model.
        """
        a = jnp.asarray(columns)
        m, n = a.shape
        y = jnp.zeros(m, a.dtype) if residual is None else jnp.asarray(residual)
        if y.shape != (m,):
            raise ValueError("Expected one residual per row")
        if prior_root is not None:
            p = jnp.asarray(prior_root)
            t = (
                jnp.zeros(p.shape[0], a.dtype)
                if prior_rhs is None
                else jnp.asarray(prior_rhs)
            )
            if t.shape != (p.shape[0],):
                raise ValueError("Expected one prior target per prior row")
            a, y = jnp.vstack((a, p)), jnp.concatenate((y, t))
        elif prior_rhs is not None:
            raise ValueError("prior_rhs needs prior_root")
        rows = a.shape[0]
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
            q, r = jnp.linalg.qr(a, mode="reduced")
            z = q.T @ y
            rho = safe_norm(y - q @ z)
        score = r.T @ z if g is None else jnp.asarray(g)
        return cls(
            layout or Layout(tuple(map(str, range(n)))),
            r,
            z,
            rho,
            score,
            None,
            jnp.zeros_like(rho),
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
        h = jnp.asarray(H)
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
            rtol: Share of the largest eigenvalue of the information below which
                a direction counts as unmeasured, or None to invert all of it.

        Returns:
            Square covariance in layout order.
        """
        if rtol is None:
            return self.solve(jnp.eye(self.g.size, dtype=self.g.dtype))
        if self.R is None:
            return linalg.pinv(self.H, rtol=rtol, hermitian=True)
        # The singular values of the root are the roots of those eigenvalues.
        inverse = linalg.pinv(self.R, rtol=jnp.sqrt(rtol))
        return inverse @ inverse.T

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

        Args:
            other: Independent quadratic with the same layout.

        Returns:
            Joint model with summed scores.
        """
        if self.layout.names != other.layout.names:
            raise ValueError("Parameter layouts differ")
        g = self.g + other.g
        if self.R is None or other.R is None:
            return Quadratic.from_information(
                self.H + other.H, g, layout=self.layout, c0=self.c0 + other.c0
            )
        block = Quadratic.from_whitened(
            jnp.vstack((self.R, other.R)),
            jnp.concatenate((self.z, other.z)),
            layout=self.layout,
            g=g,
        )
        rho = safe_norm(jnp.stack((self.rho, other.rho, block.rho)))
        return Quadratic(
            self.layout,
            block.R,
            block.z,
            rho,
            g,
            None,
            self._offset + other._offset,
        )
