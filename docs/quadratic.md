# Working with quadratic costs

A `Quadratic` represents the cost
$L(d)=c_0-g^T d+\|R d\|^2/2$ in float64. A `Layout` assigns one name to
each column. Use `embed(layout)` to align two sets of names before adding
independent factors. Each new column carries zero information.

## Keeping data and priors separate

`Quadratic.from_whitened(A, y)` compresses the cost $\|A d-y\|^2/2$.
Use `c0_offset` for an additional constant such as the normalization of the
measurement density. Supply `g` to override the total score independently of
the rows. With `prior_root=P` and `prior_rhs=t`, the prior contributes
$P^T t$ to that total.

Use `data.with_prior(prior)` to attach a separate quadratic penalty.
`joint.data` retrieves the data factor for a different prior or for
data-only rank and angle diagnostics. Ordinary `add` treats both inputs
as independent evidence, preserving any explicitly marked prior contributions.

For a layout containing a signal named `flux` and a background named
`sky`, `joint.absorbed_fraction(("flux",), ("sky",))["flux"]` gives the
fraction of signal information the background fit absorbs. The denominator
uses the data column alone. The background fit includes its prior.
The projection uses the same resolved nuisance directions as elimination.
Signal entries in penalty rows are zero.

## Choosing a reduction

For a model ordered as `("flux", "sky")`, keeping index zero gives three
different costs.

| Operation | Treatment of sky |
| --- | --- |
| `condition((0,))` | Fix its displacement to zero. |
| `profile((0,))` | Minimize over its displacement. The deprecated `marginalize` has this meaning. |
| `integrate((0,))` | Integrate the density over its displacement, including the Gaussian volume. |

Profiling requires a positive semidefinite eliminated block. A flat
direction is allowed only when the omitted score and all couplings to
retained coordinates have zero component along it. Otherwise the minimum
is unbounded and `profile` raises. Retained curvature may be indefinite.

For an eliminated block of size $k$, integration adds
$(\log\det H_{aa}-k\log(2\pi))/2$ to the profile cost. The block must be
positive definite. To recover the sky distribution given a fitted flux
displacement, call `joint.conditional((0,), values)` on the joint model.
It returns the mean and covariance in omitted column order. Select
`joint.data` **before** eliminating coordinates if the desired reduction
excludes priors. A prior on a shared nuisance changes the reduced
likelihood and cannot in general be removed afterward.

## Changing coordinates

`recenter(delta)` moves the origin. `substitute(delta, T, layout=...)`
evaluates $L(\Delta+Tu)$ without adjusting the volume element.
`pushforward(T, offset=..., layout=...)` transports a proper Gaussian
density to the outputs $Td+b$ and preserves its total mass, including
when there are fewer outputs than inputs.

For a rank-deficient design, use `variance(weights)` to ask about a
particular linear combination. A row measuring only $x+y$ gives finite
variance for weights `[1., 1.]` and infinite variance for `[1., 0.]`.
The support test uses the root in unit-column coordinates and retains
the original column scales through elimination. A substitution measures
each new column against the sum of its input contributions in absolute
value. This keeps roundoff from masquerading as information after
cancellation. A nonzero weight on a zero column always gives infinite
variance. Weights must be real and finite, and relative rank cutoffs
must be finite and nonnegative. A model built
from `from_information` can retain an indefinite Hessian and has no root
for this diagnostic.
