"""
First-order expansion in ``Delta_beta`` of the asymptotic PAL filter for the SIR model
with a single change in ``beta``.

The module implements, in pure ``float64`` numpy,

*  the deterministic (N -> infinity) trajectory ``alpha_t`` and the deterministic
   observation sequence ``nu_t = q .* alpha_t`` of the *true* two-regime model;
*  the asymptotic PAL filter ``lambda_t``, ``lambda_{t|t-1}``, ``mu_t`` run at an
   arbitrary *null* (single-regime) parameter vector;
*  the exact ``-C_T = sum_t KL( Pois(nu_t) || Pois(mu_t) )`` and its exact minimiser
   over the null parameters;
*  the first-order sensitivities ``Delta_lambda``, ``Delta_mu`` and the resulting
   ``O(Delta_beta^2)`` expansion of ``-C_T``, together with the *exact* solution of
   the inner minimisation (it is a linear least-squares problem, see below).

Conventions
-----------
Everything follows the EpiC package's ``AsymptoticSIR`` **exactly**:

``AsymptoticSIR.make_K`` builds

    p_SI(t) = 1 - exp(-beta_t * abar_I(t)),      abar_I(t) = alpha_I(t) / sum(alpha(t))
    p_IR    = 1 - exp(-gamma)

so that, writing ``E_t = exp(-beta_t * abar_I(t))`` and ``G = exp(-gamma)``,

    alpha_S[t+1] = alpha_S[t] * E_t
    alpha_I[t+1] = alpha_S[t] * (1 - E_t) + alpha_I[t] * G
    alpha_R[t+1] = alpha_R[t] + alpha_I[t] * (1 - G)

Note the direction of the exponentials: ``E_t`` is the probability of *staying*
susceptible and ``G`` the probability of *staying* infected.

Changepoint indexing
--------------------
``theory.tex`` indexes a parameter by the transition it drives *into*
(eq. ``rec:DGP_asym``: ``alpha_t = [alpha_{t-1}^T K_{alpha_{t-1}}(theta_t)]^T``), while
``ModelGeneric.choose_param`` indexes by the *source* state.  The two conventions agree
on ``tau``: ``beta(theta_t) = beta_0`` for ``t <= tau`` means the transitions into times
``1..tau`` are pre-change, and ``choose_param`` with ``cpts=[tau]`` likewise assigns
``beta_0`` to the source-indexed transitions ``t = 0, ..., tau-1``.  **The paper's tau
equals EpiC's ``cpts`` exactly -- there is no off-by-one between them.**  In source-index
form,

    beta^0 = beta_t + delta_t * Delta_beta,     delta_t = delta      for t <  tau
                                                delta_t = delta - 1  for t >= tau

This ``t < tau`` cut is what :func:`delta_lambda` implements, and -- since the revision
of Proposition 4 -- what the write-up states as well: ``beta_t`` is attached to the step
``t -> t+1``, so it equals ``beta(theta_{t+1})`` and must switch one step before the
``into``-indexed parameter does.

Where the coefficients are evaluated
------------------------------------
``alpha_t`` and ``beta_t`` themselves depend on ``Delta_beta`` for ``t > tau``.  Writing
``beta^0 = beta_t + delta_t Delta_beta`` and then linearising about a *fixed* ``alpha``
is nevertheless **exactly** equivalent to the honest total derivative in which ``alpha``
also moves -- the ``delta_t`` device absorbs that dependence, because
``d beta^0/d Delta_beta - d beta_t/d Delta_beta = delta - 1{t >= tau} = delta_t``.  This
is a difference-of-recursions identity, verified here to ~1e-15 by complex-step
differentiation, and is *not* an approximation.

What does matter is *which* ``alpha`` you hand :func:`delta_lambda`.  Passing the true
two-regime trajectory at a finite ``Delta_beta`` gives a legitimate first-order expansion,
but its leading "constant" then drifts by ``O(Delta_beta)``; only the ``Delta_beta = 0``
baseline (a single regime at ``beta_0`` throughout) yields the ``Delta_beta``-independent
constant that Assumption ``largeKLalternative`` needs.  Use :func:`baseline` /
:func:`baseline_alpha` to obtain it, or ``predict_neg_C_T(..., baseline=True)`` (the
default), which freezes it for you.

Array layout
------------
``alpha`` and ``nu`` have shape ``(T+1, 3)`` with columns ``(S, I, R)`` and row ``t``
holding time ``t``.  ``nu[0]`` is *not* part of the likelihood: ``C_T`` sums ``t = 1..T``.
EpiC's ``simulate`` returns ``alpha`` with ``T+1`` rows but ``nu`` with only ``T`` rows,
i.e. ``epic_nu[i] == nu[i+1]``; :func:`alpha_from_epic` re-aligns them for you.

The inner minimisation is linear least squares
----------------------------------------------
``Delta_lambda`` obeys a linear recursion whose inhomogeneous terms are affine in
``(delta, Delta_gamma, Delta_qI, Delta_piI)``, so ``Delta_mu`` -- and therefore the
residual vector whose squared norm is minimised -- is affine in those four scalars.
The minimisation in the ``-C_T`` formula is consequently an ordinary linear least-squares
problem with a closed-form solution; :func:`minimise_neg_C_T` uses it and cross-checks
against a generic optimiser.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, replace
from typing import Iterable, Sequence

import numpy as np

__all__ = [
    "SIRParams",
    "NullPerturbation",
    "NullParams",
    "PARAM_NAMES",
    "ALL_PARAM_NAMES",
    "baseline",
    "baseline_alpha",
    "forward_alpha",
    "forward_lambda",
    "poisson_kl",
    "neg_C_T_exact",
    "minimise_neg_C_T_exact",
    "delta_lambda",
    "residual_vector",
    "neg_C_T_second_order",
    "minimise_neg_C_T",
    "predict_neg_C_T",
    "alpha_from_epic",
    "zero_mode",
    "FirstOrderDegeneracy",
]

PARAM_NAMES = ("delta", "Delta_gamma", "Delta_qI", "Delta_piI")
#: ``PARAM_NAMES`` plus ``Delta_piR``.  On the ``Delta_beta = 0`` baseline, freeing
#: ``Delta_piR`` makes the first-order problem *exactly* rank-deficient (see
#: :func:`zero_mode`), so the minimum value is unchanged but the argmin is not unique; on a
#: two-regime trajectory it instead drives the minimiser to an inadmissible ``theta^{*,0}``
#: whose magnitude diverges like ``1/Delta_beta``.  Either way it is not something to
#: minimise over, which is why it is not in the default set.
ALL_PARAM_NAMES = PARAM_NAMES + ("Delta_piR",)

#: Relative least-squares residual below which the change is treated as first-order
#: unidentifiable: ``||A x_hat + b|| / ||b||``.  At ``tau = 1`` with the four-parameter
#: null this is ~4e-16.
DEGENERACY_TOL = 1e-8


class FirstOrderDegeneracy(UserWarning):
    """The leading ``Delta_beta^2`` coefficient is zero to numerical precision.

    The no-change model can reproduce the change to first order, so
    ``-C_T = o(Delta_beta^2)`` and any bound built on the quadratic term is vacuous.
    Raised by :func:`minimise_neg_C_T`, whose docstring explains the ``tau = 1`` case; also
    raised, with a different message, when the design is merely rank-deficient (the value is
    then still correct but the argmin is not unique -- see :func:`zero_mode`).
    """


# --------------------------------------------------------------------------- #
#  parameter containers
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class SIRParams:
    """True parameters of the two-regime SIR model.

    ``beta_0`` applies to the transitions ``t = 0..tau-1`` and ``beta_1`` to
    ``t = tau..T-1``.  ``p_0I`` / ``p_0R`` follow ``AsymptoticSIR.make_p_0``:
    ``pi = ((1 - p_0R)(1 - p_0I), (1 - p_0R) p_0I, p_0R)``.
    """

    beta_0: float
    beta_1: float
    gamma: float
    q_I: float
    p_0I: float
    p_0R: float = 0.0
    q_S: float = 0.0
    q_R: float = 0.0

    @property
    def delta_beta(self) -> float:
        return self.beta_1 - self.beta_0

    @property
    def pi_0(self) -> np.ndarray:
        return np.array(
            [
                (1.0 - self.p_0R) * (1.0 - self.p_0I),
                (1.0 - self.p_0R) * self.p_0I,
                self.p_0R,
            ],
            dtype=float,
        )

    @property
    def q(self) -> np.ndarray:
        return np.array([self.q_S, self.q_I, self.q_R], dtype=float)


@dataclass(frozen=True)
class NullPerturbation:
    """First-order description of the best no-change parameter vector.

        beta^0    = beta_t + delta_t * Delta_beta
        gamma^0   = gamma  + Delta_gamma * Delta_beta
        q_I^0     = q_I    + Delta_qI    * Delta_beta
        pi^{0,I}  = pi^I   + Delta_piI   * Delta_beta
        pi^{0,R}  = pi^R   + Delta_piR   * Delta_beta
        pi^{0,S}  = pi^S   - (Delta_piI + Delta_piR) * Delta_beta

    ``Delta_piR`` is kept for completeness; with ``p_0R`` fixed (the setting of
    ``theory.tex``) it is zero, and then ``Delta_pi_S = -Delta_piI``.
    """

    delta: float = 0.0
    Delta_gamma: float = 0.0
    Delta_qI: float = 0.0
    Delta_piI: float = 0.0
    Delta_piR: float = 0.0

    def as_vector(self) -> np.ndarray:
        return np.array(
            [self.delta, self.Delta_gamma, self.Delta_qI, self.Delta_piI], dtype=float
        )

    @classmethod
    def from_vector(cls, x: Sequence[float], Delta_piR: float = 0.0) -> "NullPerturbation":
        d, dg, dq, dp = (float(v) for v in x)
        return cls(delta=d, Delta_gamma=dg, Delta_qI=dq, Delta_piI=dp, Delta_piR=Delta_piR)


@dataclass(frozen=True)
class NullParams:
    """An actual (not linearised) no-change parameter vector ``theta^{*,0}``."""

    beta: float
    gamma: float
    q_I: float
    p_0I: float
    p_0R: float = 0.0
    q_S: float = 0.0
    q_R: float = 0.0

    @property
    def pi_0(self) -> np.ndarray:
        return np.array(
            [
                (1.0 - self.p_0R) * (1.0 - self.p_0I),
                (1.0 - self.p_0R) * self.p_0I,
                self.p_0R,
            ],
            dtype=float,
        )

    @property
    def q(self) -> np.ndarray:
        return np.array([self.q_S, self.q_I, self.q_R], dtype=float)

    @classmethod
    def from_perturbation(
        cls, p: SIRParams, pert: NullPerturbation, *, base: str = "pre"
    ) -> "NullParams":
        """The first-order null vector implied by ``pert``.

        ``base="pre"`` uses ``beta^0 = beta_0 + delta * Delta_beta`` (identical, by
        construction, to ``beta_1 - (1 - delta) * Delta_beta``).

        ``p_0I`` is perturbed so that the *probability vector* moves by
        ``(-(Delta_piI + Delta_piR), Delta_piI, Delta_piR) * Delta_beta``; with
        ``p_0R = 0`` this is just ``p_0I + Delta_piI * Delta_beta``.
        """
        if base != "pre":  # pragma: no cover - defensive
            raise ValueError("base must be 'pre'")
        db = p.delta_beta
        pi = p.pi_0 + db * np.array(
            [-(pert.Delta_piI + pert.Delta_piR), pert.Delta_piI, pert.Delta_piR]
        )
        p_0R = pi[2]
        p_0I = pi[1] / (1.0 - p_0R) if (1.0 - p_0R) != 0.0 else 0.0
        return cls(
            beta=p.beta_0 + pert.delta * db,
            gamma=p.gamma + pert.Delta_gamma * db,
            q_I=p.q_I + pert.Delta_qI * db,
            p_0I=p_0I,
            p_0R=p_0R,
            q_S=p.q_S,
            q_R=p.q_R,
        )


# --------------------------------------------------------------------------- #
#  exact deterministic recursions
# --------------------------------------------------------------------------- #


def _sir_step(x: np.ndarray, beta: float, gamma: float) -> np.ndarray:
    """One application of ``x -> x^T K_x(beta, gamma)`` (``AsymptoticSIR.make_K``)."""
    S, I, R = x
    total = S + I + R
    p_SI = -np.expm1(-beta * (I / total))  # 1 - exp(-beta * xbar_I)
    p_IR = -np.expm1(-gamma)  # 1 - exp(-gamma)
    return np.array(
        [S * (1.0 - p_SI), S * p_SI + I * (1.0 - p_IR), R + I * p_IR], dtype=float
    )


def beta_schedule(p: SIRParams, T: int, tau: int) -> np.ndarray:
    """``beta_t`` for the transitions ``t = 0 .. T-1`` (EpiC ``choose_param`` semantics)."""
    if not 0 <= tau <= T:
        raise ValueError(f"tau must lie in [0, T] = [0, {T}]; got {tau}")
    b = np.full(T, p.beta_0, dtype=float)
    b[tau:] = p.beta_1
    return b


def baseline(p: SIRParams) -> SIRParams:
    """``p`` with the change removed: ``beta_1 = beta_0``, i.e. the ``Delta_beta = 0`` model.

    Evaluating :func:`delta_lambda` / :func:`minimise_neg_C_T` on this parameter set is what
    makes the leading coefficient a genuine ``Delta_beta``-independent constant; see the
    module docstring, "Where the coefficients are evaluated".
    """
    return replace(p, beta_1=p.beta_0)


_baseline = baseline  # keeps the function reachable where a keyword shadows the name


def baseline_alpha(p: SIRParams, T: int) -> np.ndarray:
    """The ``Delta_beta = 0`` trajectory: a single regime at ``beta_0`` for all ``T`` steps.

    ``tau`` is irrelevant here (every transition uses ``beta_0``), which is exactly why the
    resulting coefficient does not drift with ``Delta_beta``.
    """
    return forward_alpha(baseline(p), T, T)[0]


def forward_alpha(p: SIRParams, T: int, tau: int) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic trajectory of the true two-regime model.

    Returns
    -------
    alpha : (T+1, 3) array
    nu    : (T+1, 3) array, ``nu[t] = q .* alpha[t]``.  Row 0 is unused by ``C_T``.
    """
    betas = beta_schedule(p, T, tau)
    alpha = np.empty((T + 1, 3), dtype=float)
    alpha[0] = p.pi_0
    for t in range(T):
        alpha[t + 1] = _sir_step(alpha[t], betas[t], p.gamma)
    return alpha, alpha * p.q


def forward_lambda(
    nu: np.ndarray, null: NullParams
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Asymptotic PAL filter run at the no-change parameter vector ``null``.

    ``nu`` is the deterministic observation sequence of the *true* model, shape ``(T+1, 3)``.

    Returns ``(lam, lam_pred, mu)`` each of shape ``(T+1, 3)``.  ``lam[0] = pi_0(null)``;
    ``lam_pred[0]`` and ``mu[0]`` are ``nan`` (undefined).
    """
    T = nu.shape[0] - 1
    q0 = null.q
    lam = np.empty((T + 1, 3), dtype=float)
    lam_pred = np.full((T + 1, 3), np.nan, dtype=float)
    mu = np.full((T + 1, 3), np.nan, dtype=float)
    lam[0] = null.pi_0
    for t in range(T):
        pred = _sir_step(lam[t], null.beta, null.gamma)
        lam_pred[t + 1] = pred
        mu[t + 1] = q0 * pred
        lam[t + 1] = nu[t + 1] + (1.0 - q0) * pred
    return lam, lam_pred, mu


def _u_minus_log1p(u: np.ndarray) -> np.ndarray:
    """``u - log(1+u)``, accurate for ``|u| << 1`` where the direct form cancels.

    The crossover balances the series' *relative* truncation error (the polynomial runs to
    ``u**7``, so the first omitted term is ``~u**8/8``, i.e. ``~u**6/4`` relative to the
    leading ``u**2/2``) against the direct form's relative cancellation error
    (``~2 eps / u``).  Those meet near ``|u| = 8e-3``; empirically the two branches cross at
    about ``6e-3``, which is where the switch is placed.  The previous threshold of ``1e-3``
    sat inside the cancellation regime and lost about three digits just above itself.
    """
    small = np.abs(u) < 6e-3
    us = np.where(small, u, 0.0)
    series = us**2 * (
        0.5 + us * (-1.0 / 3.0 + us * (0.25 + us * (-0.2 + us * (1.0 / 6.0 - us / 7.0))))
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        direct = u - np.log1p(u)
    return np.where(small, series, direct)


def poisson_kl(nu: np.ndarray, mu: np.ndarray) -> np.ndarray:
    """Element-wise ``KL( Pois(nu) || Pois(mu) ) = mu - nu + nu log(nu/mu)``.

    Both arguments must be non-negative (Poisson rates).  Evaluated as
    ``nu * (u - log(1+u))`` with ``u = (mu - nu)/nu``, which is then non-negative by
    construction and does not lose precision when ``mu`` is very close to ``nu`` -- the
    regime the whole ``Delta_beta -> 0`` study lives in.  The direct form
    ``mu - nu + nu log(nu/mu)`` cancels catastrophically there.

    ``nu = mu = 0`` contributes 0, matching the mask in
    ``PAL.__poisson_update_prevalence``; ``nu > 0`` with ``mu = 0`` gives ``inf``.

    Raises ``ValueError`` on a negative rate.  Silently returning ``nan`` there was a real
    hazard: ``nan`` propagates through ``.sum()`` into :func:`neg_C_T_exact` and then into
    the optimiser, whose comparisons against ``nan`` are implementation-defined.
    """
    nu = np.asarray(nu, dtype=float)
    mu = np.asarray(mu, dtype=float)
    if not (np.all(nu >= 0.0) and np.all(mu >= 0.0)):
        # `not all(>= 0)` rather than `any(< 0)`, so NaN is caught too: NaN fails both
        # comparisons, and a NaN rate is reachable by overflow in forward_lambda when the
        # null q_I is large.
        raise ValueError(
            "poisson_kl requires non-negative, non-NaN rates; got "
            f"min(nu) = {float(np.min(nu)):.6g}, min(mu) = {float(np.min(mu)):.6g} "
            f"(nan present: nu {bool(np.isnan(nu).any())}, mu {bool(np.isnan(mu).any())}). "
            "A negative or NaN mu means the null q_I left (0, 1]."
        )
    pos = nu > 0.0
    safe_nu = np.where(pos, nu, 1.0)
    u = np.where(pos, (mu - nu) / safe_nu, 0.0)
    return np.where(pos, nu * _u_minus_log1p(u), mu)


#: ``(attribute, lower, upper)`` for the no-change parameters, as ``theory.tex``
#: sec:simpleSIR declares them: ``gamma > 0``, ``q_I in (0, 1]``, ``pi_0`` a probability
#: vector.  ``q_I = 1`` is admissible (the write-up's ``q_I/(1-q_I)`` shortcut is not, which
#: is one reason to prefer the predicted-sensitivity form).
#: ``(attribute, lower, upper, lower_is_strict, upper_is_strict)``.  The single source of
#: truth for both :func:`_feasible` and :func:`_violation`, so the two cannot drift apart.
_BOUNDS: tuple[tuple[str, float, float, bool, bool], ...] = (
    ("beta", 0.0, np.inf, True, False),
    ("gamma", 0.0, np.inf, True, False),
    ("q_I", 0.0, 1.0, True, False),      # theory.tex admits q_I = 1
    ("p_0I", 0.0, 1.0, True, True),
    ("p_0R", 0.0, 1.0, False, True),     # pi_0^R = 0 is admissible
)

#: Charged for violating a *strict* bound exactly at the boundary, so that the penalty in
#: :func:`minimise_neg_C_T_exact` is never exactly level on any part of the infeasible set --
#: the flatness that the violation scaling exists to remove.
_VIOLATION_MARGIN = 1e-12


def _feasible(null: NullParams) -> bool:
    """Whether ``null`` is an admissible no-change parameter vector."""
    for name, lo, hi, lo_strict, hi_strict in _BOUNDS:
        x = float(getattr(null, name))
        if not np.isfinite(x):
            return False
        if x < lo or (lo_strict and x == lo):
            return False
        if np.isfinite(hi) and (x > hi or (hi_strict and x == hi)):
            return False
    return True


def _violation(null: NullParams) -> float:
    """How far ``null`` sits outside the parameter space; ``0.0`` iff :func:`_feasible`.

    Strict bounds are charged :data:`_VIOLATION_MARGIN` at the boundary itself, so
    ``_violation(null) == 0.0`` and ``_feasible(null)`` agree exactly.
    """
    v = 0.0
    for name, lo, hi, lo_strict, hi_strict in _BOUNDS:
        x = float(getattr(null, name))
        if not np.isfinite(x):
            return np.inf
        v += max(0.0, lo - x + (_VIOLATION_MARGIN if lo_strict else 0.0))
        if np.isfinite(hi):
            v += max(0.0, x - hi + (_VIOLATION_MARGIN if hi_strict else 0.0))
    return v


def neg_C_T_exact(p: SIRParams, T: int, tau: int, null: NullParams) -> float:
    """``-C_T(theta^{*,0}, theta^{*,N})`` for a *given* null vector; no expansion.

    Equal, to machine precision, to ``PAL(theta^*) - PAL(theta^{*,0})`` evaluated on the
    deterministic data ``nu`` (the Poisson normalising constants cancel in the difference).
    """
    _, nu = forward_alpha(p, T, tau)
    _, _, mu = forward_lambda(nu, null)
    return float(poisson_kl(nu[1:], mu[1:]).sum())


def minimise_neg_C_T_exact(
    p: SIRParams,
    T: int,
    tau: int,
    free: Iterable[str] = PARAM_NAMES,
    *,
    x0: NullPerturbation | None = None,
    tol: float = 1e-14,
    strict: bool = True,
) -> tuple[float, NullParams, NullPerturbation, object]:
    """Minimise the *exact* ``-C_T`` over the free null parameters.

    ``free`` names the perturbation directions that are allowed to move, using the
    :data:`PARAM_NAMES` vocabulary: ``"delta"`` frees ``beta^0``, ``"Delta_gamma"`` frees
    ``gamma^0``, ``"Delta_qI"`` frees ``q_I^0``, ``"Delta_piI"`` frees ``pi^{0,I}``.
    Anything not listed is held at its true value.

    ``x0`` supplies *starting values for the free entries only*; every parameter not named in
    ``free`` is pinned to its true value (a perturbation of zero) regardless of ``x0``.

    Returns ``(value, null_params, implied_perturbation, scipy_result)``.  The implied
    perturbation divides the fitted offsets by ``Delta_beta``, so it is directly
    comparable with the argmin of :func:`minimise_neg_C_T`.

    Infeasible points are rejected by a penalty that is *anchored above the objective at
    the start point and increases with the constraint violation*.  A flat penalty is not
    safe here: the objective is ``-C_T / Delta_beta**2``, whose feasible range grows like
    ``1/Delta_beta**2``, so any fixed constant eventually becomes *cheaper* than parts of
    the feasible region and turns into a spurious minimum.  A flat penalty is also exactly
    level, so a simplex that lands entirely inside it can never escape.

``strict=True`` (the default) also raises if the optimum ends up infeasible.  Note that
    with ``penalty_floor > f0`` and Nelder-Mead's running best never exceeding ``f0`` this
    branch is unreachable by construction, so treat it as an assertion rather than a
    guarantee.  What *can* happen, and is warned about, is the optimum sliding onto a
    boundary -- ``gamma^0`` at ``1e-16``, ``q_I^0`` at ``1 - 1e-16`` -- which
    :func:`_feasible` accepts but which means the unconstrained minimiser wanted to leave the
    parameter space and was stopped by the penalty.
    """
    from scipy.optimize import minimize

    free = tuple(free)
    unknown = set(free) - set(PARAM_NAMES)
    if unknown:
        raise ValueError(
            f"unknown free parameters: {sorted(unknown)}; expected a subset of {PARAM_NAMES}"
        )
    idx = [PARAM_NAMES.index(name) for name in PARAM_NAMES if name in free]
    if not idx:
        raise ValueError("at least one parameter must be free")

    db = p.delta_beta
    if db == 0.0:
        raise ValueError("Delta_beta == 0: the null model is exact, nothing to minimise")

    start = (x0 or NullPerturbation()).as_vector()

    def unpack(z: np.ndarray) -> NullPerturbation:
        full = np.zeros(4)  # everything not free is pinned at the truth
        full[idx] = z
        return NullPerturbation.from_vector(full)

    z0 = np.asarray(start, dtype=float)[idx]
    start_null = NullParams.from_perturbation(p, unpack(z0))
    if not _feasible(start_null):
        raise ValueError(
            f"x0 implies an inadmissible null vector {start_null}; "
            "the optimiser needs a feasible starting point"
        )
    f0 = neg_C_T_exact(p, T, tau, start_null) / db**2
    # comfortably above anything the optimiser will accept, since Nelder-Mead's running
    # best only ever improves on f0
    penalty_floor = 10.0 * abs(f0) + 1.0

    def objective(z: np.ndarray) -> float:
        null = NullParams.from_perturbation(p, unpack(z))
        if not _feasible(null):
            # monotone in the violation, so the simplex is pushed back inside
            return penalty_floor * (1.0 + min(_violation(null), 1e12))
        return neg_C_T_exact(p, T, tau, null) / db**2

    res = minimize(objective, z0, method="Nelder-Mead",
                   options={"xatol": 1e-12, "fatol": tol, "maxiter": 20000, "maxfev": 20000})
    res = minimize(objective, res.x, method="Nelder-Mead",
                   options={"xatol": 1e-13, "fatol": tol, "maxiter": 20000, "maxfev": 20000})

    pert = unpack(res.x)
    null = NullParams.from_perturbation(p, pert)
    near = [
        f"{name}={float(getattr(null, name)):.3g}"
        for name, lo, hi, lo_s, hi_s in _BOUNDS
        if name in ("beta", "gamma", "q_I", "p_0I")
        and min(abs(float(getattr(null, name)) - lo),
                abs(float(getattr(null, name)) - hi) if np.isfinite(hi) else np.inf) < 1e-8
    ]
    if near:
        warnings.warn(
            f"the optimum sits on the boundary of the parameter space ({', '.join(near)}); "
            f"the unconstrained minimiser wanted to leave it, so this is a constrained "
            f"optimum and the linearised argmin will not match. Try a smaller Delta_beta.",
            RuntimeWarning,
            stacklevel=2,
        )
    if not _feasible(null):
        message = (
            f"the optimum is outside the parameter space ({null}); the returned value is a "
            f"penalty, not a minimum of -C_T. Try a feasible x0 (e.g. the argmin of "
            f"minimise_neg_C_T) or a smaller Delta_beta."
        )
        if strict:
            raise RuntimeError(message)
        warnings.warn(message, RuntimeWarning, stacklevel=2)
    return float(res.fun) * db**2, null, pert, res


# --------------------------------------------------------------------------- #
#  first-order expansion
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class DeltaPath:
    """Output of :func:`delta_lambda`.

    Attributes
    ----------
    D : (T+1, 3)
        ``Delta_lambda``, the sensitivity of the *filtered* ``lambda_t``.
    P : (T+1, 3)
        Sensitivity of the *predicted* ``lambda_{t|t-1}``; ``P[0]`` is ``nan``.
    Dmu : (T+1, 3)
        ``Delta_mu``, the sensitivity of ``mu_t``; ``Dmu[0]`` is ``nan``.
    """

    D: np.ndarray
    P: np.ndarray
    Dmu: np.ndarray


def delta_lambda(
    alpha: np.ndarray,
    p: SIRParams,
    tau: int,
    pert: NullPerturbation,
) -> DeltaPath:
    """First-order sensitivities of the PAL filter with respect to ``Delta_beta``.

    ``lambda_t = alpha_t + D_t Delta_beta + O(Delta_beta^2)`` and
    ``mu_t = nu_t + Dmu_t Delta_beta + O(Delta_beta^2)``.

    The recursion is the one consistent with ``AsymptoticSIR.make_K``; see the module
    docstring for the kernel convention and for the ``t < tau`` cut on ``beta_t``.

    Parameters
    ----------
    alpha
        ``(T+1, 3)`` trajectory of the true model, from :func:`forward_alpha`.
    """
    if p.q_S != 0.0 or p.q_R != 0.0:
        raise ValueError(
            "the expansion assumes q_S = q_R = 0 exactly (they sit on the boundary of the "
            f"parameter space and are never perturbed); got q_S={p.q_S}, q_R={p.q_R}. "
            "With them non-zero the S and R compartments also contribute to C_T and both "
            "the update step and the objective would need extra terms."
        )

    T = alpha.shape[0] - 1
    if not 0 <= tau <= T:
        raise ValueError(f"tau must lie in [0, T] = [0, {T}]; got {tau}")
    # beta_t / delta_t are attached to the step t -> t+1, so they equal the parameters of
    # theta_{t+1} and switch at t = tau -- one step before the ``into``-indexed parameter.
    betas = beta_schedule(p, T, tau)
    G = np.exp(-p.gamma)
    q_I = p.q_I

    D = np.empty((T + 1, 3), dtype=float)
    P = np.full((T + 1, 3), np.nan, dtype=float)
    Dmu = np.full((T + 1, 3), np.nan, dtype=float)

    D[0] = [-(pert.Delta_piI + pert.Delta_piR), pert.Delta_piI, pert.Delta_piR]

    for t in range(T):
        S, I, R = alpha[t]
        m = S + I + R
        abar_I = I / m
        beta_t = betas[t]
        delta_t = pert.delta if t < tau else pert.delta - 1.0
        E = np.exp(-beta_t * abar_I)

        DS, DI, DR = D[t]
        Dsum = DS + DI + DR
        # sensitivity of lambdabar_I = lambda_I / sum(lambda)
        Dbar_I = (DI * m - I * Dsum) / m**2
        # sensitivity of the exponent: d/dDelta_beta [ beta^0 * lambdabar_I ]
        c = beta_t * Dbar_I + delta_t * abar_I

        # lambda_S[t+1|t] = lambda_S[t] * exp(-beta^0 lambdabar_I[t])
        P[t + 1, 0] = E * (DS - S * c)
        # lambda_I[t+1|t] = lambda_S[t] (1 - exp(...)) + lambda_I[t] exp(-gamma^0)
        P[t + 1, 1] = DS * (1.0 - E) + S * E * c + G * DI - I * G * pert.Delta_gamma
        # lambda_R[t+1|t] = lambda_R[t] + lambda_I[t] (1 - exp(-gamma^0))
        P[t + 1, 2] = DR + DI * (1.0 - G) + I * G * pert.Delta_gamma

        # Poisson update: lambda_{t+1} = nu_{t+1} + (1 - q^0) .* lambda_{t+1|t},
        # with nu using the TRUE q and (1 - q^0) the perturbed one.
        D[t + 1, 0] = P[t + 1, 0]  # q_S = q_S^0 = 0
        D[t + 1, 2] = P[t + 1, 2]  # q_R = q_R^0 = 0
        D[t + 1, 1] = (1.0 - q_I) * P[t + 1, 1] - pert.Delta_qI * alpha[t + 1, 1]

        # mu_{t+1} = q^0 .* lambda_{t+1|t}
        Dmu[t + 1, 0] = 0.0
        Dmu[t + 1, 2] = 0.0
        Dmu[t + 1, 1] = q_I * P[t + 1, 1] + pert.Delta_qI * alpha[t + 1, 1]

    return DeltaPath(D=D, P=P, Dmu=Dmu)


def residual_vector(
    alpha: np.ndarray,
    p: SIRParams,
    tau: int,
    pert: NullPerturbation,
) -> np.ndarray:
    """``w_t = Delta_mu^I_t / sqrt(q_I alpha^I_t)`` for ``t = 1..T``.

    ``neg_C_T_second_order = 0.5 * Delta_beta^2 * ||w||^2``, and ``w`` is *affine* in
    ``(delta, Delta_gamma, Delta_qI, Delta_piI)``, which is what makes the inner
    minimisation a linear least-squares problem.

    Working with ``w`` rather than with the squared terms keeps the least-squares problem in
    its natural residual form, so it can be handed straight to ``lstsq``; it also avoids
    forming the ratio ``(Delta_mu)^2 / alpha^I_t``, whose numerator and denominator both
    become tiny in the tail where ``alpha^I_t`` decays like ``exp(-gamma t)``.
    """
    if p.q_I <= 0.0:
        raise ValueError("q_I must be > 0: with q_I = 0 nothing is observed and C_T = 0")
    if not np.all(alpha[1:, 1] > 0.0):
        raise ValueError(
            "alpha^I_t must be strictly positive for t = 1..T "
            "(it appears in the denominator); check p_0I > 0"
        )
    dp = delta_lambda(alpha, p, tau, pert)
    denom = np.sqrt(p.q_I * alpha[1:, 1])
    return dp.Dmu[1:, 1] / denom


def neg_C_T_second_order(
    alpha: np.ndarray,
    p: SIRParams,
    tau: int,
    pert: NullPerturbation,
) -> float:
    """``(1/2) sum_t (Delta_mu^I_t)^2 / (q_I alpha^I_t) * Delta_beta^2`` for a given ``pert``."""
    w = residual_vector(alpha, p, tau, pert)
    return 0.5 * p.delta_beta**2 * float(w @ w)


@dataclass(frozen=True)
class MinimisationResult:
    value: float
    """The minimised ``-C_T`` to order ``Delta_beta^2``.

    **Zero when the recursion was run on the** ``Delta_beta = 0`` **baseline**, since
    ``value = coefficient * p.delta_beta**2`` and the baseline has ``delta_beta == 0``.
    That is the recommended way to obtain the constant (see the module docstring), so on
    that path read :attr:`coefficient` and multiply by the real ``Delta_beta**2`` yourself --
    or use :func:`predict_neg_C_T`, which does it for you."""
    coefficient: float
    """``value / Delta_beta**2``: the leading constant of the bound.

    This equals the ``c_T`` of Proposition~1 in ``theory.tex`` **exactly**: that definition
    absorbs the ``1/2`` of the Poisson KL into ``c_T``, so no factor of two intervenes when
    cross-checking the paper against this code."""
    argmin: NullPerturbation
    residual: np.ndarray
    design: np.ndarray
    """``A`` in ``w(x) = A x + b`` (columns ordered as :data:`PARAM_NAMES`, free ones only)."""
    offset: np.ndarray
    """``b`` in ``w(x) = A x + b``."""
    free: tuple[str, ...]
    singular_values: np.ndarray = None  # type: ignore[assignment]
    """Singular values of ``A``.  A zero here means the free directions are redundant."""
    rank: int = -1
    """Numerical rank of ``A``.  ``rank < len(free)`` means ``argmin`` is not unique."""
    relative_residual: float = float("nan")
    """``||A x_hat + b|| / ||b||``.  Below :data:`DEGENERACY_TOL` the change is first-order
    unidentifiable: the no-change model reproduces it to ``O(Delta_beta)``, the leading
    coefficient is zero, and any bound built on it is vacuous."""

    @property
    def degenerate(self) -> bool:
        """Whether the leading coefficient is zero to numerical precision.

        Raises rather than guessing if :attr:`relative_residual` was never populated: a
        ``nan`` compares False against every threshold, so the silent answer would be
        "not degenerate" -- the reassuring one, in the wrong direction.
        """
        if not np.isfinite(self.relative_residual):
            raise ValueError(
                "relative_residual is not set (this MinimisationResult was not produced by "
                "minimise_neg_C_T), so degeneracy cannot be determined"
            )
        return bool(self.relative_residual < DEGENERACY_TOL)

    def implied_null(self, p: SIRParams) -> NullParams:
        """The actual ``theta^{*,0}`` this argmin implies at ``p``'s ``Delta_beta``."""
        return NullParams.from_perturbation(p, self.argmin)

    def admissible(self, p: SIRParams) -> bool:
        """Whether :meth:`implied_null` lies inside the parameter space.

        The least-squares problem is solved over all of ``R^k``; nothing forces the answer
        to correspond to a legal ``theta^{*,0}``.  For small ``Delta_beta`` it normally does,
        because the truth is interior -- but not when ``Delta_piR`` is free: ``theory.tex``
        sec:simpleSIR fixes ``pi_0^R = 0``, so the truth sits on that boundary, the min-norm
        solution takes ``Delta_piR < 0``, and this returns ``False`` at every
        ``Delta_beta > 0``.  That is the zero mode of :func:`zero_mode` showing up, not a bug.
        """
        return _feasible(self.implied_null(p))


def minimise_neg_C_T(
    alpha: np.ndarray,
    p: SIRParams,
    tau: int,
    free: Iterable[str] = PARAM_NAMES,
    *,
    cross_check: bool = False,
) -> MinimisationResult:
    """Solve ``min_{delta, Delta_gamma, Delta_qI, Delta_piI} (1/2) sum_t (...)^2 Delta_beta^2``.

    Because the residual ``w`` is affine in the four scalars, the minimisation is exact
    linear least squares: build ``b = w(0)`` and ``A[:, i] = w(e_i) - w(0)``, then solve
    ``A x = -b``.

    Set ``cross_check=True`` to additionally run ``scipy.optimize.minimize`` and assert
    the two agree.

    Warns :class:`FirstOrderDegeneracy` when the minimised residual vanishes, i.e. when the
    free directions can absorb the whole change at first order, and separately when the
    design is rank-deficient (the value is then still right but the argmin is not unique).

    ``tau = 1`` is the case to know about.  With ``free=PARAM_NAMES`` the coefficient there
    is *exactly* zero.  The mechanism is elementary: ``beta_0`` governs only the single
    transition ``t = 0``, so putting ``beta^0 = beta_1`` (``delta = 1``) reproduces every
    transition ``t >= 1`` exactly and cuts the residual from ``3.29`` to ``0.086``; what is
    left is a one-step mismatch at ``t = 0``, which is nothing but a perturbation of the
    initial condition, and ``Delta_piI`` together with ``Delta_qI`` supplies exactly the two
    degrees of freedom needed to cancel its observable effect.  Neither alone suffices:
    ``("delta", "Delta_piI")`` leaves ``6e-8`` and ``("delta", "Delta_qI")`` leaves
    ``3.2e-3``, but ``("delta", "Delta_qI", "Delta_piI")`` gives ``2e-31``.  With ``delta``
    alone the coefficient is ``3.25e-3 > 0``, which is why the lemma survives under the
    ``Theta^T`` that ``theory.tex`` sec:simpleSIR actually declares.

    This is *not* the homogeneity mode of :func:`zero_mode`, which is a different (and
    nearly orthogonal) degeneracy affecting ``Delta_piR`` at every ``tau``.
    """
    requested = set(free)
    unknown = requested - set(ALL_PARAM_NAMES)
    if unknown:
        raise ValueError(
            f"unknown free parameters: {sorted(unknown)}; "
            f"expected a subset of {ALL_PARAM_NAMES}"
        )
    free = tuple(name for name in ALL_PARAM_NAMES if name in requested)
    if not free:
        raise ValueError("at least one parameter must be free")

    b = residual_vector(alpha, p, tau, NullPerturbation())
    cols = []
    for name in free:
        e = NullPerturbation(**{name: 1.0})
        cols.append(residual_vector(alpha, p, tau, e) - b)
    A = np.column_stack(cols)

    x, _, rank, sv = np.linalg.lstsq(A, -b, rcond=None)
    full = dict(zip(free, x))
    argmin = NullPerturbation(**full)

    w = A @ x + b
    # the coefficient is the Delta_beta-free quantity, so it stays finite at Delta_beta = 0
    coefficient = 0.5 * float(w @ w)
    value = coefficient * p.delta_beta**2

    norm_b = float(np.linalg.norm(b))
    rel_resid = float(np.linalg.norm(w) / norm_b) if norm_b > 0.0 else 0.0
    if rel_resid < DEGENERACY_TOL:
        warnings.warn(
            f"first-order unidentifiable at tau={tau} with free={free}: the minimised "
            f"residual is {rel_resid:.2e} of the signal, so the Delta_beta^2 coefficient is "
            f"zero and -C_T = o(Delta_beta^2). Any bound built on this coefficient is "
            f"vacuous. See this function's docstring for the tau = 1 mechanism.",
            FirstOrderDegeneracy,
            stacklevel=2,
        )
    elif rank < len(free):
        warnings.warn(
            f"design matrix is rank {rank} < {len(free)} free directions, so argmin is not "
            f"unique (the minimised value still is). Singular values: {sv}.",
            FirstOrderDegeneracy,
            stacklevel=2,
        )

    if cross_check:
        if p.delta_beta == 0.0:
            raise ValueError(
                "cross_check is vacuous at Delta_beta = 0: neg_C_T_second_order scales by "
                "Delta_beta**2, so both sides are 0 for every x. Cross-check on a p with a "
                "non-zero Delta_beta, or compare `coefficient` instead of `value`."
            )
        from scipy.optimize import minimize

        def obj(z):
            # compare COEFFICIENTS, not values: value scales by p.delta_beta**2, which is 0
            # on the baseline, and 0 == 0 would pass for any lstsq solution at all
            wz = residual_vector(
                alpha, p, tau, NullPerturbation(**dict(zip(free, z)))
            )
            return 0.5 * float(wz @ wz)

        res = minimize(obj, np.zeros(len(free)), method="Nelder-Mead",
                       options={"xatol": 1e-12, "fatol": 1e-20, "maxiter": 50000, "maxfev": 50000})
        rel = abs(res.fun - coefficient) / max(abs(coefficient), 1e-300)
        if rel > 1e-6:
            raise AssertionError(
                "least-squares and numerical optimiser disagree: "
                f"{coefficient!r} vs {res.fun!r}"
            )

    return MinimisationResult(
        value=value,
        coefficient=coefficient,
        argmin=argmin,
        residual=w,
        design=A,
        offset=b,
        free=free,
        singular_values=np.asarray(sv, dtype=float),
        rank=int(rank),
        relative_residual=rel_resid,
    )


def predict_neg_C_T(
    base_parameters: dict,
    beta_true: float,
    delta_beta: float,
    cpts: int,
    T: int,
    free: Iterable[str] = PARAM_NAMES,
    *,
    baseline: bool = True,
) -> MinimisationResult:
    """Drop-in predictor for a ``beta_sweep.py`` scenario.

    ``base_parameters`` is the dict used throughout ``Empirical_Bounds_Evaluation``
    (``p_0I``, ``p_0R``, ``q_S``, ``q_I``, ``q_R``, ``gamma``, and ``beta: True``);
    ``beta_true`` and ``delta_beta`` give ``changing_params = {"beta": [beta_true,
    beta_true + delta_beta]}``; ``cpts`` is the changepoint passed to ``simulate``.

    ``result.value`` is the theoretical prediction for ``log_lik_true - log_lik_est``,
    i.e. for the ``log_ratio`` column of ``beta_sweep_raw.csv``, and
    ``result.coefficient`` is that value divided by ``delta_beta ** 2`` -- the quantity
    ``compute_summary`` estimates as ``intercept_real``.

    ``free=("delta",)`` matches how ``beta_sweep.py`` called ``epic_fixed_change`` (since
    removed from the package), with ``gamma``, ``q_I`` and ``p_0I`` passed as known numbers so
    ``beta`` was the only free parameter -- and it is also the free set that ``theory.tex``
    sec:simpleSIR actually declares.  The four-parameter default corresponds to a *wider*
    no-change space; be aware that it degenerates completely at ``cpts=1``.

    With ``baseline=True`` (the default) the recursion is evaluated on the
    ``Delta_beta = 0`` trajectory, so ``result.coefficient`` is the genuine
    ``Delta_beta``-independent constant and ``result.value`` is that constant times the
    actual ``Delta_beta**2`` (to floating-point round-off: ``SIRParams.delta_beta``
    recomputes ``(beta_true + delta_beta) - beta_true``, which is the ``Delta_beta`` the
    two-regime model actually realises and can differ from the argument by ~1e-16 relative).
    With ``baseline=False`` the coefficients ride on the true two-regime ``alpha``, which is
    still a valid first-order expansion but whose "constant" drifts by ``O(Delta_beta)``.
    For the reference scenario (``beta_true=0.20``, ``cpts=50``, ``T=200``,
    ``free=("delta",)``) the drift is 48% at ``Delta_beta = 0.1`` and 0.85% at ``1e-3``; with
    the four-parameter default it is 75% at ``0.1``.
    """
    p = SIRParams(
        beta_0=float(beta_true),
        beta_1=float(beta_true) + float(delta_beta),
        gamma=float(base_parameters["gamma"]),
        q_I=float(base_parameters["q_I"]),
        p_0I=float(base_parameters["p_0I"]),
        p_0R=float(base_parameters.get("p_0R", 0.0)),
        q_S=float(base_parameters.get("q_S", 0.0)),
        q_R=float(base_parameters.get("q_R", 0.0)),
    )
    p_coef = _baseline(p) if baseline else p
    alpha, _ = forward_alpha(p_coef, T, int(cpts))
    res = minimise_neg_C_T(alpha, p_coef, int(cpts), free=free)
    if baseline:
        # p_coef has Delta_beta = 0, so `value` came out 0; restore the real scale
        res = replace(res, value=res.coefficient * p.delta_beta**2)
    return res


def zero_mode(p: SIRParams) -> NullPerturbation:
    """The exact first-order zero mode of the asymptotic PAL filter.

    ``x -> x^T K_x(theta)`` is 1-homogeneous, because ``K`` depends on ``x`` only through
    ``x / 1^T x``.  Rescaling ``lambda^S, lambda^I`` by ``(1 + kappa Delta_beta)``, taking
    the compensating mass out of the *unobserved* ``R`` compartment so that ``1^T lambda_0``
    is still 1, shrinking ``beta^0`` by ``beta_0 kappa Delta_beta`` so that
    ``beta^0 lambdabar^I`` is unchanged, and shrinking ``q_I^0`` by ``q_I kappa Delta_beta``
    so that ``mu = q_I^0 lambda^I`` is unchanged, leaves every ``mu_t`` fixed.  The direction
    returned here is that mode at ``kappa = 1``:

        delta = -beta_0,  Delta_gamma = 0,  Delta_qI = -q_I,
        Delta_piI = pi_0^I,  Delta_piR = -(1 - p_0R)

    Consequences, and their limits.

    *  ``residual_vector`` is invariant along this direction **only when the coefficients
       are evaluated on the ``Delta_beta = 0`` baseline** (see :func:`baseline_alpha`).  The
       mode needs the null's ``beta^0`` to be scaled by ``beta_t kappa`` at *every* step,
       which a single scalar ``delta`` cannot deliver once ``beta_t`` takes two values; on
       the two-regime trajectory the deviation is ``O(Delta_beta)`` (about 8e-4 at
       ``Delta_beta = 1e-3``) rather than zero.
    *  On the baseline, freeing ``Delta_piR`` therefore makes the design matrix *exactly*
       rank-deficient at every ``tau``.  That costs **rank, not value**: the minimum is
       identical to the four-parameter one, but the argmin is no longer unique -- which does
       bear on the draft's "for a suitable ``delta``".
    *  Non-uniqueness only holds on the half-line ``kappa <= 0``.  The mode has
       ``Delta_piR = -(1 - p_0R)``, so at the ``sec:simpleSIR`` setting ``pi_0^R = 0`` a
       positive ``kappa`` would drive ``pi^{0,R}`` negative.
    *  This mode is **not** the mechanism behind the ``tau = 1`` degeneracy.  There the
       minimiser is ``delta ~ 1`` (i.e. ``beta^0 = beta_1``), which is nearly orthogonal to
       the mode; see the note on ``tau = 1`` in :func:`minimise_neg_C_T`.
    """
    return NullPerturbation(
        delta=-p.beta_0,
        Delta_gamma=0.0,
        Delta_qI=-p.q_I,
        Delta_piI=float(p.pi_0[1]),
        Delta_piR=-(1.0 - p.p_0R),
    )


# --------------------------------------------------------------------------- #
#  bridge to the EpiC package
# --------------------------------------------------------------------------- #


def alpha_from_epic(
    p: SIRParams, T: int, tau: int
) -> tuple[np.ndarray, np.ndarray]:
    """Obtain ``alpha`` and ``nu`` from the EpiC package instead of the numpy reference.

    Runs ``simulate(Model=AsymptoticSIR, ..., N=1)``, which is deterministic for the
    asymptotic model, and re-aligns EpiC's ``nu`` (``T`` rows, times ``1..T``) onto the
    ``(T+1, 3)`` layout used here.  EpiC computes in ``float32``, so expect agreement
    with :func:`forward_alpha` only to ~1e-6 relative.

    Needs the EpiC package installed (``pip install -e package``).  Importing it pulls in
    TensorFlow, which is why the rest of this module does not depend on it.
    """
    from epic import AsymptoticSIR, simulate

    guidance = {
        "p_0I": p.p_0I,
        "p_0R": p.p_0R,
        "q_S": p.q_S,
        "q_I": p.q_I,
        "q_R": p.q_R,
        "gamma": p.gamma,
        "beta": True,
    }
    alpha_tf, nu_tf = simulate(
        Model=AsymptoticSIR,
        parameters_guidance=dict(guidance),
        change_param_values={"beta": [p.beta_0, p.beta_1]},
        cpts=[tau],
        T=T,
        N=1,
    )
    alpha = np.asarray(alpha_tf, dtype=float)[:, 0, :]
    nu_rows = np.asarray(nu_tf, dtype=float)[:, 0, :]
    nu = np.empty_like(alpha)
    nu[0] = alpha[0] * p.q
    nu[1:] = nu_rows
    return alpha, nu
