"""The leading constant of ``-C_T``: ``-C_T = C Delta_beta^2 + O(Delta_beta^3)``.

This module implements the two results added to ``main.tex`` alongside
Proposition~\\ref{prop:expansion} (``sec:otherModels``):

* **Lemma (affine structure).**  Every first-order sensitivity of the asymptotic PAL filter
  is an *affine* function of the four scaled deviations

      D = (delta, Delta_gamma, Delta_qI, Delta_piI),

  with coefficients that depend only on the true model.  Concretely
  ``(Delta_lambda)_t = B_t D + c_t`` and ``(Delta_mu^I)_{t+1} = (q_I P_t + alpha^I_{t+1} e_3) D
  + q_I p_t``.

* **Proposition (the quadratic constant).**  Consequently the minimisation in
  ``eq:CTquadratic`` is an ordinary linear least-squares problem,

      -C_T = C Delta_beta^2 + O(Delta_beta^3),
      C    = (1/2) min_D || A D - b ||^2 = (1/2) b' (I - A (A'A)^-1 A') b,

  and ``C`` depends only on ``alpha^o_t``, ``beta^1_0``, ``gamma``, ``q_I``, ``pi_{0,I}``
  and ``tau`` -- on none of the deviations and not on ``Delta_beta`` itself.

Why the *unchanged* trajectory
------------------------------
``A`` and ``b`` must be built on ``alpha^o``, the trajectory of the model **without** the
change (a single regime at ``beta^1_0``).  Built on the true two-regime trajectory they
depend on ``Delta_beta`` and the resulting "constant" drifts by ``O(Delta_beta)`` -- 53% at
``Delta_beta = 0.1`` and 1.5% at ``1e-3`` in the reference scenario of ``__main__``.  Since
the drift multiplies ``Delta_beta^2`` it is absorbed by the ``O(Delta_beta^3)`` remainder,
so both choices give the same statement; only the baseline one gives a genuine constant.

Relation to :mod:`theory_expansion`
-----------------------------------
``theory_expansion.minimise_neg_C_T`` solves the same least-squares problem numerically, by
probing ``residual_vector`` along the four coordinate directions.  This module writes the
design matrix down in closed form instead, which is what the write-up needs.  The two agree
to machine precision; :func:`_selfcheck` asserts it.

Sign convention
---------------
``b`` here is the *negative* of ``theory_expansion``'s offset, so that the residual is
``A D - b`` as in the paper, rather than ``A D + b``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = [
    "PARAM_ORDER",
    "AffineDesign",
    "baseline_alpha",
    "affine_design",
    "quadratic_constant",
]

#: Column order of ``A`` and of the vector ``D``.
PARAM_ORDER = ("delta", "Delta_gamma", "Delta_qI", "Delta_piI")


@dataclass(frozen=True)
class AffineDesign:
    """Closed-form design of the least-squares problem behind ``-C_T``."""

    A: np.ndarray
    """``(T, 4)``.  Row ``t - 1`` corresponds to time ``t = 1, ..., T``."""
    b: np.ndarray
    """``(T,)``.  Zero for every ``t <= tau``: before the change the null reproduces the truth."""
    B: np.ndarray
    """``(T+1, 3, 4)``, the ``D``-part of ``(Delta_lambda)_t``."""
    c: np.ndarray
    """``(T+1, 3)``, the inhomogeneous part of ``(Delta_lambda)_t``.  Zero for ``t <= tau``."""
    alpha: np.ndarray
    """``(T+1, 3)``, the unchanged trajectory the design was built on."""

    @property
    def constant(self) -> float:
        """``C = (1/2) min_D ||A D - b||^2``."""
        return quadratic_constant(self.A, self.b)

    @property
    def argmin(self) -> np.ndarray:
        """``D-hat``, the least-squares minimiser, in :data:`PARAM_ORDER`."""
        return np.linalg.lstsq(self.A, self.b, rcond=None)[0]

    @property
    def singular_values(self) -> np.ndarray:
        return np.linalg.svd(self.A, compute_uv=False)

    def predict(self, delta_beta: float) -> float:
        """``C * Delta_beta^2``, the prediction for ``-C_T``."""
        return self.constant * float(delta_beta) ** 2

    def admissible_below(self, gamma: float, q_I: float, pi_0I: float, beta_0: float) -> float:
        """Largest ``Delta_beta`` for which ``theta^0(D-hat)`` stays in the parameter space.

        Proposition~(quadratic constant) needs the linearised minimiser to be an admissible
        no-change vector, which holds "for ``Delta_beta`` small enough" because the truth is
        interior.  This returns how small, which matters in practice: with ``pi_{0,I} = 0.01``
        the bound can be as tight as ``Delta_beta < 0.09``.
        """
        d = self.argmin
        limits = []
        for value, deviation, upper in (
            (beta_0, d[0], None),
            (gamma, d[1], None),
            (q_I, d[2], 1.0),
            (pi_0I, d[3], 1.0),
        ):
            if deviation < 0:
                limits.append(value / -deviation)
            if upper is not None and deviation > 0:
                limits.append((upper - value) / deviation)
        return float(min(limits)) if limits else float("inf")


def baseline_alpha(beta_0: float, gamma: float, pi_0: np.ndarray, T: int) -> np.ndarray:
    """``alpha^o``: the deterministic trajectory of the model *without* the change.

    A single regime at ``beta_0`` for all ``T`` steps, i.e.~the ``Delta_beta -> 0`` limit of
    the two-regime trajectory.  Kernel conventions follow ``AsymptoticSIR.make_K``:
    ``1 - exp(-beta * abar_I)`` and ``1 - exp(-gamma)``.
    """
    a = np.empty((T + 1, 3), dtype=float)
    a[0] = np.asarray(pi_0, dtype=float)
    G = np.exp(-gamma)
    for t in range(T):
        S, I, R = a[t]
        m = S + I + R
        E = np.exp(-beta_0 * I / m)
        a[t + 1] = [S * E, S * (1.0 - E) + I * G, R + I * (1.0 - G)]
    return a


def affine_design(
    alpha: np.ndarray, beta_0: float, gamma: float, q_I: float, tau: int
) -> AffineDesign:
    """Build ``A``, ``b`` and the affine coefficients ``B_t``, ``c_t``.

    ``alpha`` should be :func:`baseline_alpha` output; passing the true two-regime trajectory
    instead is legitimate but makes the result depend on ``Delta_beta`` (see the module
    docstring).

    Raises ``ValueError`` on inputs for which the design is undefined: ``q_I <= 0`` (nothing
    is observed), ``alpha^I_t = 0`` for some ``t >= 1`` (it sits in a denominator), or ``tau``
    outside ``[0, T]``.
    """
    alpha = np.asarray(alpha, dtype=float)
    T = alpha.shape[0] - 1
    if not 0 <= tau <= T:
        raise ValueError(f"tau must lie in [0, T] = [0, {T}]; got {tau}")
    if q_I <= 0.0:
        raise ValueError("q_I must be > 0: with q_I = 0 nothing is observed and C_T = 0")
    if not np.all(alpha[1:, 1] > 0.0):
        raise ValueError("alpha^I_t must be strictly positive for t = 1..T (it is a denominator)")

    G = np.exp(-gamma)
    e = np.eye(4)  # e[i] is the row vector e_{i+1}^T

    B = np.zeros((T + 1, 3, 4))
    c = np.zeros((T + 1, 3))
    B[0] = np.array([[0.0, 0.0, 0.0, -1.0], [0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 0.0]])

    A = np.empty((T, 4))
    b = np.empty(T)

    for t in range(T):
        S, I, _ = alpha[t]
        m = alpha[t].sum()
        abar_I = I / m
        E = np.exp(-beta_0 * abar_I)
        Bt, ct = B[t], c[t]

        # h_t = u_t D + v_t, the sensitivity of the infection exponent beta^0 lambdabar^I_t.
        # The indicator is the only term not proportional to a deviation; it is what makes
        # the problem inhomogeneous, and hence what makes C non-zero.
        u = beta_0 * (Bt[1] - abar_I * Bt.sum(axis=0)) / m + abar_I * e[0]
        v = beta_0 * (ct[1] - abar_I * ct.sum()) / m - abar_I * (1.0 if t >= tau else 0.0)

        # predicted sensitivity of lambda^I_{t+1|t}
        P = S * E * u + (1.0 - E) * Bt[0] + G * Bt[1] - I * G * e[1]
        p = S * E * v + (1.0 - E) * ct[0] + G * ct[1]

        I_next = alpha[t + 1, 1]
        B[t + 1, 0] = E * (Bt[0] - S * u)
        c[t + 1, 0] = E * (ct[0] - S * v)
        B[t + 1, 1] = (1.0 - q_I) * P - I_next * e[2]
        c[t + 1, 1] = (1.0 - q_I) * p
        B[t + 1, 2] = Bt[2] + I * G * e[1] + (1.0 - G) * Bt[1]
        c[t + 1, 2] = ct[2] + (1.0 - G) * ct[1]

        denom = np.sqrt(q_I * I_next)
        A[t] = (q_I * P + I_next * e[2]) / denom
        b[t] = -(q_I * p) / denom

    return AffineDesign(A=A, b=b, B=B, c=c, alpha=alpha)


def quadratic_constant(A: np.ndarray, b: np.ndarray) -> float:
    """``C = (1/2) min_D ||A D - b||^2``, solved by least squares.

    Uses ``lstsq`` rather than the normal equations: the design can be badly conditioned
    (its smallest singular value varies by orders of magnitude with ``tau`` and ``gamma``),
    and squaring the condition number there is avoidable.
    """
    D, *_ = np.linalg.lstsq(A, b, rcond=None)
    r = A @ D - b
    return 0.5 * float(r @ r)


def _selfcheck() -> None:
    """Assert agreement with :mod:`theory_expansion` on a handful of scenarios."""
    import theory_expansion as te

    for beta_0, gamma, q_I, p_0I, T, tau in [
        (0.30, 0.10, 0.15, 0.01, 40, 12),
        (0.20, 0.1333, 0.10, 0.01, 30, 10),
        (0.50, 0.25, 0.30, 0.05, 20, 7),
        (0.80, 0.20, 0.05, 0.005, 15, 5),
    ]:
        p = te.SIRParams(beta_0=beta_0, beta_1=beta_0, gamma=gamma, q_I=q_I, p_0I=p_0I)
        alpha = baseline_alpha(beta_0, gamma, p.pi_0, T)
        assert np.abs(alpha - te.baseline_alpha(p, T)).max() < 1e-12

        des = affine_design(alpha, beta_0, gamma, q_I, tau)
        rng = np.random.default_rng(0)
        for _ in range(4):
            D = rng.normal(size=4)
            pert = te.NullPerturbation(*D)
            got = des.A @ D - des.b
            want = te.residual_vector(alpha, p, tau, pert)
            assert np.abs(got - want).max() < 1e-11, (beta_0, tau)
            lam = np.array([des.B[t] @ D + des.c[t] for t in range(T + 1)])
            assert np.abs(lam - te.delta_lambda(alpha, p, tau, pert).D).max() < 1e-11

        assert np.abs(des.b[:tau]).max() == 0.0, "b must vanish before the changepoint"
        ref = te.minimise_neg_C_T(alpha, p, tau).coefficient
        assert abs(des.constant - ref) <= 1e-10 * max(ref, 1e-12), (des.constant, ref)
    print("quadratic_constant: all self-checks passed")


if __name__ == "__main__":
    import os
    import sys

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    _selfcheck()

    beta_0, gamma, q_I, p_0I, T, tau = 0.30, 0.10, 0.15, 0.01, 40, 12
    alpha = baseline_alpha(beta_0, gamma, np.array([1 - p_0I, p_0I, 0.0]), T)
    des = affine_design(alpha, beta_0, gamma, q_I, tau)
    print(f"\nreference scenario: beta_0={beta_0}, gamma={gamma}, q_I={q_I}, "
          f"pi_0I={p_0I}, T={T}, tau={tau}")
    print(f"  C                      = {des.constant:.9f}")
    print(f"  D-hat                  = {dict(zip(PARAM_ORDER, np.round(des.argmin, 4)))}")
    print(f"  singular values of A   = {np.round(des.singular_values, 4)}")
    print(f"  b vanishes for t <= {tau} : {np.abs(des.b[:tau]).max() == 0.0}")
    print(f"  admissible for Delta_beta < {des.admissible_below(gamma, q_I, p_0I, beta_0):.4f}")
