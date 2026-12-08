"""The detectability constant against the changepoint location (paper figure).

For the SIR model of Section "The SIR model and general discussion of the assumptions"
(sec:SIRmodel of main.tex), at the epidemic of the paper's simulation study, a two-panel
figure:

*  top: the baseline epidemic curves ``alpha^o_t`` (S, I, R proportions) over the
   horizon T = 200, with the reported compartment I emphasised and the epidemic peak
   marked by a dotted vertical line (carried through the bottom panel);
*  bottom: the leading constant ``C^{(k)}(tau)`` of the expansion
   ``-C_T = C^{(k)}(tau) Delta_beta^2 + o(Delta_beta^2)`` (Corollary cor:CTSIR) against the
   changepoint location ``tau``, one curve per nested case k = 1..4 of unknown
   parameters (beta | beta,gamma | beta,gamma,q_I | beta,gamma,q_I,pi_{0,I}).

The figure carries no title or text annotations; the scenario and the peak
(``alpha^o_I = 0.088`` at ``t = 49``, printed below) are stated in the paper's caption.

Run from the repository root:

    python3 Empirical_Bounds_Evaluation/fig_constant_vs_tau.py

Outputs figures/constant_vs_tau_medium.{pdf,png} next to this script; the PDF is the one
included by main.tex (copy it to 65face5dc411c511849ad54b/figures/).
"""

from __future__ import annotations

import pathlib

import matplotlib as mpl
import numpy as np

from quadratic_constant import _selfcheck, affine_design, baseline_alpha, quadratic_constant

mpl.rcParams.update(
    {
        "font.family": "serif",
        "mathtext.fontset": "cm",
        "font.size": 9,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "axes.linewidth": 0.7,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "axes.edgecolor": "#3a3f46",
        "figure.dpi": 120,
        "savefig.bbox": "tight",
    }
)
import matplotlib.pyplot as plt  # noqa: E402

OUT = pathlib.Path(__file__).parent / "figures"
OUT.mkdir(exist_ok=True)

# --------------------------------------------------------------------------- #
#  scenario: the pre-change parameters of the paper's simulation study
# --------------------------------------------------------------------------- #

T = 200
BETA = 0.20
GAMMA = 2.0 / 15  # R0 = 1.5
Q_I = 0.11        # reporting probability of the I compartment
P_0I = 0.01       # initial infectious proportion
PI_0 = np.array([1.0 - P_0I, P_0I, 0.0])

#: case k -> the parameters the no-change model is free in (the first k of
#: (beta, gamma, q_I, pi_{0,I}), i.e. the first k columns of the design)
CASE_LABELS = {
    1: r"$k=1$: $\beta$",
    2: r"$k=2$: $\beta, \gamma$",
    3: r"$k=3$: $\beta, \gamma, q_I$",
    4: r"$k=4$: $\beta, \gamma, q_I, \pi_{0,I}$",
}

# --------------------------------------------------------------------------- #
#  figure style
# --------------------------------------------------------------------------- #

#: categorical palette, fixed order (validated reference palette, slots 1-4)
CASE_COLORS = {1: "#2a78d6", 2: "#eb6834", 3: "#1baf7a", 4: "#eda100"}

#: linestyles double as a colour-independent encoding, and keep k = 2 visible
#: where it coincides with k = 3 (the nesting makes exact overlaps common)
CASE_LS = {1: "-", 2: (0, (4.2, 1.8)), 3: "-", 4: (0, (1.4, 1.4))}

#: compartment styles for the trajectory panel (identity by ink/gray, not by the
#: categorical palette, so the two panels never clash)
COMP_STYLES = {
    "S": dict(color="#8a8f98", ls="--", lw=1.3),
    "I": dict(color="#1f2430", ls="-", lw=1.8),
    "R": dict(color="#b3b9c2", ls="-.", lw=1.3),
}

GRID_KW = dict(color="#d9dce1", lw=0.5)

#: values this small are exact degeneracies (tau = 1 in case k = 4), not small
#: constants; masked so the log-scale curve does not plunge off-scale
DEGENERACY_FLOOR = 1e-16

YLIM = (1e-10, 5.0)


def constants_vs_tau(alpha: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``C^{(k)}(tau)`` for k = 1..4 and tau = 1..T-1.

    ``C[k-1, j] = (1/2) min_D ||A^{(k)} D - b(tau_j)||^2`` on the baseline trajectory,
    ``A^{(k)}`` being the first k columns of the design of Proposition prop:designSIR.
    """
    taus = np.arange(1, T)
    C = np.empty((4, len(taus)))
    for j, tau in enumerate(taus):
        des = affine_design(alpha, BETA, GAMMA, Q_I, int(tau))
        for k in (1, 2, 3, 4):
            C[k - 1, j] = quadratic_constant(des.A[:, :k], des.b)
    return taus, C


def _nudge(values: list[float], min_sep: float) -> list[float]:
    """Move label positions apart (preserving order) until min_sep holds."""
    order = np.argsort(values)
    out = list(values)
    for a, b in zip(order[:-1], order[1:]):
        if out[b] - out[a] < min_sep:
            out[b] = out[a] + min_sep
    return out


def make_figure() -> None:
    alpha = baseline_alpha(BETA, GAMMA, PI_0, T)
    taus, C = constants_vs_tau(alpha)
    C = np.where(C > DEGENERACY_FLOOR, C, np.nan)

    fig, (ax_top, ax_bot) = plt.subplots(
        2, 1, figsize=(6.0, 4.6), sharex=True,
        gridspec_kw={"height_ratios": [1.0, 1.45], "hspace": 0.12},
    )

    # ---- top: epidemic curves ------------------------------------------- #
    tt = np.arange(T + 1)
    for j, comp in enumerate("SIR"):
        ax_top.plot(tt, alpha[:, j], **COMP_STYLES[comp])
    ends = _nudge([float(alpha[-1, j]) for j in range(3)], 0.09)
    for j, comp in enumerate("SIR"):
        ax_top.annotate(
            f"${comp}$", xy=(T, alpha[-1, j]), xytext=(T + 3, ends[j]),
            color=COMP_STYLES[comp]["color"], fontsize=9, va="center",
            annotation_clip=False,
        )
    peak_t = int(alpha[:, 1].argmax())
    peak_v = float(alpha[:, 1].max())
    ax_top.set_ylim(0, 1.04)
    ax_top.set_ylabel(r"$\alpha^\circ_t$")
    ax_top.grid(True, axis="y", **GRID_KW)

    # ---- bottom: the constants ------------------------------------------ #
    for k in (1, 3, 2, 4):  # dashed curves drawn on top of the solid ones
        ax_bot.plot(
            taus, C[k - 1], color=CASE_COLORS[k], ls=CASE_LS[k],
            lw=1.9 if k == 4 else 1.6, label=CASE_LABELS[k],
        )
    ax_bot.set_yscale("log")
    ax_bot.set_ylim(*YLIM)
    ax_bot.set_xlim(0, T)
    ax_bot.set_xlabel(r"changepoint location $\tau$")
    ax_bot.set_ylabel(r"$C^{(k)}(\tau)$")
    handles, labels = ax_bot.get_legend_handles_labels()
    order = [labels.index(CASE_LABELS[k]) for k in (1, 2, 3, 4)]
    ax_bot.legend(
        [handles[i] for i in order], [labels[i] for i in order],
        loc="lower left", frameon=False, ncol=2, columnspacing=1.2,
    )
    ax_bot.grid(True, axis="y", **GRID_KW)

    # vertical link between the panels: the epidemic peak (explained in the caption)
    for ax in (ax_top, ax_bot):
        ax.axvline(peak_t, color="#c9cdd3", lw=0.8, ls=":", zorder=0)

    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"constant_vs_tau_medium.{ext}", dpi=300)
    plt.close(fig)

    print(f"peak alpha_I = {peak_v:.4f} at t = {peak_t}; "
          f"final attack rate = {alpha[-1, 2]:.3f}")
    for k in (1, 2, 3, 4):
        j = int(np.nanargmax(C[k - 1]))
        print(f"  k = {k}: max C = {C[k - 1, j]:.4f} at tau = {taus[j]}")


if __name__ == "__main__":
    _selfcheck()  # closed-form design vs the probing implementation of theory_expansion
    make_figure()
