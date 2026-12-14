"""
Free energy diagram of the phenyl migration 5a -> TS on the triplet and the quintet surface
(revise_paper/lno_dg_mol5a_molts.png, Fig. 4 of the main text).

The free energies are the extrapolated LNO-AFQMC/pt2CCSD electronic energies plus the quasi-RRHO free energy
corrections at 298.15 K: the "Delta G (qRRHO)" row of Tab. S15 of the SI (Tab. III of the main text), given
relative to the triplet state of 5a, in kcal/mol with one standard deviation of the stochastic error.

    python make_paper_dg_fig.py
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.normpath(os.path.join(HERE, "..", "..", "revise_paper", "lno_dg_mol5a_molts.png"))

# Delta G (qRRHO) relative to 3(5a): value, error
DG = {("5a", 3): (0.00, 0.00), ("5a", 5): (-0.48, 0.78),      # 5(5a) - 3(5a)
      ("TS", 3): (32.30, 0.71), ("TS", 5): (23.00, 0.68)}     # 3TS - 3(5a), 5TS - 3(5a)
BARRIER = {3: (32.30, 0.71), 5: (23.49, 0.70)}                # 3TS - 3(5a), 5TS - 5(5a)

# same colours as the triplet and the quintet state of the extrapolation figure
COLOR = {3: "C2", 5: "C4"}
NAME = {3: "triplet ($S=1$)", 5: "quintet ($S=2$)"}
# as in Fig. S54 of Bhutto et al.: one column per species, the two spin states stacked in it
W = 1.0
X0 = {"5a": 0.0, "TS": 2.3}


def fmt(v, e):
    return f"${v:+.1f}({round(e * 10):d})$" if e > 0 else "$0$"


plt.rcParams.update({"font.size": 10, "axes.labelsize": 10, "xtick.labelsize": 10, "ytick.labelsize": 9, "legend.fontsize": 8.5})
fig, ax = plt.subplots(figsize=(4.4, 3.7))
ax.grid(True, axis="y", alpha=0.3)
ax.set_axisbelow(True)

for mult in (3, 5):
    c = COLOR[mult]
    for species in ("5a", "TS"):
        g = DG[(species, mult)][0]
        ax.plot([X0[species], X0[species] + W], [g, g], "-", color=c, lw=2.0, solid_capstyle="butt",
                label=NAME[mult] if species == "5a" else None)
    # the surface: reactant level to the transition state level of the same spin
    ax.plot([X0["5a"] + W, X0["TS"]], [DG[("5a", mult)][0], DG[("TS", mult)][0]], "--", color=c, lw=1.2)

# values of the levels, relative to 3(5a): above the bar, except for the lower one of the two 5a levels
kw = dict(ha="center", fontsize=9, color="0.15")
for (species, mult), (g, e) in DG.items():
    above = not (species == "5a" and mult == 5)
    ax.annotate(fmt(g, e), (X0[species] + W / 2, g), textcoords="offset points",
                xytext=(0, 3 if above else -4), va="bottom" if above else "top", **kw)

# barriers along each surface, next to the dashed lines
for mult, off in ((3, (-5, 4)), (5, (5, -4))):
    g0, g1 = DG[("5a", mult)][0], DG[("TS", mult)][0]
    b, be = BARRIER[mult]
    ax.annotate(r"$\Delta G^{\ddagger}=" + f"{b:.1f}({round(be * 10):d})$", ((X0["5a"] + W + X0["TS"]) / 2, (g0 + g1) / 2),
                textcoords="offset points", xytext=off, ha="right" if mult == 3 else "left",
                va="bottom" if mult == 3 else "top", fontsize=8.5, color="0.15")

ax.set_xticks([X0["5a"] + W / 2, X0["TS"] + W / 2])
ax.set_xticklabels(["5a", "TS"], fontweight="bold")
ax.tick_params(axis="x", length=0)
ax.set_xlim(-0.45, X0["TS"] + W + 0.3)
ax.set_ylim(-5, 37.5)
ax.set_ylabel(r"$\Delta G$ (kcal/mol)")
ax.legend(loc="upper left", framealpha=0.95, handlelength=1.6, borderpad=0.4, labelspacing=0.35)
fig.tight_layout()
fig.savefig(OUT, dpi=200, bbox_inches="tight")
print("wrote", OUT)
