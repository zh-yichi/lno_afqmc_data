"""
LNO-AFQMC/pt2CCSD energetics of molecule 5a and of the N-C bond-forming transition state TS (triplet
and quintet each) for the paper: energies at every LNO threshold, dMP2 corrections, weighted linear
extrapolations against dMP2 and the quintet-triplet splittings.  Step A of the pipeline (README.md).

    python make_paper_si_ts.py

Input:   the per-threshold data typed into the ST (TS) and R (5a) dictionaries below, from
         ../molts/molts_lnoafqmc_new.ipynb and ../mol5a/mol5a_lnoafqmc_new.ipynb, and the UKS <S^2>
         and natural-orbital occupations of <sys>/<sys>_uks_es.npz (for the mean-field table)
Output:  ../../paper/lno_ext_mol5a_molts_total.png      Fig. 4 of the main text
         ../../paper/supplementary/lno_gap_mol5a_molts.png   Fig. S7 of the SI
         ../../paper/si_mol5a_lno.tex   the LaTeX of the 5a/TS tables (mean fields, energies at each
                                        threshold, splittings, fit parameters); the SI is maintained
                                        by hand, so copy the table bodies from this file into
                                        paper/supplementary/si.tex when the data change
Stochastic errors are printed with two significant digits.
"""

import os

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
PAPER = os.path.normpath(os.path.join(HERE, "..", "..", "paper"))
HA2KCAL = 627.50961

# ---------------------------------------------------------------- data (molts_lnoafqmc_new.ipynb)
ST = {
    "triplet": dict(dft=-3673.73194328765, hf=-3658.84907573968, s2=3.9656362, mp2ref=-7.18621590715549,
                    rows=[(6.0e-5, 145, -6.85728320, -7.37383608, -7.66722, 0.00074),
                          (3.0e-5, 200, -6.98555396, -7.48183701, -7.80066, 0.00076),
                          (1.8e-5, 242, -7.04852053, -7.53416699, -7.86457, 0.00080),
                          (1.0e-5, 299, -7.09654667, -7.57261292, -7.91453, 0.00084),
                          (6.0e-6, 356, -7.12552817, -7.59492168, -7.94324, 0.00093)]),
    "quintet": dict(dft=-3673.73420590557, hf=-3658.9229756939, s2=7.3421667, mp2ref=-7.16253102368541,
                    rows=[(6.0e-5, 126, -6.83847917, -7.33642060, -7.61756, 0.00066),
                          (3.0e-5, 167, -6.96804250, -7.44359123, -7.75017, 0.00063),
                          (1.8e-5, 207, -7.02715407, -7.49135758, -7.80779, 0.00072),
                          (1.0e-5, 260, -7.07464791, -7.52918534, -7.85760, 0.00080),
                          (6.0e-6, 311, -7.10379808, -7.55135443, -7.88561, 0.00081)]),
}


def lin_ext(x, y, y_err):
    A = np.column_stack([np.ones_like(x), x])
    W = np.diag(1 / y_err**2)
    cov = np.linalg.inv(A.T @ W @ A)
    a, b = cov @ (A.T @ W @ y)
    return a, b, np.sqrt(cov[0, 0]), np.sqrt(cov[1, 1])


for k, d in ST.items():
    r = np.array(d["rows"])
    d["thresh"], d["lcs"], d["mp2"], d["ccsd"], d["afqmc"], d["err"] = r.T
    d["dmp2"] = d["mp2ref"] - d["mp2"]
    d["a"], d["b"], d["da"], d["db"] = lin_ext(d["dmp2"], d["afqmc"], d["err"])
    d["etot_afqmc"] = d["hf"] + d["afqmc"]
    d["etot_corr"] = d["etot_afqmc"] + d["dmp2"]
    d["etot_ccsd"] = d["hf"] + d["ccsd"]
    d["etot_mp2"] = d["hf"] + d["mp2"]
    d["ext"] = d["hf"] + d["a"]
T3, T5 = ST["triplet"], ST["quintet"]


def fth(v):
    e = int(np.floor(np.log10(v)))
    return f"${v / 10.0**e:.1f}\\times10^{{{e}}}$"


def fe(x, err):
    """x(err) with the stochastic error rounded to two significant digits."""
    k = int(np.floor(np.log10(err))) - 1   # decimal exponent of the last kept digit
    e = int(round(err / 10.0**k))
    if e >= 100:
        k += 1
        e = int(round(err / 10.0**k))
    return f"${x:.{max(-k, 0)}f}({e})$"


def rows_state(d, lab):
    rows = []
    for i in range(len(d["thresh"])):
        rows.append(f"{lab if i == 0 else ''} & {fth(d['thresh'][i])} & {int(d['lcs'][i])} & ${d['dmp2'][i]:.5f}$ & ${d['etot_mp2'][i]:.6f}$ & ${d['etot_ccsd'][i]:.6f}$ & "
                    f"{fe(d['etot_afqmc'][i], d['err'][i])} & {fe(d['etot_corr'][i], d['err'][i])} \\\\")
    rows.append(f" & extrapolated & & $0$ & ${d['hf'] + d['mp2ref']:.6f}$ & & {fe(d['hf'] + d['a'], d['da'])} & \\\\")
    return rows


def table_state(d, name, label):
    rows = []
    for i in range(len(d["thresh"])):
        rows.append(f"{fth(d['thresh'][i])} & {int(d['lcs'][i])} & ${d['dmp2'][i]:.5f}$ & ${d['etot_mp2'][i]:.6f}$ & ${d['etot_ccsd'][i]:.6f}$ & "
                    f"{fe(d['etot_afqmc'][i], d['err'][i])} & {fe(d['etot_corr'][i], d['err'][i])} \\\\")
    rows.append(r"\midrule")
    rows.append(f"extrapolated & & $0$ & ${d['hf'] + d['mp2ref']:.6f}$ & & {fe(d['ext'], d['da'])} & \\\\")
    return (r"\begin{table}[htbp]" "\n" r"\centering" "\n"
            f"\\caption{{{name} state of the transition state \\textbf{{TS}}.  Total energies in $E_h$.}}\n"
            f"\\label{{{label}}}\n" r"\setlength{\tabcolsep}{4pt}\footnotesize" "\n" r"\begin{tabular}{lrrrrrr}" "\n" r"\toprule" "\n"
            r"$\xi$ & LCS & $\dmp$ ($E_h$) & LNO-MP2 & LNO-CCSD & LNO-AFQMC/pt2CCSD & \ \ $+\dmp$ \\" "\n" r"\midrule" "\n"
            + "\n".join(rows) + "\n" r"\bottomrule" "\n" r"\end{tabular}" "\n" r"\end{table}")


gap_ccsd = (T5["etot_ccsd"] - T3["etot_ccsd"]) * HA2KCAL
gap_afqmc = (T5["etot_afqmc"] - T3["etot_afqmc"]) * HA2KCAL
gap_corr = (T5["etot_corr"] - T3["etot_corr"]) * HA2KCAL
gap_err = np.sqrt(T5["err"]**2 + T3["err"]**2) * HA2KCAL
gap_ext = (T5["ext"] - T3["ext"]) * HA2KCAL
gap_ext_err = np.sqrt(T5["da"]**2 + T3["da"]**2) * HA2KCAL


def fg(x, err):
    return f"${x:+.2f}({int(round(err * 100))})$"


gap_rows = "\n".join(f"{fth(T3['thresh'][i])} & ${gap_ccsd[i]:+.2f}$ & {fg(gap_afqmc[i], gap_err[i])} & {fg(gap_corr[i], gap_err[i])} \\\\" for i in range(len(T3['thresh'])))
dft_gap, hf_gap, mp2_gap = (T5["dft"] - T3["dft"]) * HA2KCAL, (T5["hf"] - T3["hf"]) * HA2KCAL, ((T5["hf"] + T5["mp2ref"]) - (T3["hf"] + T3["mp2ref"])) * HA2KCAL

# ---------------------------------------------------------------- figures (style of the 5a figures)
plt.rcParams.update({"font.size": 11, "axes.labelsize": 11, "axes.titlesize": 11, "xtick.labelsize": 10, "ytick.labelsize": 10,
                     "legend.fontsize": 8, "lines.linewidth": 1.6, "lines.markersize": 6})
sigma = 1
# 5a per-threshold data (kinetics_spin_analysis.ipynb / Tabs. mol5a-triplet, mol5a-quintet): thresh, LCS, MP2, CCSD, AFQMC, err
R = {
    "triplet": dict(hf=-3658.92379333871, mp2ref=-7.145273841548517, ext=-3666.906487, ext_err=0.000849,
                    rows=[(6.0e-5, 129, -6.82641661, -7.33963179, -7.62969, 0.00075), (3.0e-5, 170, -6.94902921, -7.44432294, -7.76627, 0.00089),
                          (1.8e-5, 213, -7.00874197, -7.49459474, -7.82911, 0.00096), (1.0e-5, 269, -7.05573727, -7.53318434, -7.88653, 0.00098),
                          (6.0e-6, 321, -7.08443993, -7.55598124, -7.91400, 0.00101)]),
    "quintet": dict(hf=-3658.98820045523, mp2ref=-7.09287510984460, ext=-3666.905777, ext_err=0.000898,
                    rows=[(6.0e-5, 134, -6.77981962, -7.30698428, -7.58938, 0.00085), (3.0e-5, 183, -6.89928905, -7.40764819, -7.71406, 0.00088),
                          (1.8e-5, 228, -6.95794074, -7.45738059, -7.77799, 0.00096), (1.0e-5, 296, -7.00470157, -7.49579381, -7.82806, 0.00109),
                          (6.0e-6, 350, -7.03326228, -7.51831196, -7.85197, 0.00102)]),
}
for d in R.values():
    r = np.array(d["rows"])
    d["thresh"], d["lcs"], d["mp2"], d["ccsd"], d["afqmc"], d["err"] = r.T
    d["dmp2"] = d["mp2ref"] - d["mp2"]
    d["etot_afqmc"] = d["hf"] + d["afqmc"]
    d["etot_corr"] = d["etot_afqmc"] + d["dmp2"]
    d["etot_ccsd"] = d["hf"] + d["ccsd"]
    d["etot_mp2"] = d["hf"] + d["mp2"]
R3, R5 = R["triplet"], R["quintet"]
R3.update(dft=-3673.76642998571, s2=4.9852); R5.update(dft=-3673.77226293752, s2=8.1551)
for d in (R3, R5):
    d["a"], d["b"], d["da"], d["db"] = lin_ext(d["dmp2"], d["afqmc"], d["err"])
    d["etot"] = d["hf"] + d["a"]
ES = {}
for key, name in (("R3", "mol5a_triplet"), ("R5", "mol5a_quintet"), ("T3", "molts_triplet"), ("T5", "molts_quintet")):
    z = np.load(f"{HERE}/{name}/{name}_uks_es.npz", allow_pickle=True)
    ES[key] = dict(s2_uks=float(z["s2"]), nu=float(z["n_unpaired"]))
STATES = [("$^3$\\textbf{5a}", R3, ES["R3"]), ("$^5$\\textbf{5a}", R5, ES["R5"]), ("$^3$\\textbf{TS}", T3, ES["T3"]), ("$^5$\\textbf{TS}", T5, ES["T5"])]
panels = [
    ("(a)", r"\textbf{5a}", R3, R5, (R5["etot_afqmc"] - R3["etot_afqmc"]) * HA2KCAL, (R5["etot_corr"] - R3["etot_corr"]) * HA2KCAL,
     np.sqrt(R5["err"]**2 + R3["err"]**2) * HA2KCAL, (R5["ext"] - R3["ext"]) * HA2KCAL, np.sqrt(R5["ext_err"]**2 + R3["ext_err"]**2) * HA2KCAL, r"$E(^5\mathbf{5a}) - E(^3\mathbf{5a})$ (kcal/mol)"),
    ("(b)", r"\textbf{TS}", T3, T5, gap_afqmc, gap_corr, gap_err, gap_ext, gap_ext_err, r"$E(^5\mathbf{TS}) - E(^3\mathbf{TS})$ (kcal/mol)"),
]
plt.rcParams.update({"font.size": 12, "axes.labelsize": 12, "axes.titlesize": 13, "xtick.labelsize": 11, "ytick.labelsize": 11, "legend.fontsize": 10})
fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.2))
for ax, (lab, title, d3, d5, ga, gc, ge, gx, gxe, ylab) in zip(axes, panels):
    th = d3["thresh"]
    ax.errorbar(th, ga, ge * sigma, fmt="^--", capsize=4, color="C0", label="LNO-AFQMC/pt2CCSD")
    ax.errorbar(th, gc, ge * sigma, fmt="o--", capsize=4, color="C1", label=r"LNO-AFQMC/pt2CCSD $+\Delta_{\mathrm{MP2}}$")
    x = np.linspace(th.min() / 1.15, th.max() * 1.15, 50)
    ax.fill_between(x, gx + gxe * sigma, gx - gxe * sigma, color="C3", alpha=0.3, label="EXT-LNO-AFQMC/pt2CCSD")
    ax.set_xscale("log")
    ax.set_xlim(th.max() * 1.15, th.min() / 1.15)
    ax.set_xticks(th, [f"{t:.1e}".replace("e-0", "e-") for t in th])
    ax.minorticks_off()
    ax.set_xlabel(r"LNO threshold $\xi$")
    ax.set_ylabel(ylab)
    ax.set_title(title.replace(r"\textbf{", "").replace("}", ""), fontweight="bold")
    axt = ax.twiny()
    axt.set_xscale("log")
    axt.set_xlim(ax.get_xlim())
    axt.set_xticks(th, [f"{int(a_)} / {int(b_)}" for a_, b_ in zip(d3["lcs"], d5["lcs"])], fontsize=9)
    axt.minorticks_off()
    axt.set_xlabel("largest LCS (triplet / quintet)")
    ax.legend(frameon=True, loc="lower right")
    ax.grid(alpha=0.3, which="both")
    ax.text(-0.12, 1.14, lab, transform=ax.transAxes, fontsize=16, fontweight="bold", va="bottom")
plt.tight_layout()
plt.savefig(f"{PAPER}/supplementary/lno_gap_mol5a_molts.png", dpi=150)
plt.close()


# ---------------------------------------------------------------- main-text figure: 5a and TS extrapolations side by side
from matplotlib.ticker import MaxNLocator  # noqa: E402


def fmt_thresh(v):
    e = int(np.floor(np.log10(v)))
    ms = f"{v / 10.0**e:.1f}".rstrip("0").rstrip(".")
    return f"{ms}e{e}"


def rdict(d):
    return dict(mp2cr=d["dmp2"], afqmc=d["afqmc"], afqmc_err=d["err"], ext=d["a"], ext_err=d["da"], slope=d["b"], mf=d["hf"], thresh=d["thresh"])


plt.rcParams.update({"font.size": 11, "axes.labelsize": 11, "axes.titlesize": 11, "xtick.labelsize": 10, "ytick.labelsize": 10,
                     "legend.fontsize": 8, "lines.linewidth": 1.6, "lines.markersize": 6})
fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.6))
for ax, lab, title, states, zoom_x in (
        (axes[0], "(a)", r"\textbf{5a}", (("triplet ($S=1$)", "C2", "^", rdict(R3)), ("quintet ($S=2$)", "C4", "*", rdict(R5))), 0.0042),
        (axes[1], "(b)", r"\textbf{TS}", (("triplet ($S=1$)", "C2", "^", rdict(T3)), ("quintet ($S=2$)", "C4", "*", rdict(T5))), 0.0042)):
    e0 = states[0][3]["mf"] + states[0][3]["ext"]
    axi = ax.inset_axes([0.60, 0.54, 0.37, 0.42])
    xmin = min(r["mp2cr"].min() for _, _, _, r in states)
    for a, zoomed in ((ax, False), (axi, True)):
        x = np.linspace(xmin * 1.06, -xmin * 0.04, 200)
        for label, color, marker, r in states:
            shift = (r["mf"] - e0) * 1e3
            a.plot(x, shift + (r["ext"] + r["slope"] * x) * 1e3, "-", color=color, lw=1.5)
            a.errorbar(r["mp2cr"], shift + r["afqmc"] * 1e3, r["afqmc_err"] * sigma * 1e3, fmt=marker, capsize=5,
                       ms=10 if marker == "*" else None, color=color, label=f"LNO-AFQMC/pt2CCSD, {label}")
            a.errorbar(0, shift + r["ext"] * 1e3, r["ext_err"] * sigma * 1e3, fmt="x", ms=10, mew=2, capsize=5 if zoomed else 0,
                       color=color, label=f"EXT-LNO-AFQMC/pt2CCSD, {label}")
            if zoomed:
                a.axhspan(shift + (r["ext"] - r["ext_err"] * sigma) * 1e3, shift + (r["ext"] + r["ext_err"] * sigma) * 1e3, color=color, alpha=0.18, lw=0)
        a.grid(True, alpha=0.3)
    r = states[0][3]
    for t, xx, yy in zip(r["thresh"], r["mp2cr"], r["afqmc"]):
        ax.annotate(fmt_thresh(t), (xx, (r["mf"] - e0 + yy) * 1e3), textcoords="offset points", xytext=(7, 3), fontsize=8.5, color="dimgrey", ha="left")
    ax.set_xlabel(r"$\Delta_{\mathrm{MP2}}$ (Ha)")
    ax.set_ylabel(r"$E - E_{\mathrm{EXT}}(S=1)$ (m$E_h$)")
    ax.legend(loc="lower left", fontsize=8, framealpha=0.95, handlelength=1.6, borderpad=0.4, labelspacing=0.35)
    ints = [(r_["mf"] - e0 + r_["ext"]) * 1e3 for _, _, _, r_ in states]
    axi.set_xlim(-zoom_x, zoom_x * 0.12)
    axi.set_ylim(min(ints) - 2.6, max(ints) + 3.0)
    axi.xaxis.set_major_locator(MaxNLocator(4))
    axi.tick_params(labelsize=7)
    axi.text(0.04, 0.05, "zoom", transform=axi.transAxes, fontsize=8, color="dimgrey", va="bottom", ha="left")
    g = (states[1][3]["mf"] + states[1][3]["ext"] - states[0][3]["mf"] - states[0][3]["ext"]) * HA2KCAL
    ge = np.sqrt(states[1][3]["ext_err"]**2 + states[0][3]["ext_err"]**2) * HA2KCAL
    axi.text(0.96, 0.95, r"$E(S{=}2)-E(S{=}1)$" + "\n" + f"$= {g:+.2f}({ge * 100:.0f})$ kcal/mol", transform=axi.transAxes, fontsize=7.5, va="top", ha="right")
    ax.set_title(title.replace(r"\textbf{", "").replace("}", ""), fontweight="bold")
    ax.text(-0.14, 1.03, lab, transform=ax.transAxes, fontsize=14, fontweight="bold", va="bottom")
fig.tight_layout()
fig.savefig(f"{PAPER}/lno_ext_mol5a_molts_total.png", dpi=200, bbox_inches="tight")
plt.close()

# spreads for the analysis paragraphs
SPREAD = {lab: (d["etot_corr"].max() - d["etot_corr"].min()) * 1e3 for lab, d, e in STATES}
LNO_DROP = {lab: (d["etot_afqmc"][0] - d["etot_afqmc"][-1]) * 1e3 for lab, d, e in STATES}

# ---------------------------------------------------------------- tex
tex = r"""
%% ---------------------------------------------------------------------------
%% Generated by holland/analysis/make_paper_si_ts.py (5a and TS energies at each LNO threshold, dMP2
%% corrections, extrapolation; data from mol5a/mol5a_lnoafqmc_new.ipynb and molts/molts_lnoafqmc_new.ipynb).
%% Edit the script, not this file.
\paragraph{Computational details.}
The $S=1$ and $S=2$ geometries of \textbf{5a}, and of the transition state (\textbf{TS}) of the migration
of its phenyl group from iron to the proximal hydrazido nitrogen that converts \textbf{5a} into its iron(II)
hydrazido product, are those optimized at the B3LYP/def2-TZVP level in the reference above and are used
without modification; all contain 112 atoms (FeN$_4$C$_{41}$H$_{64}$Si$_2$, 392 electrons).  Scalar
relativistic effects are treated with the exact two-component (X2C) Hamiltonian.  The basis is cc-pwCVTZ-DK
on Fe and cc-pVDZ-DK on all other atoms, giving 1088 orbitals; chemical cores (60 orbitals) are frozen in
the correlated calculations, leaving 272 correlated electrons.  Density fitting is used throughout.  The
reference determinant of every state is an unrestricted Hartree--Fock (UHF) determinant converged from a
B3LYP guess.  Intrinsic atomic orbitals are used for the localization.  The LNO threshold $\xi$ refers to
the virtual local correlation space (LCS); the occupied threshold is $10\xi$.  The states are labelled
$^3$\textbf{5a}, $^5$\textbf{5a}, $^3$\textbf{TS} and $^5$\textbf{TS}.

The mean-field and canonical MP2 energies are collected in Tab.~\ref{tab:mol5a-mf}.  The reference
(non-truncated) DF-MP2 correlation energies listed there define the $\dmp$ correction of
Eq.~\eqref{eq:si-dmp2}, which is tabulated per threshold in Tab.~\ref{tab:mol5a-triplet}.  Unlike the
benzene dimer of Sec.~\ref{sec:bz}, these systems admit no canonical AFQMC/pt2CCSD reference, so the
extrapolation of Sec.~\ref{sec:bz-ext} --- validated there against the canonical result in two basis sets
--- is the only route to an untruncated estimate.

\begin{table}[htbp]
\centering
\caption{Mean-field and canonical (non-truncated) energies of \textbf{5a} and \textbf{TS} in $E_h$.
$\langle S^2\rangle$ is the expectation value of the total-spin operator for the B3LYP and the UHF
determinant (2 for a spin-pure triplet, 6 for a quintet).  $E_{\text{MP2}}$ is the total canonical MP2
energy, $E_{\text{UHF}}+E^{\text{corr}}_{\text{MP2}}$.  $N_U=\sum_k\min(n_k,2-n_k)$ is the number of
effectively unpaired electrons of the B3LYP determinant, from the natural-orbital occupations $n_k$ of
Sec.~\ref{sec:mol5a-es} (2 and 4 for spin-pure triplets and quintets).  The last rows give the
quintet--triplet splittings $\Delta E = E(S=2)-E(S=1)$ in kcal/mol.}
\label{tab:mol5a-mf}
\label{tab:molts-mf}
\label{tab:mol5a-es-energies}
\small
\begin{tabular}{lccccccc}
\toprule
State & $E_{\text{B3LYP}}$ & $\langle S^2\rangle_{\text{B3LYP}}$ & $N_U$ & $E_{\text{UHF}}$ & $\langle S^2\rangle_{\text{UHF}}$
      & $E_{\text{MP2}}^{\text{corr}}$ & $E_{\text{MP2}}$ \\
\midrule
%(mf)s
\midrule
\multicolumn{8}{l}{$\Delta E$ of \textbf{5a} (kcal/mol):\quad B3LYP $%(dftgap5a).2f$,\quad UHF $%(hfgap5a).2f$,\quad MP2 $%(mp2gap5a).2f$} \\
\multicolumn{8}{l}{$\Delta E$ of \textbf{TS} (kcal/mol):\quad B3LYP $%(dftgap).2f$,\quad UHF $%(hfgap).2f$,\quad MP2 $%(mp2gap).2f$} \\
\bottomrule
\end{tabular}
\end{table}

The B3LYP determinants are almost spin pure ($\langle S^2\rangle$ within 0.4 of the ideal values, $N_U$
within 0.4 of the nominal number of unpaired electrons), whereas the UHF determinants are heavily
contaminated, most of all the triplets ($\langle S^2\rangle$ = %(s2r3).2f and %(s2t3).2f against 2): UHF
overpolarizes the Fe--N $\pi$ system of \textbf{5a} into a high-spin iron antiferromagnetically coupled to a
ligand radical (Sec.~\ref{sec:mol5a-es}).  The consequence is seen in the splittings: UHF favours the quintet
by %(hfgap5a_abs).0f kcal/mol for \textbf{5a} and %(hfgap_abs).0f kcal/mol for \textbf{TS}, MP2 corrects most of this,
and B3LYP puts the quintet %(dftgap5a_abs).1f and %(dftgap_abs).1f kcal/mol below the triplet.  The correlated
LNO-AFQMC/pt2CCSD energies below start from these UHF references.

\subsection{Energies at each LNO threshold}
\label{sec:molts}

Table~\ref{tab:mol5a-triplet} gives the total energies of the four states at every LNO threshold used:
five thresholds, $\xi = 6\times10^{-5}$ to $6\times10^{-6}$, for \textbf{5a} and four, $6\times10^{-5}$ to
$10^{-5}$, for \textbf{TS}.  ``LCS'' is the number of orbitals in the largest local correlation space
encountered at that threshold.  All energies are total energies in $E_h$, obtained by adding the UHF energy
of Tab.~\ref{tab:mol5a-mf} to the corresponding correlation energy.  Numbers in parentheses are one standard
deviation of the stochastic error on the last two digits.  The last row of each block is the value
extrapolated to $\dmp = 0$ (Sec.~\ref{sec:mol5a-ext}).  The resulting quintet--triplet splittings are
collected in Tab.~\ref{tab:mol5a-gap} and shown in Fig.~\ref{fig:mol5a-gap}.

\begin{table}[htbp]
\centering
\caption{Total energies ($E_h$) of the triplet and quintet states of \textbf{5a} and \textbf{TS} at each
LNO threshold $\xi$.}
\label{tab:mol5a-triplet}
\label{tab:mol5a-quintet}
\label{tab:molts-triplet}
\label{tab:molts-quintet}
\setlength{\tabcolsep}{2.5pt}\footnotesize
\begin{tabular}{llrrrrrr}
\toprule
State & $\xi$ & LCS & $\dmp$ ($E_h$) & LNO-MP2 & LNO-CCSD & LNO-AFQMC/pt2CCSD & \ \ $+\dmp$ \\
\midrule
%(thresh)s
\bottomrule
\end{tabular}
\end{table}

The LNO-AFQMC/pt2CCSD total energies of all four states decrease monotonically as the threshold is
tightened, by %(drop_r3).0f--%(drop_t5).0f m$E_h$ between $\xi=6\times10^{-5}$ and the tightest threshold, while
the largest LCS grows from about 130 to 260--350 orbitals.  Adding the $\dmp$ correction removes most of this
dependence: the corrected energies vary by only %(spread_min).0f--%(spread_max).0f m$E_h$ over the same range and
are converged to about 1 kcal/mol at the two tightest thresholds, which is what makes the extrapolation of
Sec.~\ref{sec:mol5a-ext} well conditioned.

\begin{table}[htbp]
\centering
\caption{Quintet--triplet splitting $\Delta E = E(S=2)-E(S=1)$ of \textbf{5a} and of \textbf{TS} in kcal/mol,
from Tab.~\ref{tab:mol5a-triplet}.  A positive value corresponds to a triplet ground state.  Numbers in
parentheses are one standard deviation on the last two digits, propagated from the two total energies.  For
reference, the DLPNO-CCSD(T)/def2-TZVPP value of Bhutto \textit{et al.} for \textbf{5a} is $-16$ kcal/mol.}
\label{tab:mol5a-gap}
\label{tab:molts-gap}
\begin{tabular}{llrrr}
\toprule
 & $\xi$ & LNO-CCSD & LNO-AFQMC/pt2CCSD & LNO-AFQMC/pt2CCSD $+\dmp$ \\
\midrule
%(gaprows)s
\bottomrule
\end{tabular}
\end{table}

For \textbf{5a} the uncorrected splitting moves from $%(gapr_first).1f$ kcal/mol at the loosest threshold to
$%(gapr_last).1f$ at the tightest and the corrected one from $%(gapcr_first).1f$ to $%(gapcr_last).1f$, i.e.\ the
quintet preference of the loose thresholds disappears and the extrapolated value, $%(gapext5a_plain)s$ kcal/mol,
leaves the two spin states degenerate within the error.  For \textbf{TS} the same trend stops much earlier:
the corrected splitting settles near $-9$ to $-10$ kcal/mol from $\xi = 1.8\times10^{-5}$ on and extrapolates to
$%(gapext_plain)s$ kcal/mol, so the quintet transition state is robust against the LNO truncation.  LNO-CCSD
at the tightest threshold gives $%(ccsd_r_last).1f$ and $%(ccsd_t_last).1f$ kcal/mol, far more in favour of the quintet
in both cases.

\begin{figure}[htbp]
\centering
\includegraphics[width=\textwidth]{lno_gap_mol5a_molts.png}
\caption{Quintet--triplet splitting $\Delta E = E(S=2)-E(S=1)$ as a function of the LNO threshold for (a)
molecule \textbf{5a} and (b) the transition state \textbf{TS} (Tab.~\ref{tab:mol5a-gap}).  Positive values
correspond to a triplet ground state.  Blue triangles are LNO-AFQMC/pt2CCSD and orange circles include the
$\dmp$ correction; the red band is the splitting obtained from the two extrapolated energies
(Tab.~\ref{tab:mol5a-fit}).  The top axes give the size of the largest LCS for the triplet and the quintet.
Error bars and the width of the band are two standard deviations.}
\label{fig:mol5a-gap}
\label{fig:molts-gap}
\end{figure}

\subsection{Extrapolation against \texorpdfstring{$\dmp$}{DMP2}}
\label{sec:mol5a-ext}

The LNO-AFQMC/pt2CCSD correlation energy of each spin state is extrapolated to the untruncated limit exactly
as described in Sec.~\ref{sec:bz-ext}: a weighted linear fit of Eq.~\eqref{eq:si-fit} against the $\dmp$
correction of Eq.~\eqref{eq:si-dmp2}, each point weighted by the inverse variance of its stochastic error,
with the intercept $a$ taken as the extrapolated correlation energy.  (Eq.~\eqref{eq:si-fit} is written there
for the total energy; here it is applied to the correlation energy instead.  The two differ by the constant
$E_{\text{UHF}}$, so the slope is identical and the intercept shifts by that constant.)  All thresholds of
Tab.~\ref{tab:mol5a-triplet} are included, and the fit parameters are collected in Tab.~\ref{tab:mol5a-fit}.
The fits of \textbf{5a} and of \textbf{TS} are shown side by side in Fig.~4 of the main text, where they are
plotted as total energies on a common axis.  All four states are linear in
$\dmp$ over the whole range sampled (a span of $0.26\ E_h$ in $\dmp$ for \textbf{5a} and $0.24\ E_h$ for
\textbf{TS}), and the slopes are close to $-1$, i.e.\ the LNO truncation error of AFQMC/pt2CCSD tracks the MP2
truncation error almost one for one.  That the slopes differ from $-1$, and from each other, is why the
extrapolated splitting of \textbf{5a} lies about $1$ kcal/mol above the $\dmp$-corrected value at the
tightest threshold rather than coinciding with it; for \textbf{TS}, whose slopes are closer to $-1$, the
extrapolated splitting ($%(gapext_plain)s$ kcal/mol) lies within $1.5$ kcal/mol of the $\dmp$-corrected value
at the tightest threshold ($%(gapcorr_last)s$ kcal/mol).  The reactant is thus spin-ambiguous while the
transition state is firmly a quintet; the consequences for the mechanism are discussed in
Sec.~\ref{sec:mol5a-es}.

\begin{table}[htbp]
\centering
\caption{Parameters of the weighted linear fit of Eq.~\eqref{eq:si-fit} for the four states.  The intercept
$a$ is the extrapolated correlation energy; $E_{\text{UHF}}+a$ is the extrapolated total energy.  Numbers in
parentheses are one standard deviation on the last digits.}
\label{tab:mol5a-fit}
\label{tab:molts-fit}
\begin{tabular}{lccc}
\toprule
State & slope $b$ & intercept $a$ ($E_h$) & $E_{\text{UHF}}+a$ ($E_h$) \\
\midrule
%(fit)s
\bottomrule
\end{tabular}
\end{table}

The slopes of Tab.~\ref{tab:mol5a-fit} are all within 11\%% of $-1$ and the intercepts carry statistical
errors below 1 m$E_h$ (0.6 kcal/mol); the extrapolated splittings follow with errors of 0.8 kcal/mol
(Tab.~\ref{tab:mol5a-gap}).
""" % dict(
    mf="\n".join(f"{lab} & ${d['dft']:.6f}$ & ${e['s2_uks']:.4f}$ & ${e['nu']:.2f}$ & ${d['hf']:.6f}$ & ${d['s2']:.4f}$ & ${d['mp2ref']:.6f}$ & ${d['hf'] + d['mp2ref']:.6f}$ \\\\" for lab, d, e in STATES),
    dftgap5a=(R5["dft"] - R3["dft"]) * HA2KCAL, hfgap5a=(R5["hf"] - R3["hf"]) * HA2KCAL, mp2gap5a=((R5["hf"] + R5["mp2ref"]) - (R3["hf"] + R3["mp2ref"])) * HA2KCAL,
    dftgap=dft_gap, hfgap=hf_gap, mp2gap=mp2_gap,
    thresh="\n".join(sum([rows_state(d, lab) + ([r"\addlinespace"] if k < 3 else []) for k, (lab, d, e) in enumerate(STATES)], [])),
    gaprows="\n".join([f"\\textbf{{5a}} & {fth(R3['thresh'][i])} & ${((R5['etot_ccsd'] - R3['etot_ccsd']) * HA2KCAL)[i]:+.2f}$ & {fg(((R5['etot_afqmc'] - R3['etot_afqmc']) * HA2KCAL)[i], (np.sqrt(R5['err']**2 + R3['err']**2) * HA2KCAL)[i])} & {fg(((R5['etot_corr'] - R3['etot_corr']) * HA2KCAL)[i], (np.sqrt(R5['err']**2 + R3['err']**2) * HA2KCAL)[i])} \\\\".replace("\\textbf{5a}", "\\textbf{5a}" if i == 0 else "") for i in range(5)]
                      + [f" & extrapolated & & {fg((R5['etot'] - R3['etot']) * HA2KCAL, np.sqrt(R5['da']**2 + R3['da']**2) * HA2KCAL)} & \\\\", r"\addlinespace"]
                      + [f"{'\\textbf{TS}' if i == 0 else ''} & {fth(T3['thresh'][i])} & ${gap_ccsd[i]:+.2f}$ & {fg(gap_afqmc[i], gap_err[i])} & {fg(gap_corr[i], gap_err[i])} \\\\" for i in range(len(T3['thresh']))]
                      + [f" & extrapolated & & {fg(gap_ext, gap_ext_err)} & \\\\"]),
    gapext_plain=f"{gap_ext:+.2f}({int(round(gap_ext_err * 100))})", gapcorr_last=f"{gap_corr[-1]:+.2f}({int(round(gap_err[-1] * 100))})",
    s2r3=R3["s2"], s2t3=T3["s2"], hfgap5a_abs=abs((R5["hf"] - R3["hf"]) * HA2KCAL), hfgap_abs=abs(hf_gap),
    dftgap5a_abs=abs((R5["dft"] - R3["dft"]) * HA2KCAL), dftgap_abs=abs(dft_gap),
    drop_r3=LNO_DROP["$^3$\\textbf{5a}"], drop_t5=LNO_DROP["$^5$\\textbf{TS}"], spread_min=min(SPREAD.values()), spread_max=max(SPREAD.values()),
    gapr_first=((R5["etot_afqmc"] - R3["etot_afqmc"]) * HA2KCAL)[0], gapr_last=((R5["etot_afqmc"] - R3["etot_afqmc"]) * HA2KCAL)[-1],
    gapcr_first=((R5["etot_corr"] - R3["etot_corr"]) * HA2KCAL)[0], gapcr_last=((R5["etot_corr"] - R3["etot_corr"]) * HA2KCAL)[-1],
    gapext5a_plain=f"{(R5['etot'] - R3['etot']) * HA2KCAL:+.2f}({int(round(np.sqrt(R5['da']**2 + R3['da']**2) * HA2KCAL * 100))})",
    ccsd_r_last=((R5["etot_ccsd"] - R3["etot_ccsd"]) * HA2KCAL)[-1], ccsd_t_last=gap_ccsd[-1],
    fit="\n".join(f"{lab} & {fe(d['b'], d['db'])} & {fe(d['a'], d['da'])} & {fe(d['hf'] + d['a'], d['da'])} \\\\" for lab, d, e in STATES))

with open(f"{PAPER}/si_mol5a_lno.tex", "w") as f:
    f.write(tex.lstrip("\n"))
print("wrote", f"{PAPER}/si_mol5a_lno.tex")
print(f"5a fits: triplet {R3['etot']:.6f} +/- {R3['da']:.6f} slope {R3['b']:.4f}; quintet {R5['etot']:.6f} +/- {R5['da']:.6f} slope {R5['b']:.4f}")
print(f"triplet ext {T3['ext']:.6f} +/- {T3['da']:.6f} slope {T3['b']:.4f}; quintet ext {T5['ext']:.6f} +/- {T5['da']:.6f} slope {T5['b']:.4f}; gap {gap_ext:+.2f} +/- {gap_ext_err:.2f}")
