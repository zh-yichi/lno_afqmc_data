"""
Tables and figures of the "Electronic structure of 5a and TS" subsection of the paper SI, from the
output of es_analysis.py (data) and plot_vesta.py (orbital pictures).  Step 4 of the pipeline, see
README.md.

    python make_si_es.py            # refresh the generated blocks of ../../paper/supplementary/si.tex
    python make_si_es.py --dry-run  # only write the blocks to si_es_blocks.tex, leave si.tex alone

Input:   <sys>/<sys>_uks_es.npz, <sys>/<sys>_uks_atoms.csv and <sys>/cubes_view/*.png for the four
         systems; ../chkfiles/<sys>_uks.chk for the geometries
Output:  ../../paper/supplementary/fig_5a_es/<sys>_no<k>.png, <sys>_<pair>_<spin>_<kind>.png
                                           cropped orbital pictures
         ../../paper/supplementary/no_occ_5a_ts.png   NO occupation spectrum (Fig. of the SI)
         si_es_blocks.tex                  the generated LaTeX blocks, for reference
         ../../paper/supplementary/si.tex  the blocks between the markers
                                               % >>> es:<name>   ...   % <<< es:<name>
                                           are replaced in place (name = charges, fe3d, fig3d-5a,
                                           fig3d-ts, bonds, fig-bond-5a, fig-bond-ts); everything else in si.tex is
                                           untouched, so the prose can be edited by hand.
"""

import csv
import os
import sys

import matplotlib
import numpy as np
from PIL import Image
from pyscf import lib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SUPP = os.path.normpath(os.path.join(ROOT, "..", "paper", "supplementary"))
FIGDIR = os.path.join(SUPP, "fig_5a_es")
SI = os.path.join(SUPP, "si.tex")
S = ["mol5a_triplet", "mol5a_quintet", "molts_triplet", "molts_quintet"]
LAB = {"mol5a_triplet": r"$^3$\textbf{5a}", "mol5a_quintet": r"$^5$\textbf{5a}", "molts_triplet": r"$^3$\textbf{TS}", "molts_quintet": r"$^5$\textbf{TS}"}
FE, NA, NB, CI = 0, 73, 74, 75
DRY = "--dry-run" in sys.argv

os.makedirs(FIGDIR, exist_ok=True)
ES, AT, GEO = {}, {}, {}
for s in S:
    z = np.load(f"{HERE}/{s}/{s}_uks_es.npz", allow_pickle=True)
    ES[s] = {k: (z[k].item() if z[k].ndim == 0 else z[k]) for k in z.files}
    with open(f"{HERE}/{s}/{s}_uks_atoms.csv") as f:
        AT[s] = list(csv.DictReader(f))
    x = lib.chkfile.load_mol(f"{ROOT}/chkfiles/{s}_uks.chk").atom_coords(unit="angstrom")
    GEO[s] = {"FeC": float(np.linalg.norm(x[FE] - x[CI])), "NC": float(np.linalg.norm(x[NA] - x[CI]))}
BLOCKS = {}


# ---------------------------------------------------------------- charges and spin densities
rows = []
for qty, keys in (("$q_A$", ("q_iao", "q_metalowdin")), (r"$\rho_A$", ("spin_iao", "spin_metalowdin"))):  # IAO and mL only (Tab. S11)
    for first, (name, ia) in zip((True, False, False), (("Fe", FE), (r"N$_\alpha$", NA), (r"C$_{ipso}$", CI))):
        rows.append(f"{qty if first else ''} & {name} & " + " & ".join(f"{float(AT[s][ia][k]):+.2f}" for s in S for k in keys) + r" \\")
    rows.append(r"\addlinespace")
BLOCKS["charges"] = "\n".join(rows)

# ---------------------------------------------------------------- Fe 3d natural orbitals
rows = []
for s in S:
    n, w_iao, w_ml = ES[s]["no_occ"], ES[s]["W_iao_Fe3d"], ES[s]["W_ml_Fe3d"]
    for i, k in enumerate(ES[s]["fe3d_nos"]):
        rows.append(f"{LAB[s] if i == 0 else ''} & {k} & {n[k]:.3f} & {w_iao[k]:.2f} & {w_ml[k]:.2f} \\\\")
    rows.append(r"\addlinespace")
BLOCKS["fe3d"] = "\n".join(rows)


# ---------------------------------------------------------------- orbital pictures
def crop(src, dst, pad=12):
    """Trim a VESTA rendering to the bounding box of its non-white pixels."""
    im = Image.open(src).convert("RGB")
    arr = np.asarray(im)
    ys, xs = np.where((arr < 245).any(axis=2))
    im.crop((max(xs.min() - pad, 0), max(ys.min() - pad, 0), min(xs.max() + pad, im.size[0]), min(ys.max() + pad, im.size[1]))).save(dst)


def picture(s, stem):
    """Crop <sys>/cubes_view/<sys>_uks_<stem>_occ*.png into fig_5a_es/; returns the published path or None."""
    cdir = f"{HERE}/{s}/cubes_view"
    src = [f for f in os.listdir(cdir) if f.startswith(f"{s}_uks_{stem}_occ") and f.endswith(".png")]
    if not src:
        return None
    dst = f"{FIGDIR}/{s}_{stem}.png"
    crop(f"{cdir}/{src[0]}", dst)
    return os.path.relpath(dst, SUPP)


def panel(path, text, width=0.20):
    return (r"\begin{minipage}[t]{%.3f\textwidth}\centering\includegraphics[width=\linewidth]{%s}\\[2pt]{\footnotesize %s}\end{minipage}"
            % (width, path, text))


def row_block(s, parts, per_row=4, width=0.20):
    """Panels in rows of `per_row`, the first row headed by a rotated state label."""
    head = lambda txt: r"\begin{minipage}[c]{0.035\textwidth}\centering\rotatebox{90}{\small %s}\end{minipage}" % txt
    rows = []
    for k in range(0, len(parts), per_row):
        chunk = parts[k:k + per_row]
        chunk += [r"\begin{minipage}[t]{%.3f\textwidth}~\end{minipage}" % width] * (per_row - len(chunk))
        rows.append(head(LAB[s] if k == 0 else "") + "\n\\hfill\n" + "\n\\hfill\n".join(chunk))
    return "\n\\\\[4pt]\n".join(rows)


missing = []
for fig, systems in (("fig3d-5a", S[:2]), ("fig3d-ts", S[2:])):
    blocks = []
    for s in systems:
        n, w_iao, w_ml = ES[s]["no_occ"], ES[s]["W_iao_Fe3d"], ES[s]["W_ml_Fe3d"]
        parts = []
        for k in ES[s]["fe3d_nos"]:
            path = picture(s, f"no{k:03d}")
            if path is None:
                missing.append(f"{s} NO {k}")
                continue
            parts.append(panel(path, f"NO {k}: $n$ = {n[k]:.3f}, $w_{{3d}}$ = {w_iao[k]:.2f} / {w_ml[k]:.2f}"))
        blocks.append(row_block(s, parts))
    BLOCKS[fig] = "\n\\\\[10pt]\n".join(blocks)

for fig, systems in (("fig-bond-5a", S[:2]), ("fig-bond-ts", S[2:])):
  blocks = []
  for s in systems:
    parts = []
    names, occ, share = list(ES[s]["bondorb_name"]), ES[s]["bondorb_occ"], ES[s]["bondorb_share_a"]
    for pair, ptxt, wlab in (("FeC", "Fe--C", r"w_{\mathrm{Fe}}"), ("NC", "N--C", r"w_{\mathrm{N}_\alpha}")):
        for spin, stxt in (("alpha", r"\alpha"), ("beta", r"\beta")):
            for kind, ktxt in (("bond", r"\sigma"), ("anti", r"\sigma^*")):
                j = names.index(f"{pair}_iao_{spin}_{kind}")
                path = picture(s, f"bond_{pair}_{spin}_{kind}")
                if path is None:
                    missing.append(f"{s} {pair} {spin} {kind}")
                    continue
                parts.append(panel(path, f"{ptxt} ${ktxt}$ (${stxt}$): $n$ = {occ[j]:.2f}, ${wlab}$ = {share[j]:.2f}"))
    blocks.append(row_block(s, parts))
  BLOCKS[fig] = "\n\\\\[10pt]\n".join(blocks)
if missing:
    print("WARNING: no rendering for " + ", ".join(missing) + " (run make_view_cubes.py and plot_vesta.py)")

# ---------------------------------------------------------------- bond orders and bond orbitals
rows = []
for s in S:
    names, occ, share = list(ES[s]["bondorb_name"]), ES[s]["bondorb_occ"], ES[s]["bondorb_share_a"]
    bo = dict(zip(ES[s]["bond_pairs"], zip(ES[s]["bond_iao"], ES[s]["bond_ml"])))
    for first, pair, ptxt, key in ((True, "FeC", r"Fe--C$_{ipso}$", "Fe-C"), (False, "NC", r"N$_\alpha$--C$_{ipso}$", "N-C")):
        cells = [LAB[s] if first else "", ptxt, f"{GEO[s][pair]:.3f}", f"{bo[key][0]:.2f}", f"{bo[key][1]:.2f}"]
        for scheme in ("iao", "ml"):
            for kind in ("bond", "anti"):  # summed over spin; w_A is the mean of the two spins
                jj = [names.index(f"{pair}_{scheme}_{spin}_{kind}") for spin in ("alpha", "beta")]
                cells += [f"{occ[jj].sum():.2f}", f"{share[jj].mean():.2f}"]
        rows.append(" & ".join(cells) + r" \\")
    rows.append(r"\addlinespace")
BLOCKS["bonds"] = "\n".join(rows)

# ---------------------------------------------------------------- NO occupation spectrum
plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "legend.fontsize": 8})
fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.9), sharey=True)
for ax, systems, title in ((axes[0], S[:2], "5a"), (axes[1], S[2:], "TS")):
    for s, c, mk in zip(systems, ("C2", "C4"), ("^", "*")):
        n = ES[s]["no_occ"]
        nb = int(ES[s]["nelec"].min())
        k = np.arange(len(n)) - nb
        sel = slice(nb - 10, nb + 12)
        ax.plot(k[sel], n[sel], marker=mk, ms=7 if mk == "*" else 5, color=c, lw=0.8, label=LAB[s].replace(r"\textbf{", "").replace("}", ""))
    ax.set_xlabel(r"NO index $k - N_\beta$")
    ax.set_title(title, fontweight="bold")
    ax.grid(alpha=0.3)
    ax.legend(frameon=False)
axes[0].set_ylabel("occupation $n_k$")
plt.tight_layout()
plt.savefig(f"{SUPP}/no_occ_5a_ts.png", dpi=200)
plt.close()

# ---------------------------------------------------------------- write
with open(f"{HERE}/si_es_blocks.tex", "w") as f:
    for name, body in BLOCKS.items():
        f.write(f"% >>> es:{name}\n{body}\n% <<< es:{name}\n\n")
print("blocks written to si_es_blocks.tex:", ", ".join(BLOCKS))
if not DRY:
    text = open(SI).read()
    for name, body in BLOCKS.items():
        a, b = f"% >>> es:{name}\n", f"% <<< es:{name}\n"
        if text.count(a) != 1 or text.count(b) != 1:
            sys.exit(f"marker es:{name} not found exactly once in {SI}")
        i, j = text.index(a) + len(a), text.index(b)
        text = text[:i] + body + "\n" + text[j:]
    open(SI, "w").write(text)
    print("updated", SI)
