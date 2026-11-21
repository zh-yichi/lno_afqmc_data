"""Figure of the N N2 scan (fig_n2_scan_n.pdf) from results_n/N*_{rhf,cisd}.json of n2_product_probe.py."""
import glob
import json
import os
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
guides = {
    "rhf": dict(label=r"$|\psi\rangle$", color="#1f77b4", marker="o"),
    "cisd": dict(label=r"$(1+T)|\psi\rangle$", color="#d95f02", marker="s"),
}

data = {g: [] for g in guides}
for path in glob.glob(os.path.join(here, "results_n", "N*_*.json")):
    n, g = re.match(r"N(\d+)_(\w+)\.json", os.path.basename(path)).groups()
    data[g].append(json.load(open(path)))
for g in data:
    data[g].sort(key=lambda d: d["n"])

# (ylabel, value, error) per panel
panels = [
    ("pt2CCSD error per monomer (mHa)",
     lambda d: d["pt2_error_per_monomer_mha"], lambda d: d["pt2_err_per_monomer_mha"]),
    (r"$f_{\mathrm{rms}}$",
     lambda d: d["probe_fb_rms"], lambda d: d["probe_fb_rms_err"]),
    ("node encounters per monomer",
     lambda d: d["nodes_total"] / d["n"], lambda d: np.sqrt(d["nodes_total"]) / d["n"]),
    (r"$(1-\langle\cos\Delta\theta\rangle_w)/N$  ($10^{-4}$)",
     lambda d: d["one_minus_cos_theta"] / d["n"] * 1e4,
     lambda d: d["probe_cos_theta_err"] / d["n"] * 1e4),
]

fig, axes = plt.subplots(2, 2, figsize=(8.5, 6.2))
for ax, (ylabel, val, err) in zip(axes.ravel(), panels):
    for g, style in guides.items():
        n = [d["n"] for d in data[g]]
        ax.errorbar(n, [val(d) for d in data[g]], yerr=[err(d) for d in data[g]],
                    lw=1.6, ms=5, capsize=2.5, **style)
    ax.set_xlabel(r"$N$")
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.3)
axes[0, 0].axhline(0, color="k", lw=0.8)
axes[0, 0].legend(loc="lower right", bbox_to_anchor=(1.0, 0.03), ncol=2)
fig.tight_layout()
fig.savefig(os.path.join(here, "fig_n2_scan_n.pdf"))
