"""AFQMC/pt2CCSD error of the correlation energy per monomer vs N for N non-interacting N2
(fig_n2_pt2_n.pdf), from results_n/N*_{rhf,cisd}.json of n2_product_probe.py."""
import glob
import json
import os
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

here = os.path.dirname(os.path.abspath(__file__))
outdir = os.path.join(here, os.environ.get("OUTDIR", "results_n"))
guides = {
    "rhf": dict(label=r"guide $|\psi\rangle$", color="#1f77b4", marker="o"),
    "cisd": dict(label=r"guide $(1+T)|\psi\rangle$", color="#d95f02", marker="s"),
}

data = {g: [] for g in guides}
for path in glob.glob(os.path.join(outdir, "N*_*.json")):
    n, g = re.match(r"N(\d+)_(\w+)\.json", os.path.basename(path)).groups()
    data[g].append(json.load(open(path)))
assert any(data.values()), f"no results in {outdir}"

fig, ax = plt.subplots(figsize=(5.2, 3.8))
for g, style in guides.items():
    d = sorted(data[g], key=lambda x: x["n"])
    ax.errorbar([x["n"] for x in d], [x["pt2_error_per_monomer_mha"] for x in d],
                yerr=[x["pt2_err_per_monomer_mha"] for x in d], lw=1.6, ms=5, capsize=2.5, **style)
ax.axhline(0, color="k", lw=0.8)
ax.set_xlabel(r"$N$")
ax.set_ylabel("AFQMC/pt2CCSD error per monomer (mHa)")
ax.grid(alpha=0.3)
ax.legend(loc="best")
fig.tight_layout()
fig.savefig(os.path.join(here, "fig_n2_pt2_n.pdf"))
