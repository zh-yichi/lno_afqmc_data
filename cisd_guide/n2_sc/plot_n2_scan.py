"""AFQMC/pt2CCSD error of one N2 vs the bond length for the two guides (fig_n2_scan_r.pdf)."""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

here = os.path.dirname(os.path.abspath(__file__))
rs = ["2.2", "2.4", "2.6", "2.8", "3.0"]
guides = {
    "rhf": dict(label=r"AFQMC/pt2CCSD, guide $|\psi\rangle$", color="#1f77b4", marker="o"),
    "cisd": dict(label=r"AFQMC/pt2CCSD, guide $(1+T)|\psi\rangle$", color="#d95f02", marker="s"),
}
data = {g: [json.load(open(os.path.join(here, "results", f"R{r}_{g}.json"))) for r in rs] for g in guides}
x = [float(r) for r in rs]

fig, ax = plt.subplots(figsize=(5.4, 4.0))
ref = data["rhf"]
ax.plot(x, [1e3 * (d["e_ccsd_corr"] - d["e_fci_corr"]) for d in ref], color="0.45", marker="^", ms=5, lw=1.2, ls="--", label="CCSD")
ax.plot(x, [1e3 * (d["e_ccsd_t_corr"] - d["e_fci_corr"]) for d in ref], color="0.45", marker="v", ms=5, lw=1.2, ls=":", label="CCSD(T)")
for g, style in guides.items():
    ax.errorbar(x, [d["pt2_error_mha"] for d in data[g]], yerr=[d["pt2_err_mha"] for d in data[g]], lw=1.6, ms=5, capsize=2.5, **style)
ax.axhline(0, color="k", lw=0.8)
ax.set_xlabel(r"$R_{\mathrm{NN}}$ (bohr)")
ax.set_ylabel("error of the correlation energy (mHa)")
ax.set_xticks(x)
ax.grid(alpha=0.3)
ax.legend(loc="upper left", fontsize=8.5)
fig.tight_layout()
fig.savefig(os.path.join(here, "fig_n2_scan_r.pdf"))
