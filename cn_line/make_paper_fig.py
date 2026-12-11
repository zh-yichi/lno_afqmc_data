"""
(CN)_n line (n = 6, 8, 10), 6-31G: convergence of LNO-AFQMC/pt2CCSD with the LNO threshold for the HF and the CISD guide,
the figure of the SI (revise_paper/supplementary/lno_conv_cn_line.png).

From downlowd/cn<n>/: lno_<guide>_<eta>/summary.json (totals of the reported fragment energies, error = quadrature sum of
the fragment errors) and reference.out (canonical DF-UMP2, AFQMC/pt2CCSD with the same guide). Same numbers as
cn<n>_line.ipynb, restricted to the thresholds 3e-x, to 3e-5 ... 3e-8 for the HF guide and 3e-5 ... 3e-11 for the CISD guide. Error bars and band widths are one standard deviation.
"""
import glob
import json
import os
import re

import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt

plt.rcParams.update({'font.size': 12, 'axes.labelsize': 12, 'axes.titlesize': 12,
                     'legend.fontsize': 9.5, 'xtick.labelsize': 11, 'ytick.labelsize': 11})

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, '..', 'revise_paper', 'supplementary', 'lno_conv_cn_line.png')
CHEM_AC = 0.0015936
NMOL = [6, 8, 10]
GUIDES = {'uhf': 'HF guide', 'ucisd': 'CISD guide'}
ETA_MIN = {'uhf': 3e-8, 'ucisd': 3e-11}     # tightest threshold plotted for each guide


def reference(n):
    txt = open(os.path.join(HERE, 'downlowd', f'cn{n}', 'reference.out'), errors='replace').read()
    ref = dict(e_hf=float(re.findall(r'converged SCF energy = (\S+)', txt)[-1]),
               mp2=float(re.search(r'Init E_corr\(UCCSD\) = (\S+)', txt).group(1)),
               norb=int(re.search(r'uchol ham ready: norb=\((\d+),', txt).group(1)))
    for g, e, err in re.findall(r'AFQMC/pt2CCSD \((\w+) guide\)\s+energy: (\S+) \+/- (\S+)', txt):
        ref[g] = (float(e) - ref['e_hf'], float(err))
    return ref


def sweep(n, g):
    """thresholds 3e-x of one sweep, loosest first: (label, eta, largest LIS, E_MP2, E_AFQMC, error)"""
    rows = []
    for path in glob.glob(os.path.join(HERE, 'downlowd', f'cn{n}', f'lno_{g}_3e-*', 'summary.json')):
        s = json.load(open(path))
        label = os.path.basename(os.path.dirname(path)).split('_')[-1]
        if s['lno_thresh'] < 0.99*ETA_MIN[g]:
            continue
        rows.append((label, s['lno_thresh'], max(s['lno_size']), s['e_lno_mp2'], s['e_lno_afqmc'], s['e_lno_afqmc_err']))
    rows.sort(key=lambda r: -r[1])
    return rows


fig, axes = plt.subplots(len(NMOL), 2, figsize=(8.4, 6.9), sharey='row')
for r, n in enumerate(NMOL):
    ref = reference(n)
    for c, g in enumerate(GUIDES):
        ax = axes[r, c]
        rows = sweep(n, g)
        labels = [x[0] for x in rows]
        eta, size, mp2, e, err = (np.array([x[k] for x in rows]) for k in range(1, 6))
        e_ref, err_ref = ref[g]
        dmp2 = ref['mp2'] - mp2

        ax.axhspan(-err_ref, err_ref, color='purple', alpha=0.4, label='REF AFQMC/pt2CCSD')
        ax.axhline(CHEM_AC, color='grey', ls=':', lw=1.2, label='Chemical accuracy')
        ax.axhline(-CHEM_AC, color='grey', ls=':', lw=1.2)
        ax.errorbar(eta, e - e_ref, err, fmt='^--', capsize=4, ms=7, color='C0', label='LNO-AFQMC/pt2CCSD')
        ax.errorbar(eta, e + dmp2 - e_ref, err, fmt='o--', capsize=4, ms=6, color='C1', label=r'LNO-AFQMC/pt2CCSD+$\Delta_{\mathrm{MP2}}$')

        ax.set_xscale('log')
        ax.set_xlim(eta.max()*2.0, eta.min()/2.0)
        ax.set_xticks(eta); ax.set_xticklabels(labels); ax.minorticks_off()
        if r == len(NMOL) - 1:
            ax.set_xlabel('LNO-threshold')
        if c == 0:
            ax.set_ylabel(r'Error in $E_{\mathrm{corr}}$ (Ha)')
        ax.grid(True, alpha=0.3)

        axt = ax.twiny()
        axt.set_xscale('log'); axt.set_xlim(ax.get_xlim())
        axt.set_xticks(eta); axt.set_xticklabels([str(x) for x in size], fontsize=10); axt.minorticks_off()
        axt.set_xlabel(f'({"abcdef"[2*r + c]}) (CN)$_{{{n}}}$, {GUIDES[g]}', fontsize=12)   # top axis: largest LIS size (canonical: ref["norb"])

        print(f'(CN){n} {GUIDES[g]}: REF E_corr = {e_ref:.5f} +/- {err_ref:.5f}')
        for i, lab in enumerate(labels):
            print(f'   {lab:>6} LIS {size[i]:>3}  LNO-REF = {1e3*(e[i]-e_ref):>6.2f} +/- {1e3*err[i]:.2f}   +dMP2 = {1e3*(e[i]+dmp2[i]-e_ref):>6.2f}  mHa')
# the same four entries in every panel: one legend above the figure
handles, names = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, names, loc='upper center', ncol=4, frameon=False, columnspacing=1.2, handletextpad=0.5)
fig.tight_layout(rect=(0, 0, 1, 0.96))
fig.savefig(OUT, dpi=300)
print('wrote', os.path.normpath(OUT))
