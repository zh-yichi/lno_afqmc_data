"""
N non-interacting CN (STO-6G): AFQMC/pt2CCSD error per monomer against N with the HF and the CISD guide, the size
extensivity figure of the SI (revise_paper/supplementary/size_ext_cn.png). From results_product/N<n>_<guide>.json,
N = 1 ... 16 (the same numbers as cn_size.ipynb); error bars are one standard deviation.
"""
import glob
import json
import os
import re

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt

plt.rcParams.update({'font.size': 11, 'axes.labelsize': 11, 'axes.titlesize': 11,
                     'legend.fontsize': 9, 'xtick.labelsize': 10, 'ytick.labelsize': 10})

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, '..', 'revise_paper', 'supplementary', 'size_ext_cn.png')
NMAX = 16
GUIDES = {'uhf': dict(label='HF guide', color='#1f77b4', marker='o'),
          'ucisd': dict(label='CISD guide', color='#d95f02', marker='s')}

data = {g: [] for g in GUIDES}
for path in glob.glob(os.path.join(HERE, 'results_product', 'N*_*.json')):
    n, g = re.match(r'N(\d+)_(\w+)\.json', os.path.basename(path)).groups()
    if int(n) <= NMAX:
        data[g].append(json.load(open(path)))

fig, ax = plt.subplots(figsize=(5.2, 3.8))
for g, style in GUIDES.items():
    d = sorted(data[g], key=lambda x: x['n'])
    ax.errorbar([x['n'] for x in d], [x['pt2_error_per_monomer_mha'] for x in d],
                yerr=[x['pt2_err_per_monomer_mha'] for x in d], lw=1.6, ms=5, capsize=2.5, **style)
    for x in d:
        print(f"{g:>6} N = {x['n']:>2}  error per monomer = {x['pt2_error_per_monomer_mha']:.3f} +/- {x['pt2_err_per_monomer_mha']:.3f} mHa")
ax.axhline(0, color='k', lw=0.8)
ax.set_xticks(sorted({x['n'] for g in GUIDES for x in data[g]}))
ax.set_xlabel(r'Number of CN monomers $N$')
ax.set_ylabel(r'Error per monomer (m$E_h$)')
ax.grid(alpha=0.3)
ax.legend(loc='lower right')
fig.tight_layout()
fig.savefig(OUT, dpi=300)
print('wrote', os.path.normpath(OUT))
