"""
(H2O)17 sphere, cc-pVDZ: LNO-AFQMC/pt2CCSD convergence figure of the paper (paper/lno_conv_water17_dz.png),
the extrapolation figure of the SI (paper/supplementary/lno_ext_water17_dz.png) and the rows of the SI tables.

The fragment energies are the unfiltered running averages of results/thresh_*.log (last Frag_E_avg / Frag_E_err of
each fragment's sampling phase, before the end-of-fragment outlier-block rejection); the total error is the
quadrature sum over the fragments. Same numbers as sphere17_dz.ipynb.
"""
import os
import re

import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt

plt.rcParams.update({'font.size': 11, 'axes.labelsize': 11, 'axes.titlesize': 11,
                     'legend.fontsize': 9, 'xtick.labelsize': 10, 'ytick.labelsize': 10})

HERE = os.path.dirname(os.path.abspath(__file__))
MH = 1e3
CHEM_AC = 0.0015936

# canonical references (results/ref_cc.out, results/ref_qmc.out)
e_hf = -1292.72825765863
ref_mp2 = -3.56358020024861
ref_afqmc = -1296.502978 - e_hf
ref_afqmc_err = 6.89e-04
ref_ccsd = -3.694063862218048
norb_ref = 391

labels = ['3e-5', '1e-5', '3e-6', '1e-6', '3e-7']
thresh, size, mp2, ccsd, afqmc, err = [], [], [], [], [], []
for t in labels:
    log = open(os.path.join(HERE, 'results', f'thresh_{t}.log')).read()
    frags = re.split(r'=+ LNO-FRAGMENT \[', log)[1:]
    assert len(frags) == 17
    e, s2, m, c, las = 0.0, 0.0, 0.0, 0.0, 0
    for f in frags:
        blk = re.findall(r'\[blk\s+(\d+)/\d+\]\s+\S+\s+\S+\s+\S+\s+(\S+)\s+(\S+)', f)[-1]
        assert int(blk[0]) == int(re.search(r'Sampling blocks: (\d+)', f).group(1))
        e += float(blk[1])
        s2 += float(blk[2])**2
        m += float(re.search(r'LNO-MP2 Fragment Energy:\s+(\S+)', f).group(1))
        c += float(re.search(r'LNO-CCSD Fragment Energy:\s+(\S+)', f).group(1))
        las = max(las, int(re.search(r'LNO-LAS:.*\| (\d+)/\d+ MOs', f).group(1)))
    thresh.append(float(t)); size.append(las); mp2.append(m); ccsd.append(c); afqmc.append(e); err.append(np.sqrt(s2))
thresh, mp2, ccsd, afqmc, err = map(np.array, (thresh, mp2, ccsd, afqmc, err))
dmp2 = ref_mp2 - mp2

# weighted linear extrapolation against dMP2
A = np.column_stack([np.ones_like(dmp2), dmp2])
W = np.diag(1 / err**2)
cov = np.linalg.inv(A.T @ W @ A)
ext, slope = cov @ (A.T @ W @ afqmc)
ext_err = np.sqrt(cov[0, 0])
slope_err = np.sqrt(cov[1, 1])

print(f"{'thresh':>6} {'LCS':>4} {'E_corr':>11} {'err':>8} {'LNO-REF':>8} {'+dMP2-REF':>9}  (mHa)")
for i, t in enumerate(labels):
    print(f"{t:>6} {size[i]:>4} {afqmc[i]:>11.6f} {err[i]:>8.6f} {MH*(afqmc[i]-ref_afqmc):>8.2f} {MH*(afqmc[i]+dmp2[i]-ref_afqmc):>9.2f}")
print(f"EXT {ext:.6f} +/- {ext_err:.6f}  EXT-REF {MH*(ext-ref_afqmc):.2f} mHa, slope {slope:.3f}; REF {ref_afqmc:.6f} +/- {ref_afqmc_err:.6f}")

sigma = 1


def draw(ax, legend):
    ax.axhspan(-MH*ref_afqmc_err*sigma, MH*ref_afqmc_err*sigma, color='purple', alpha=0.4,
               label='REF AFQMC/pt2CCSD')
    ax.axhspan(MH*(ext - ref_afqmc - ext_err*sigma), MH*(ext - ref_afqmc + ext_err*sigma), color='C3', alpha=0.4,
               label='EXT-LNO-AFQMC/pt2CCSD')
    ax.axhline(MH*CHEM_AC, color='grey', ls=':', lw=1.2, label='Chemical accuracy')
    ax.axhline(-MH*CHEM_AC, color='grey', ls=':', lw=1.2)
    ax.errorbar(thresh, MH*(afqmc - ref_afqmc), MH*err*sigma, fmt='^--', capsize=4, color='C0',
                label='LNO-AFQMC/pt2CCSD')
    ax.errorbar(thresh, MH*(afqmc + dmp2 - ref_afqmc), MH*err*sigma, fmt='o--', capsize=4, color='C1',
                label=r'LNO-AFQMC/pt2CCSD+$\Delta_{\mathrm{MP2}}$')
    ax.set_xscale('log')
    ax.set_xlim(thresh.max()*1.25, thresh.min()/1.25)
    ax.set_xticks(thresh)
    ax.set_xticklabels(labels)
    ax.grid(True, alpha=0.3, which='both')
    if legend:
        ax.legend(loc='upper right')


fig, (ax, axz) = plt.subplots(2, 1, figsize=(5.0, 5.8), sharex=True, gridspec_kw={'height_ratios': [1.25, 1], 'hspace': 0.08})
draw(ax, True)
draw(axz, False)   # zoom on the chemical-accuracy window
axz.set_ylim(-2.6, 6.6)
axz.set_xlabel('LNO-threshold')
fig.supylabel('Error in $E_{\\mathrm{corr}}$ (m$E_h$)', fontsize=11, x=0.0)
ax.text(0.03, 0.22, '(a)', transform=ax.transAxes)
axz.text(0.03, 0.06, '(b)', transform=axz.transAxes)

axt = ax.twiny()
axt.set_xscale('log')
axt.set_xlim(ax.get_xlim())
axt.set_xticks(thresh)
axt.set_xticklabels([str(s) for s in size], fontsize=8)
axt.minorticks_off()
axt.set_xlabel(f'Largest LCS size (canonical: {norb_ref})')

path = os.path.join(HERE, '..', 'paper', 'lno_conv_water17_dz.png')
fig.savefig(path, dpi=200, bbox_inches='tight')
print('wrote', os.path.normpath(path))


# ------------------------------------------------ SI: extrapolation against dMP2
fig, ax = plt.subplots(figsize=(5.6, 4.2))
x = np.linspace(dmp2.min() * 1.06, -dmp2.min() * 0.06, 100)
ax.axhspan(-MH*ref_afqmc_err*sigma, MH*ref_afqmc_err*sigma, color='purple', alpha=0.4, label='REF AFQMC/pt2CCSD')
ax.axhline(MH*CHEM_AC, color='grey', ls=':', lw=1.2, label='Chemical accuracy')
ax.axhline(-MH*CHEM_AC, color='grey', ls=':', lw=1.2)
ax.plot(x, MH*(ext + slope*x - ref_afqmc), '-', color='C0', lw=1.5, label='weighted linear fit')
ax.errorbar(dmp2, MH*(afqmc - ref_afqmc), MH*err*sigma, fmt='^', capsize=5, color='C0', label='LNO-AFQMC/pt2CCSD')
ax.errorbar(0, MH*(ext - ref_afqmc), MH*ext_err*sigma, fmt='x', ms=10, mew=2, capsize=5, color='C3',
            label='EXT-LNO-AFQMC/pt2CCSD')
for i, t in enumerate(labels):
    ax.annotate(t, (dmp2[i], MH*(afqmc[i] - ref_afqmc)), textcoords='offset points', xytext=(8, -3) if i < len(labels) - 1 else (9, 3), fontsize=8.5,
                color='dimgrey')
ax.set_xlabel(r'$\Delta_{\mathrm{MP2}}$ ($E_h$)')
ax.set_ylabel('Error in $E_{\\mathrm{corr}}$ (m$E_h$)')
ax.grid(True, alpha=0.3)
ax.legend(loc='upper right', framealpha=1.0)
axi = ax.inset_axes([0.10, 0.17, 0.36, 0.38])   # the converged corner
axi.axhspan(-MH*ref_afqmc_err*sigma, MH*ref_afqmc_err*sigma, color='purple', alpha=0.4)
axi.axhline(MH*CHEM_AC, color='grey', ls=':', lw=1.2)
axi.axhline(-MH*CHEM_AC, color='grey', ls=':', lw=1.2)
axi.plot(x, MH*(ext + slope*x - ref_afqmc), '-', color='C0', lw=1.5)
axi.errorbar(dmp2, MH*(afqmc - ref_afqmc), MH*err*sigma, fmt='^', capsize=4, color='C0')
axi.errorbar(0, MH*(ext - ref_afqmc), MH*ext_err*sigma, fmt='x', ms=8, mew=2, capsize=4, color='C3')
axi.set_xlim(-0.0045, 0.0006)
axi.set_ylim(-2.2, 5.2)
axi.tick_params(labelsize=7)
axi.grid(True, alpha=0.3)
path = os.path.join(HERE, '..', 'paper', 'supplementary', 'lno_ext_water17_dz.png')
fig.savefig(path, dpi=200, bbox_inches='tight')
print('wrote', os.path.normpath(path))

# ------------------------------------------------ SI: table rows (correlation energies)
print(f'\nE_RHF = {e_hf:.6f}')
for i, t in enumerate(labels):
    m, e = t.split('e')
    print(f'${m}\\times10^{{{e}}}$ & {size[i]} & ${dmp2[i]:.5f}$ & ${mp2[i]:.6f}$ & ${ccsd[i]:.6f}$ & '
          f'${afqmc[i]:.5f}({err[i]*1e5:.0f})$ & ${afqmc[i]+dmp2[i]:.5f}({err[i]*1e5:.0f})$ & '
          f'${MH*(afqmc[i]-ref_afqmc):+.2f}$ & ${MH*(afqmc[i]+dmp2[i]-ref_afqmc):+.2f}$ \\\\')
print(f'extrapolated & & $0$ & & & ${ext:.5f}({ext_err*1e5:.0f})$ & & ${MH*(ext-ref_afqmc):+.2f}$ & \\\\')
print(f'canonical & {norb_ref} & $0$ & ${ref_mp2:.6f}$ & ${ref_ccsd:.6f}$ & ${ref_afqmc:.5f}({ref_afqmc_err*1e5:.0f})$ & & & \\\\')
print(f'fit: slope ${slope:.4f}({slope_err*1e4:.0f})$  intercept ${ext:.5f}({ext_err*1e5:.0f})$')
