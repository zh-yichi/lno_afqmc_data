"""Figures and tables for the parallel-displaced benzene dimer.

Data taken verbatim from benzene2p/dz_new_iao.ipynb and benzene2p/tz_new_iao.ipynb.

Produces
    paper/lno_conv_benzene2pd_dz.png   convergence vs LNO threshold, cc-pVDZ (main text)
    paper/supplementary/lno_conv_benzene2pd_tz.png   convergence vs LNO threshold, cc-pVTZ (SI)
    paper/supplementary/lno_ext_benzene2pd.png       dMP2 extrapolation, both bases (SI)
    paper/supplementary/lno_benzene_mm_tz.png        cc-pVTZ monomer: convergence + extrapolation (SI)
    paper/supplementary/lno_de_benzene2pd_tz.png     cc-pVTZ dimerization energy, LNO monomer (SI)
and prints the LaTeX rows for the SI tables.
"""
import os
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.ticker import FuncFormatter, NullFormatter, MaxNLocator

HA2KCAL = 627.50961
CHEM_AC = 0.0015936
PAPER = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'paper')

# main-text panels are placed at 0.48\textwidth in a two-column layout (~3.4in),
# so size the canvas and fonts to land near 8pt in print
plt.rcParams.update({'font.size': 11, 'axes.labelsize': 11, 'axes.titlesize': 11,
                     'xtick.labelsize': 10, 'ytick.labelsize': 10,
                     'legend.fontsize': 8, 'lines.linewidth': 1.6,
                     'lines.markersize': 6})


def lin_ext(x, y, y_err=None):
    '''y = a + b*x'''
    A = np.column_stack([np.ones_like(x), x])
    if y_err is not None:
        W = np.diag(1 / y_err**2)
        cov = np.linalg.inv(A.T @ W @ A)
        (a, b) = cov @ (A.T @ W @ y)
        (da, db) = np.sqrt(np.diag(cov))
    else:
        (a, b), residuals, rank, s = np.linalg.lstsq(A, y, rcond=None)
        N = len(x)
        sigma2 = residuals[0] / (N - 2)
        cov = sigma2 * np.linalg.inv(A.T @ A)
        (da, db) = np.sqrt(np.diag(cov))
    return (a, b), (da, db)


def fmt_thresh(v, pos=None):
    e = int(np.floor(np.log10(v)))
    m = v / 10.0**e
    ms = f'{m:.1f}'.rstrip('0').rstrip('.')
    return f'{ms}e{e}'


def parse(data):
    cols = {'thresh': 0, 'size': 1, 'mp2': 2, 'ccsd': 3, 'afqmc': 4, 'err': 5,
            'tcc': 6, 'tqmc': 7}
    out = {k: [] for k in cols}
    for line in data.splitlines():
        if not line.startswith('#') and len(line.strip()) > 0:
            parts = line.split()
            for k, idx in cols.items():
                out[k] = np.hstack((out[k], [float(parts[idx])]))
    return out


def build(hf, ref_mp2, ref_ccsd, ref_afqmc, ref_afqmc_err, nao_ref, data):
    """All energies below are TOTAL energies in Ha."""
    d = parse(data)
    afqmc = hf + d['afqmc']
    mp2cr = ref_mp2 - d['mp2']                    # dMP2 correction
    (a, b), (da, db) = lin_ext(mp2cr, afqmc, y_err=d['err'])
    return dict(hf=hf, ref_mp2=hf + ref_mp2, ref_ccsd=hf + ref_ccsd,
                ref_mp2_corr=ref_mp2, ref_afqmc=ref_afqmc,
                ref_afqmc_err=ref_afqmc_err, nao_ref=int(nao_ref),
                thresh=d['thresh'], size=d['size'].astype(int),
                mp2=hf + d['mp2'], ccsd=hf + d['ccsd'],
                afqmc=afqmc, afqmc_err=d['err'], mp2cr=mp2cr,
                afqmc_dmp2=afqmc + mp2cr,
                tcc=d['tcc'], tqmc=d['tqmc'],
                ext=a, ext_err=da, slope=b, slope_err=db)


# ------------------------------------------------------------------ cc-pVDZ
# monomer: converged SCF energy = -230.721753826905
#          Final AFQMC/pt2CCSD energy: -231.58230 +/- 0.00036
dz_mm = dict(hf=-230.721753826905, ref_mp2=-0.78238819, ref_ccsd=-0.82229903,
             afqmc=-231.58230, afqmc_err=0.00036, nao=108)

# dimer: converged SCF energy = -461.436899197983
#        MP2  E_corr = -1.57807205042797
#        RCCSD E_corr = -1.653178229150797
#        Final AFQMC/pt2CCSD energy: -463.16764 +/- 0.00068
dz = build(
    hf=-461.43689919798,
    ref_mp2=-1.57807205042797,
    ref_ccsd=-1.653178229150797,
    ref_afqmc=-463.16764, ref_afqmc_err=0.00068, nao_ref=216,
    data='''
#  thresh    size      MP2          CCSD        AFQMC/pt2CCSD        t[cc]     t[qmc]
   1.00e-04    65  -1.52710872  -1.61482184   -1.67886    0.00047     29.35     647.98
   3.00e-05    93  -1.56301514  -1.64214202   -1.71702    0.00050     77.89     936.16
   1.00e-05   119  -1.57240267  -1.64936723   -1.72558    0.00054    183.79    1348.28
   3.00e-06   146  -1.57679317  -1.65244555   -1.72990    0.00050    431.10    2407.95
   1.00e-06   162  -1.57762826  -1.65297686   -1.73044    0.00056    652.94    3677.35
''')

# Schaefer et al., cc-pVDZ
sf = dict(mm_hf=-230.722178, mm_ccsd=-0.822141, mm_pt=-0.035811,
          mm_ct=-0.032184, mm_t=-0.036209,
          dm_hf=-461.437753, dm_ccsd=-1.652826, dm_pt=-0.073256,
          dm_ct=-0.065721, dm_t=-0.073716)

# ------------------------------------------------------------------ cc-pVTZ
# monomer: converged SCF energy = -230.779373601903
#          Final AFQMC/pt2CCSD energy: -231.80931 +/- 0.00040
tz_mm = dict(hf=-230.779373601903, ref_mp2=-0.949859627960895,
             ref_ccsd=-0.9755223304026088,
             afqmc=-231.80931, afqmc_err=0.00040, nao=258)

# dimer: SCF energy = -461.550950884596
#        MP2  E_corr = -1.91581292006509
#        RCCSD E_corr = -1.961252854081832
#        Final AFQMC/pt2CCSD energy: -463.62279 +/- 0.00076
# the 1e-4 point is listed in tz_new_iao.ipynb but is left out of the cc-pVTZ
# figures and fits in the paper (dimer and monomer)
tz = build(
    hf=-461.550950884596,
    ref_mp2=-1.91581292006509,
    ref_ccsd=-1.961252854081832,
    ref_afqmc=-463.62279, ref_afqmc_err=0.00076, nao_ref=516,
    data='''
#  thresh    size      MP2          CCSD        AFQMC/pt2CCSD        t[cc]     t[qmc]
#  1.00e-04    87  -1.80092825  -1.87426453   -1.96410    0.00053     83.87     768.04
   3.00e-05   129  -1.87611420  -1.93215785   -2.03435    0.00056    197.45    1458.19
   1.00e-05   176  -1.90108849  -1.95108423   -2.05602    0.00055    587.53    2576.68
   3.00e-06   223  -1.91104782  -1.95818401   -2.06712    0.00057   1405.15    6792.80
   1.00e-06   269  -1.91418286  -1.96033158   -2.06902    0.00058   2813.88   13208.71
#  3.00e-07   320  -1.91504602  -1.96102517   -2.07108    0.00033   7298.28   44445.33
''')

# cc-pVTZ monomer, LNO at the same thresholds as the dimer
tz_mm_lno = build(
    hf=tz_mm['hf'], ref_mp2=tz_mm['ref_mp2'], ref_ccsd=tz_mm['ref_ccsd'],
    ref_afqmc=tz_mm['afqmc'], ref_afqmc_err=tz_mm['afqmc_err'],
    nao_ref=tz_mm['nao'],
    data='''
#  thresh    size      MP2          CCSD        AFQMC/pt2CCSD        t[cc]     t[qmc]
#  1.00e-04    83  -0.89849303  -0.93586462   -0.98049    0.00032     53.77     264.52
   3.00e-05   114  -0.93414092  -0.96326889   -1.01293    0.00032     88.01     358.14
   1.00e-05   145  -0.94455360  -0.97152301   -1.02400    0.00034    131.11     481.85
   3.00e-06   178  -0.94808748  -0.97425396   -1.02759    0.00031    195.36     569.29
   1.00e-06   208  -0.94931641  -0.97515496   -1.02873    0.00032    284.15     799.83
#  3.00e-07   237  -0.94975920  -0.97545611   -1.02993    0.00028    425.92     845.26
''')

sigma = 1        # one standard deviation for error bars and bands in every figure


# ---------------------------------------------------- convergence panels
def conv_series(ax, r, legend=False, legend_fs=8, sigma=sigma):
    """Draw one convergence panel; y is the error against the canonical AFQMC."""
    ref = r['ref_afqmc']
    ax.axhspan(-r['ref_afqmc_err'] * sigma, r['ref_afqmc_err'] * sigma,
               color='purple', alpha=0.4, label='REF AFQMC/pt2CCSD')
    ax.axhspan(r['ext'] - ref - r['ext_err'] * sigma,
               r['ext'] - ref + r['ext_err'] * sigma,
               color='C3', alpha=0.4, label='EXT-LNO-AFQMC/pt2CCSD')
    ax.axhline(CHEM_AC, color='grey', ls=':', lw=1.2, label='Chemical accuracy')
    ax.axhline(-CHEM_AC, color='grey', ls=':', lw=1.2)
    ax.axhline(0.0, color='grey', lw=0.8, alpha=0.6)
    ax.errorbar(r['thresh'], r['afqmc'] - ref, r['afqmc_err'] * sigma,
                fmt='^--', capsize=5, color='C0', label='LNO-AFQMC/pt2CCSD')
    ax.errorbar(r['thresh'], r['afqmc_dmp2'] - ref, r['afqmc_err'] * sigma,
                fmt='o--', capsize=5, color='C1',
                label='LNO-AFQMC/pt2CCSD+dMP2')
    ax.set_xscale('log')
    ax.set_xlim(r['thresh'].max() * 1.35, r['thresh'].min() / 1.35)  # loose -> tight
    ax.set_xticks(r['thresh'])
    ax.xaxis.set_major_formatter(FuncFormatter(fmt_thresh))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.grid(True, alpha=0.3, which='both')
    if legend:
        ax.legend(loc='upper right', ncol=1, framealpha=0.95, handlelength=1.6,
                  borderpad=0.35, labelspacing=0.35, fontsize=legend_fs)


def size_axis(ax, thresh, sizes, label):
    axt = ax.twiny()          # secondary *x* labelling only, same y scale
    axt.set_xscale('log')
    axt.set_xlim(ax.get_xlim())
    axt.set_xticks(thresh)
    axt.set_xticklabels([str(s) for s in sizes], fontsize=8)
    axt.xaxis.set_minor_formatter(NullFormatter())
    axt.minorticks_off()
    axt.set_xlabel(label)


def conv_fig(r, out, figsize=(4.7, 5.6), zoom=0.004, legend_fs=9, sigma=sigma):
    """Full range on top, zoom on the converged region below."""
    fig, (ax, axz) = plt.subplots(2, 1, figsize=figsize, sharex=True,
                                  gridspec_kw=dict(height_ratios=[1.35, 1],
                                                   hspace=0.10))
    conv_series(ax, r, legend=True, legend_fs=legend_fs, sigma=sigma)
    conv_series(axz, r, sigma=sigma)
    axz.set_ylim(-zoom, zoom)
    axz.set_xlabel('LNO-threshold')
    ax.set_ylabel('Error (Ha), full range')
    axz.set_ylabel('Error (Ha), zoom')

    size_axis(ax, r['thresh'], r['size'],
              f"Largest LCS size (canonical: {r['nao_ref']})")

    fig.tight_layout()
    path = os.path.join(PAPER, out)
    fig.savefig(path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print('saved', path)


conv_fig(dz, 'lno_conv_benzene2pd_dz.png')
conv_fig(tz, 'supplementary/lno_conv_benzene2pd_tz.png', figsize=(7.0, 6.4), zoom=0.009,
         legend_fs=10)

# ---------------------------------------------------- extrapolation panels
def ext_series(ax, r, annotate=(), label=True):
    ref = r['ref_afqmc']
    x = np.linspace(r['mp2cr'].min() * 1.06, -r['mp2cr'].min() * 0.06, 100)
    ax.axhspan(-r['ref_afqmc_err'] * sigma, r['ref_afqmc_err'] * sigma,
               color='purple', alpha=0.4,
               label='REF AFQMC/pt2CCSD' if label else None)
    ax.axhline(CHEM_AC, color='grey', ls=':', lw=1.2,
               label='Chemical accuracy' if label else None)
    ax.axhline(-CHEM_AC, color='grey', ls=':', lw=1.2)
    ax.plot(x, r['ext'] + r['slope'] * x - ref, '-', color='C0', lw=1.5,
            label='weighted linear fit' if label else None)
    ax.errorbar(r['mp2cr'], r['afqmc'] - ref, r['afqmc_err'] * sigma,
                fmt='^', capsize=5, color='C0',
                label='LNO-AFQMC/pt2CCSD' if label else None)
    ax.errorbar(0, r['ext'] - ref, r['ext_err'] * sigma, fmt='x', ms=10, mew=2,
                capsize=5, color='C3',
                label='EXT-LNO-AFQMC/pt2CCSD' if label else None)
    for i in annotate:
        ax.annotate(fmt_thresh(r['thresh'][i]),
                    (r['mp2cr'][i], r['afqmc'][i] - ref),
                    textcoords='offset points', xytext=(8, -3), fontsize=8.5,
                    color='dimgrey')


fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.2))
for ax, r, title, tag, zx, zy, ann, annz, box in (
        (axes[0], dz, 'Benzene dimer (PD), cc-pVDZ', '(a)', 0.007, 0.004,
         (0, 1, 2), (2, 3, 4), [0.42, 0.50, 0.55, 0.45]),
        (axes[1], tz, 'Benzene dimer (PD), cc-pVTZ', '(b)', 0.008, 0.009,
         (0, 1), (2, 3), [0.50, 0.58, 0.47, 0.38])):
    ext_series(ax, r, annotate=ann)
    ax.set_xlabel(r'$\Delta_{\mathrm{MP2}}$ (Ha)')
    ax.set_ylabel('Error (Ha)')
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend(loc='lower left', fontsize=8, framealpha=1.0)
    ax.text(-0.14, 1.02, tag, transform=ax.transAxes, fontsize=14,
            fontweight='bold', va='bottom', ha='right')
    # inset: the converged corner, where the extrapolation is actually judged
    axi = ax.inset_axes(box)
    ext_series(axi, r, annotate=annz, label=False)
    axi.set_xlim(-zx, zx * 0.14)
    axi.set_ylim(-zy, zy)
    axi.tick_params(labelsize=7)
    axi.grid(True, alpha=0.3)
    axi.text(0.03, 0.05, 'zoom', transform=axi.transAxes, fontsize=8,
             color='dimgrey', va='bottom', ha='left')

fig.tight_layout()
path = os.path.join(PAPER, 'supplementary', 'lno_ext_benzene2pd.png')
fig.savefig(path, dpi=200, bbox_inches='tight')
plt.close(fig)
print('saved', path)


# ---------------------------------------------------- cc-pVTZ monomer
fig = plt.figure(figsize=(10.4, 5.4))
gs = fig.add_gridspec(2, 2, height_ratios=[1.35, 1], hspace=0.10, wspace=0.30)
ax = fig.add_subplot(gs[0, 0])
axz = fig.add_subplot(gs[1, 0], sharex=ax)
axe = fig.add_subplot(gs[:, 1])
r = tz_mm_lno
conv_series(ax, r, legend=True, legend_fs=8)
conv_series(axz, r)
ax.tick_params(labelbottom=False)
axz.set_ylim(-0.004, 0.004)
axz.set_xlabel('LNO-threshold')
ax.set_ylabel('Error (Ha), full range')
axz.set_ylabel('Error (Ha), zoom')
size_axis(ax, r['thresh'], r['size'],
          f"Largest LCS size (canonical: {r['nao_ref']})")
ext_series(axe, r, annotate=(0, 1))
axe.set_xlabel(r'$\Delta_{\mathrm{MP2}}$ (Ha)')
axe.set_ylabel('Error (Ha)')
axe.xaxis.set_major_locator(MaxNLocator(6))
axe.grid(True, alpha=0.3)
axe.legend(loc='lower left', fontsize=8, framealpha=1.0)
axi = axe.inset_axes([0.50, 0.56, 0.47, 0.40])
ext_series(axi, r, annotate=(2, 3), label=False)
axi.set_xlim(-0.0035, 0.0035 * 0.14)
axi.set_ylim(-0.004, 0.004)
axi.xaxis.set_major_locator(MaxNLocator(4))
axi.tick_params(labelsize=7)
axi.grid(True, alpha=0.3)
axi.text(0.03, 0.05, 'zoom', transform=axi.transAxes, fontsize=8,
         color='dimgrey', va='bottom', ha='left')
for a, tag in ((ax, '(a)'), (axe, '(b)')):
    a.text(-0.14, 1.04, tag, transform=a.transAxes, fontsize=14,
           fontweight='bold', va='bottom', ha='right')
path = os.path.join(PAPER, 'supplementary', 'lno_benzene_mm_tz.png')
fig.savefig(path, dpi=200, bbox_inches='tight')
plt.close(fig)
print('saved', path)


# ---------------------------------------------------- numbers for the SI
def si_rows(r, name):
    ref = r['ref_afqmc']
    print(f'\n--- {name} dimer: E_HF = {r["hf"]:.9f}, canonical orbitals = '
          f'{r["nao_ref"]}')
    print('xi & LCS & dMP2 & LNO-MP2 & LNO-CCSD & LNO-AFQMC & +dMP2 & err & err+dMP2')
    for i in range(len(r['thresh'])):
        print(f'${fmt_thresh(r["thresh"][i])}$ & {r["size"][i]} & '
              f'{r["mp2cr"][i]:.5f} & {r["mp2"][i]:.6f} & {r["ccsd"][i]:.6f} & '
              f'{r["afqmc"][i]:.5f}({r["afqmc_err"][i]*1e5:.0f}) & '
              f'{r["afqmc_dmp2"][i]:.5f}({r["afqmc_err"][i]*1e5:.0f}) & '
              f'{(r["afqmc"][i]-ref)*1e3:+.2f} & '
              f'{(r["afqmc_dmp2"][i]-ref)*1e3:+.2f} \\\\')
    print(f'canonical & {r["nao_ref"]} & 0 & {r["ref_mp2"]:.6f} & '
          f'{r["ref_ccsd"]:.6f} & {ref:.5f}({r["ref_afqmc_err"]*1e5:.0f}) & & & \\\\')
    print(f'EXT & & 0 & & & {r["ext"]:.5f}({r["ext_err"]*1e5:.0f}) & & '
          f'{(r["ext"]-ref)*1e3:+.2f} & ')
    print(f'    slope = {r["slope"]:.4f}({r["slope_err"]*1e4:.0f})   '
          f'chem.acc = {CHEM_AC*1e3:.4f} mHa')
    print('    cc time (s):', ', '.join(f'{t:.0f}' for t in r['tcc']))
    print('    qmc time(s):', ', '.join(f'{t:.0f}' for t in r['tqmc']))


si_rows(dz, 'cc-pVDZ')
si_rows(tz, 'cc-pVTZ')
si_rows(tz_mm_lno, 'cc-pVTZ MONOMER')


# ---------------------------------------------------- dimerization energies
def de(dimer, dimer_err, mm, mm_err):
    v = (dimer - 2 * mm) * HA2KCAL
    e = np.sqrt(dimer_err**2 + (2 * mm_err)**2) * HA2KCAL
    return v, e


print('\n=================== dimerization energies (kcal/mol) ===============')
print('--- cc-pVDZ, Schaefer et al.')
for lab, k in (('CCSD(T)', 'pt'), ('CCSD(cT)', 'ct'), ('CCSDT', 't')):
    dm = sf['dm_hf'] + sf['dm_ccsd'] + sf['dm_' + k]
    mm = sf['mm_hf'] + sf['mm_ccsd'] + sf['mm_' + k]
    print(f'  {lab:9s} = {(dm - 2*mm)*HA2KCAL:.2f}')

for name, r, m in (('cc-pVDZ', dz, dz_mm), ('cc-pVTZ', tz, tz_mm)):
    print(f'--- {name}, this work (monomer is canonical throughout)')
    print(f'  HF        = {(r["hf"] - 2*m["hf"])*HA2KCAL:.2f}')
    print(f'  MP2       = {(r["ref_mp2"] - 2*(m["hf"]+m["ref_mp2"]))*HA2KCAL:.2f}')
    print(f'  CCSD      = {(r["ref_ccsd"] - 2*(m["hf"]+m["ref_ccsd"]))*HA2KCAL:.2f}')
    v, e = de(r['ref_afqmc'], r['ref_afqmc_err'], m['afqmc'], m['afqmc_err'])
    print(f'  AFQMC     = {v:.2f}({e*10:.0f})   [{v:.1f}({e:.1f})]')
    for i in range(len(r['thresh'])):
        v, e = de(r['afqmc'][i], r['afqmc_err'][i], m['afqmc'], m['afqmc_err'])
        v2, e2 = de(r['afqmc_dmp2'][i], r['afqmc_err'][i], m['afqmc'],
                    m['afqmc_err'])
        print(f'  xi={fmt_thresh(r["thresh"][i]):>7s}  LNO = {v:6.2f}({e*10:.0f})'
              f'   LNO+dMP2 = {v2:6.2f}({e2*10:.0f})')
    v, e = de(r['ext'], r['ext_err'], m['afqmc'], m['afqmc_err'])
    print(f'  EXT       = {v:.2f}({e*10:.0f})   [{v:.1f}({e:.1f})]')


# ------------------------------- cc-pVTZ: LNO monomer at the same threshold
m = tz_mm_lno
assert np.allclose(m['thresh'], tz['thresh'])
de_ref, de_ref_err = de(tz['ref_afqmc'], tz['ref_afqmc_err'],
                        tz_mm['afqmc'], tz_mm['afqmc_err'])
de_lno, de_lno_err = de(tz['afqmc'], tz['afqmc_err'], m['afqmc'], m['afqmc_err'])
de_dmp2, _ = de(tz['afqmc_dmp2'], tz['afqmc_err'], m['afqmc_dmp2'], m['afqmc_err'])
de_ext, de_ext_err = de(tz['ext'], tz['ext_err'], m['ext'], m['ext_err'])

print('--- cc-pVTZ, LNO monomer at the same threshold as the dimer')
print(f'  LNO-MP2 / LNO-CCSD dimerization at each xi:')
for i in range(len(tz['thresh'])):
    print(f'  xi={fmt_thresh(tz["thresh"][i]):>7s}  LCS {tz["size"][i]}/{m["size"][i]}'
          f'  MP2 = {(tz["mp2"][i]-2*m["mp2"][i])*HA2KCAL:6.2f}'
          f'  CCSD = {(tz["ccsd"][i]-2*m["ccsd"][i])*HA2KCAL:6.2f}'
          f'  LNO = {de_lno[i]:6.2f}({de_lno_err[i]*10:.0f})'
          f'  LNO+dMP2 = {de_dmp2[i]:6.2f}({de_lno_err[i]*10:.0f})'
          f'  err = {de_lno[i]-de_ref:+.2f} / {de_dmp2[i]-de_ref:+.2f}')
print(f'  EXT       = {de_ext:.2f}({de_ext_err*10:.0f})   canonical = '
      f'{de_ref:.2f}({de_ref_err*10:.0f})')

fig, ax = plt.subplots(figsize=(7.0, 4.2))
ax.axhspan(-de_ref_err * sigma, de_ref_err * sigma, color='purple', alpha=0.4,
           label='REF AFQMC/pt2CCSD')
ax.axhspan(de_ext - de_ref - de_ext_err * sigma, de_ext - de_ref + de_ext_err * sigma,
           color='C3', alpha=0.4, label='EXT-LNO-AFQMC/pt2CCSD')
ax.axhline(CHEM_AC * HA2KCAL, color='grey', ls=':', lw=1.2, label='Chemical accuracy')
ax.axhline(-CHEM_AC * HA2KCAL, color='grey', ls=':', lw=1.2)
ax.axhline(0.0, color='grey', lw=0.8, alpha=0.6)
ax.errorbar(tz['thresh'], de_lno - de_ref, de_lno_err * sigma, fmt='^--',
            capsize=5, color='C0', label='LNO-AFQMC/pt2CCSD')
ax.errorbar(tz['thresh'], de_dmp2 - de_ref, de_lno_err * sigma, fmt='o--',
            capsize=5, color='C1', label='LNO-AFQMC/pt2CCSD+dMP2')
ax.set_xscale('log')
ax.set_xlim(tz['thresh'].max() * 1.35, tz['thresh'].min() / 1.35)
ax.set_xticks(tz['thresh'])
ax.xaxis.set_major_formatter(FuncFormatter(fmt_thresh))
ax.xaxis.set_minor_formatter(NullFormatter())
ax.grid(True, alpha=0.3, which='both')
ax.legend(loc='lower right', framealpha=0.95, handlelength=1.6, borderpad=0.35,
          labelspacing=0.35, fontsize=9)
ax.set_xlabel('LNO-threshold')
ax.set_ylabel('Error (kcal/mol)')
size_axis(ax, tz['thresh'], [f'{d}/{k}' for d, k in zip(tz['size'], m['size'])],
          'Largest LCS size, dimer/monomer (canonical: 516/258)')
path = os.path.join(PAPER, 'supplementary', 'lno_de_benzene2pd_tz.png')
fig.savefig(path, dpi=200, bbox_inches='tight')
plt.close(fig)
print('saved', path)
