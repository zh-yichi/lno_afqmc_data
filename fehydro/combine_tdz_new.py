"""Figures and tables for the spin splitting of [Fe(H2O)6]^2+ in the mixed
cc-pwCVTZ-DK(Fe)/cc-pVDZ-DK(O,H) basis ("TDZ").

Data taken verbatim from fehydro/fehydro_tdz_new.ipynb.

Produces
    paper/lno_gap_fehydro_tdz.png    singlet-quintet gap vs LNO threshold (main text)
    paper/supplementary/lno_conv_fehydro_tdz.png   per-state convergence vs LNO threshold (SI)
    paper/supplementary/lno_ext_fehydro_tdz.png    dMP2 extrapolation of each state (SI)
and prints the LaTeX rows for the SI tables.
"""
import os
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.ticker import FuncFormatter, NullFormatter

HA2KCAL = 627.50961
CHEM_AC = 0.0015936              # Ha
CHEM_AC_KCAL = CHEM_AC * HA2KCAL  # 1 kcal/mol
PAPER = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'paper')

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


def build(mf, dfmf, ref_mp2, ref_ccsd, ref_afqmc_tot, ref_afqmc_err, nao_ref, data):
    """Correlation energies throughout; totals are added where needed.

    `mf` is the canonical (non-DF) RHF/UHF energy that the reference AFQMC run used;
    `dfmf` is the density-fitted mean field the LNO runs were built on.
    """
    cols = {'thresh': 0, 'size': 1, 'mp2': 2, 'ccsd': 3, 'afqmc': 4, 'err': 5,
            'time': 6}
    d = {k: [] for k in cols}
    for line in data.splitlines():
        if not line.startswith('#') and len(line.strip()) > 0:
            parts = line.split()
            for k, idx in cols.items():
                d[k] = np.hstack((d[k], [float(parts[idx])]))
    ref_afqmc = ref_afqmc_tot - mf            # reference correlation energy
    mp2cr = ref_mp2 - d['mp2']                # dMP2 correction
    (a, b), (da, db) = lin_ext(mp2cr, d['afqmc'], y_err=d['err'])
    return dict(mf=mf, dfmf=dfmf, ref_mp2=ref_mp2, ref_ccsd=ref_ccsd,
                ref_afqmc=ref_afqmc, ref_afqmc_tot=ref_afqmc_tot,
                ref_afqmc_err=ref_afqmc_err, nao_ref=int(nao_ref),
                thresh=d['thresh'], size=d['size'].astype(int),
                mp2=d['mp2'], ccsd=d['ccsd'], afqmc=d['afqmc'],
                afqmc_err=d['err'], mp2cr=mp2cr,
                afqmc_dmp2=d['afqmc'] + mp2cr, time=d['time'],
                ext=a, ext_err=da, slope=b, slope_err=db)


# ------------------------------------------------ quintet (S = 2, high spin)
# HF   = -1727.543941840376        DF-HF = -1727.54381146112
# E(UCCSD) E_corr = -1.87275332338343   (T) correction = -0.0383567424684588
# AFQMC/pt2CCSD = -1729.457902 +/- 0.000476
hs = build(
    mf=-1727.543941840376, dfmf=-1727.54381146112,
    ref_mp2=-1.83772516, ref_ccsd=-1.87275332338343,
    ref_afqmc_tot=-1729.457902, ref_afqmc_err=0.00048, nao_ref=235,
    data='''
#  thresh  size      MP2          CCSD        AFQMC/pt2CCSD        time
   3e-5    107  -1.79647773  -1.83423352   -1.87042    0.00024    1378.39
   1e-5    141  -1.82085906  -1.85720311   -1.89653    0.00030    2322.99
   3e-6    161  -1.83154497  -1.86720977   -1.90828    0.00035    3921.01
   1e-6    179  -1.83515736  -1.87042788   -1.91108    0.00039    7001.90
''')

# ------------------------------------------------ singlet (S = 0, low spin)
# HF   = -1727.428454428201        DF-HF = -1727.428292701467
# E(UCCSD) E_corr = -1.918476764042671
# AFQMC/pt2CCSD = -1729.39731 +/- 0.00085
ls = build(
    mf=-1727.428454428201, dfmf=-1727.428292701467,
    ref_mp2=-1.87137723, ref_ccsd=-1.918476764042671,
    ref_afqmc_tot=-1729.39731, ref_afqmc_err=0.00085, nao_ref=235,
    data='''
#  thresh  size      MP2          CCSD        AFQMC/pt2CCSD        time
   3e-5    104  -1.82281112  -1.87103636   -1.91309    0.00040    2217.48
   1e-5    149  -1.85284629  -1.90025577   -1.95004    0.00043    3199.38
   3e-6    168  -1.86474923  -1.91134480   -1.96182    0.00046    4334.25
   1e-6    188  -1.86847277  -1.91517359   -1.96565    0.00059    5527.82
''')

sigma = 1
thresh = hs['thresh']
dmf_lno = ls['dfmf'] - hs['dfmf']      # mean-field part of the gap, DF (LNO runs)
dmf_ref = ls['mf'] - hs['mf']          # mean-field part of the gap, canonical

# ------------------------------------------------ spin gap, E(S=0) - E(S=2)
gap = dict(
    hf=dmf_ref * HA2KCAL,
    mp2=(ls['ref_mp2'] - hs['ref_mp2'] + dmf_ref) * HA2KCAL,
    ccsd=(ls['ref_ccsd'] - hs['ref_ccsd'] + dmf_ref) * HA2KCAL,
    ref=(ls['ref_afqmc'] - hs['ref_afqmc'] + dmf_ref) * HA2KCAL,
    ref_err=np.sqrt(ls['ref_afqmc_err']**2 + hs['ref_afqmc_err']**2) * HA2KCAL,
    lno_ccsd=(ls['ccsd'] - hs['ccsd'] + dmf_lno) * HA2KCAL,
    lno=(ls['afqmc'] - hs['afqmc'] + dmf_lno) * HA2KCAL,
    lno_dmp2=(ls['afqmc_dmp2'] - hs['afqmc_dmp2'] + dmf_lno) * HA2KCAL,
    err=np.sqrt(ls['afqmc_err']**2 + hs['afqmc_err']**2) * HA2KCAL,
    ext=(ls['ext'] - hs['ext'] + dmf_lno) * HA2KCAL,
    ext_err=np.sqrt(ls['ext_err']**2 + hs['ext_err']**2) * HA2KCAL,
)

# ------------------------------------------------ Fig: gap error (main text)
fig, ax = plt.subplots(figsize=(5.0, 4.2))
ref = gap['ref']
ax.axhspan(-gap['ref_err'] * sigma, gap['ref_err'] * sigma,
           color='purple', alpha=0.4, label='REF AFQMC/pt2CCSD')
ax.axhspan(gap['ext'] - ref - gap['ext_err'] * sigma,
           gap['ext'] - ref + gap['ext_err'] * sigma,
           color='C3', alpha=0.4, label='EXT-LNO-AFQMC/pt2CCSD')
ax.axhline(CHEM_AC_KCAL, color='grey', ls=':', lw=1.2, label='Chemical accuracy')
ax.axhline(-CHEM_AC_KCAL, color='grey', ls=':', lw=1.2)
ax.axhline(0.0, color='grey', lw=0.8, alpha=0.6)
ax.errorbar(thresh, gap['lno'] - ref, gap['err'] * sigma,
            fmt='^--', capsize=5, color='C0', label='LNO-AFQMC/pt2CCSD')
ax.errorbar(thresh, gap['lno_dmp2'] - ref, gap['err'] * sigma,
            fmt='o--', capsize=5, color='C1', label=r'LNO-AFQMC/pt2CCSD+$\Delta_{\mathrm{MP2}}$')

ax.set_xscale('log')
ax.set_xlim(thresh.max() * 1.35, thresh.min() / 1.35)   # loose -> tight
ax.set_xticks(thresh)
ax.xaxis.set_major_formatter(FuncFormatter(fmt_thresh))
ax.xaxis.set_minor_formatter(NullFormatter())
ax.set_xlabel('LNO-threshold')
ax.set_ylabel('Error in $\\Delta E_{S-Q}$ (kcal/mol)')
ax.grid(True, alpha=0.3, which='both')
ax.legend(loc='upper right', fontsize=8.5, framealpha=0.95, handlelength=1.7,
          borderpad=0.4, labelspacing=0.35)

axt = ax.twiny()
axt.set_xscale('log')
axt.set_xlim(ax.get_xlim())
axt.set_xticks(thresh)
axt.set_xticklabels([f'{a}/{b}' for a, b in zip(hs['size'], ls['size'])],
                    fontsize=8)
axt.xaxis.set_minor_formatter(NullFormatter())
axt.minorticks_off()
axt.set_xlabel('Largest LCS size (quintet/singlet)')

fig.tight_layout()
path = os.path.join(PAPER, 'lno_gap_fehydro_tdz.png')
fig.savefig(path, dpi=200, bbox_inches='tight')
plt.close(fig)
print('saved', path)


# ------------------------------------------------ Fig: per-state convergence (SI)
fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.2))
for ax, r, title, tag in (
        (axes[0], hs, '[Fe(H$_2$O)$_6$]$^{2+}$ quintet ($S=2$)', '(a)'),
        (axes[1], ls, '[Fe(H$_2$O)$_6$]$^{2+}$ singlet ($S=0$)', '(b)')):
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
                label=r'LNO-AFQMC/pt2CCSD+$\Delta_{\mathrm{MP2}}$')
    ax.set_xscale('log')
    ax.set_xlim(r['thresh'].max() * 1.35, r['thresh'].min() / 1.35)
    ax.set_xticks(r['thresh'])
    ax.xaxis.set_major_formatter(FuncFormatter(fmt_thresh))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel('LNO-threshold')
    ax.set_ylabel('Error in $E_{\\mathrm{corr}}$ (Ha)')
    ax.set_title(title)
    ax.grid(True, alpha=0.3, which='both')
    ax.legend(loc='upper right', fontsize=8.5, framealpha=0.95)
    ax.text(-0.15, 1.02, tag, transform=ax.transAxes, fontsize=14,
            fontweight='bold', va='bottom', ha='right')
    axt = ax.twiny()
    axt.set_xscale('log')
    axt.set_xlim(ax.get_xlim())
    axt.set_xticks(r['thresh'])
    axt.set_xticklabels([str(sz) for sz in r['size']], fontsize=8)
    axt.xaxis.set_minor_formatter(NullFormatter())
    axt.minorticks_off()
    axt.set_xlabel(f"Largest LCS size (canonical: {r['nao_ref']})")

fig.tight_layout()
path = os.path.join(PAPER, 'supplementary', 'lno_conv_fehydro_tdz.png')
fig.savefig(path, dpi=200, bbox_inches='tight')
plt.close(fig)
print('saved', path)


# ------------------------------------------------ Fig: extrapolation (SI)
fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.0))
for ax, r, title, tag in (
        (axes[0], hs, '[Fe(H$_2$O)$_6$]$^{2+}$ quintet ($S=2$)', '(a)'),
        (axes[1], ls, '[Fe(H$_2$O)$_6$]$^{2+}$ singlet ($S=0$)', '(b)')):
    ref = r['ref_afqmc']
    x = np.linspace(r['mp2cr'].min() * 1.06, -r['mp2cr'].min() * 0.06, 100)
    ax.axhspan(-r['ref_afqmc_err'] * sigma, r['ref_afqmc_err'] * sigma,
               color='purple', alpha=0.4, label='REF AFQMC/pt2CCSD')
    ax.axhline(CHEM_AC, color='grey', ls=':', lw=1.2, label='Chemical accuracy')
    ax.axhline(-CHEM_AC, color='grey', ls=':', lw=1.2)
    ax.plot(x, r['ext'] + r['slope'] * x - ref, '-', color='C0', lw=1.5,
            label='weighted linear fit')
    ax.errorbar(r['mp2cr'], r['afqmc'] - ref, r['afqmc_err'] * sigma,
                fmt='^', capsize=5, color='C0', label='LNO-AFQMC/pt2CCSD')
    ax.errorbar(0, r['ext'] - ref, r['ext_err'] * sigma, fmt='x', ms=10, mew=2,
                capsize=5, color='C3', label='EXT-LNO-AFQMC/pt2CCSD')
    for i in range(len(r['thresh'])):
        ax.annotate(fmt_thresh(r['thresh'][i]),
                    (r['mp2cr'][i], r['afqmc'][i] - ref),
                    textcoords='offset points', xytext=(8, -3), fontsize=8.5,
                    color='dimgrey')
    ax.set_xlabel(r'$\Delta_{\mathrm{MP2}}$ (Ha)')
    ax.set_ylabel('Error in $E_{\\mathrm{corr}}$ (Ha)')
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend(loc='lower left', fontsize=8.5, framealpha=1.0)
    ax.text(-0.15, 1.02, tag, transform=ax.transAxes, fontsize=14,
            fontweight='bold', va='bottom', ha='right')

fig.tight_layout()
path = os.path.join(PAPER, 'supplementary', 'lno_ext_fehydro_tdz.png')
fig.savefig(path, dpi=200, bbox_inches='tight')
plt.close(fig)
print('saved', path)


# ------------------------------------------------ numbers for the SI
def si_rows(r, name):
    ref = r['ref_afqmc']
    print(f'\n--- {name}: E_HF = {r["mf"]:.9f}, DF-HF = {r["dfmf"]:.9f}')
    print('xi & LCS & dMP2 & LNO-MP2 & LNO-CCSD & LNO-AFQMC & +dMP2 & err & err+dMP2'
          '   [correlation energies, mHa deviations]')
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
          f'{(r["ext"]-ref)*1e3:+.2f} &')
    print(f'    slope = {r["slope"]:.4f}({r["slope_err"]*1e4:.0f})')
    print('    qmc time (s):', ', '.join(f'{t:.0f}' for t in r['time']))


si_rows(hs, 'quintet (S=2)')
si_rows(ls, 'singlet (S=0)')

print('\n============ spin gap  dE = E(S=0) - E(S=2)  (kcal/mol) ============')
print(f'  UHF                 = {gap["hf"]:8.2f}')
print(f'  MP2                 = {gap["mp2"]:8.2f}')
print(f'  CCSD  (canonical)   = {gap["ccsd"]:8.2f}')
print(f'  AFQMC (canonical)   = {gap["ref"]:8.2f} +/- {gap["ref_err"]:.2f}')
for i, t in enumerate(thresh):
    print(f'  xi={fmt_thresh(t):>6s}  LNO-CCSD {gap["lno_ccsd"][i]:7.2f}   '
          f'LNO {gap["lno"][i]:7.2f}({gap["err"][i]:.2f}) '
          f'[{gap["lno"][i]-gap["ref"]:+5.2f}]   '
          f'+dMP2 {gap["lno_dmp2"][i]:7.2f}({gap["err"][i]:.2f}) '
          f'[{gap["lno_dmp2"][i]-gap["ref"]:+5.2f}]')
print(f'  EXT                 = {gap["ext"]:8.2f} +/- {gap["ext_err"]:.2f}  '
      f'[{gap["ext"]-gap["ref"]:+.2f}]')
print(f'  (chemical accuracy on the gap = {CHEM_AC_KCAL:.2f} kcal/mol)')
