"""Figures for molecule 5a of Holland and co-workers.

Produces
    paper/lno_ext_mol5a_total.png   dMP2 extrapolation of the total energy of both
                                    states in one panel (main text)
    paper/lno_gap_mol5a.png   quintet-triplet spin gap vs LNO threshold (SI)
    paper/lno_ext_mol5a.png   dMP2 extrapolation, one panel per state (unused)
and dumps the per-threshold table used in the SI.

Data taken from holland/mol5a/mol5a_lnoafqmc_new.ipynb.
"""
import os
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.ticker import FuncFormatter, NullFormatter, MaxNLocator

# The main-text figure is placed at 0.48\textwidth in a two-column layout, i.e.
# reduced to ~3.4in.  Size the canvas and the fonts so that the printed labels
# land near 8pt instead of the ~4pt a default 8in-wide canvas would give.
plt.rcParams.update({'font.size': 11, 'axes.labelsize': 11,
                     'axes.titlesize': 11, 'xtick.labelsize': 10,
                     'ytick.labelsize': 10, 'legend.fontsize': 8,
                     'lines.linewidth': 1.6, 'lines.markersize': 6})

HA2KCAL = 627.50961
PAPER = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                     '..', '..', 'paper')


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


def parse(data, cols):
    out = {k: [] for k in cols}
    for line in data.splitlines():
        if not line.startswith('#') and len(line.strip()) > 0:
            parts = line.split()
            for k, idx in cols.items():
                out[k] = np.hstack((out[k], [float(parts[idx])]))
    return out


def fmt_thresh(v, pos=None):
    '''1.8e-05 -> "1.8e-5", 6e-06 -> "6e-6" (%.0e would round 1.8 to 2).'''
    e = int(np.floor(np.log10(v)))
    m = v / 10.0**e
    ms = f'{m:.1f}'.rstrip('0').rstrip('.')
    return f'{ms}e{e}'


COLS = {'thresh': 0, 'size': 1, 'mp2': 2, 'ccsd': 3, 'afqmc': 4, 'err': 5}


def build(mf, dft, ref_mp2, data, m=0):
    d = parse(data, COLS)
    mp2cr = ref_mp2 - d['mp2']                      # dMP2 correction
    (a, b), (da, db) = lin_ext(mp2cr[m:], d['afqmc'][m:], y_err=d['err'][m:])
    return dict(thresh=d['thresh'], size=d['size'].astype(int),
                mf=mf, dft=dft, ref_mp2=ref_mp2,
                mp2=d['mp2'], ccsd=d['ccsd'],
                afqmc=d['afqmc'], afqmc_err=d['err'], mp2cr=mp2cr,
                ext=a, ext_err=da, slope=b, slope_err=db)


# ---------------- Triplet (S = 1, low spin) ----------------
# UKS converged SCF energy = -3673.76642998571  <S^2> = 2.3670114
# UHF SCF energy          = -3658.92379333871  <S^2> = 4.9851915
ls = build(
    mf=-3658.92379333871,
    dft=-3673.76642998571,
    ref_mp2=-7.145273841548517,
    data='''
#  thresh   size      MP2          CCSD        AFQMC/pt2CCSD
   6.0e-5    129  -6.82641661  -7.33963179   -7.62969    0.00075
   3.0e-5    170  -6.94902921  -7.44432294   -7.76627    0.00089
   1.8e-5    213  -7.00874197  -7.49459474   -7.82911    0.00096
   1.0e-5    269  -7.05573727  -7.53318434   -7.88653    0.00098
   6.0e-6    321  -7.08443993  -7.55598124   -7.91400    0.00101
''')

# ---------------- Quintet (S = 2, high spin) ----------------
# UKS converged SCF energy = -3673.77226293752  <S^2> = 6.2561843
# UHF SCF energy          = -3658.98820045523  <S^2> = 8.1551038
hs = build(
    mf=-3658.98820045523,
    dft=-3673.77226293752,
    ref_mp2=-7.09287510984460,
    data='''
#  thresh   size      MP2          CCSD        AFQMC/pt2CCSD
   6.0e-5    134  -6.77981962  -7.30698428   -7.58938    0.00085
   3.0e-5    183  -6.89928905  -7.40764819   -7.71406    0.00088
   1.8e-5    228  -6.95794074  -7.45738059   -7.77799    0.00096
   1.0e-5    296  -7.00470157  -7.49579381   -7.82806    0.00109
   6.0e-6    350  -7.03326228  -7.51831196   -7.85197    0.00102
''')

# ---------------- gaps, E(quintet) - E(triplet) ----------------
sigma = 2
DLPNO_CCSDT = -16.0          # Bhutto et al., SI p. S-62

gap = dict(
    dft=(hs['dft'] - ls['dft']) * HA2KCAL,
    hf=(hs['mf'] - ls['mf']) * HA2KCAL,
    mp2=((hs['mf'] + hs['ref_mp2']) - (ls['mf'] + ls['ref_mp2'])) * HA2KCAL,
    ccsd=((hs['mf'] + hs['ccsd']) - (ls['mf'] + ls['ccsd'])) * HA2KCAL,
    afqmc=((hs['mf'] + hs['afqmc']) - (ls['mf'] + ls['afqmc'])) * HA2KCAL,
    afqmc_dmp2=((hs['mf'] + hs['afqmc'] + hs['mp2cr'])
                - (ls['mf'] + ls['afqmc'] + ls['mp2cr'])) * HA2KCAL,
    err=np.sqrt(hs['afqmc_err']**2 + ls['afqmc_err']**2) * HA2KCAL,
    ext=((hs['mf'] + hs['ext']) - (ls['mf'] + ls['ext'])) * HA2KCAL,
    ext_err=np.sqrt(hs['ext_err']**2 + ls['ext_err']**2) * HA2KCAL,
)

# ---------------- spin gap vs LNO threshold (SI) ----------------
thresh = ls['thresh']
fig, ax = plt.subplots(figsize=(5.6, 4.4))

ax.axhspan(gap['ext'] - gap['ext_err'] * sigma,
           gap['ext'] + gap['ext_err'] * sigma,
           color='C3', alpha=0.4, label='EXT-LNO-AFQMC/pt2CCSD')
ax.axhline(0.0, color='grey', ls='-', lw=1.0)
ax.errorbar(thresh, gap['afqmc'], gap['err'] * sigma,
            fmt='^--', capsize=5, color='C0', label='LNO-AFQMC/pt2CCSD')
ax.errorbar(thresh, gap['afqmc_dmp2'], gap['err'] * sigma,
            fmt='o--', capsize=5, color='C1',
            label='LNO-AFQMC/pt2CCSD+dMP2')

ax.set_xscale('log')
ax.set_xlim(thresh.max() * 1.25, thresh.min() / 1.25)   # loose -> tight
ax.set_xticks(thresh)
ax.xaxis.set_major_formatter(FuncFormatter(fmt_thresh))
ax.xaxis.set_minor_formatter(NullFormatter())
ax.set_ylim(-19.5, 4.5)
ax.set_xlabel('LNO-threshold')
ax.set_ylabel(r'$E(S=2)-E(S=1)$ (kcal/mol)')
ax.grid(True, alpha=0.3, which='both')
# x in axes fraction, y in data coordinates
trans = ax.get_yaxis_transform()
ax.text(0.025, 2.6, '$S=1$ ground state', transform=trans, ha='left',
        va='bottom', fontsize=8, color='dimgrey')
ax.text(0.025, -2.4, '$S=2$ ground state', transform=trans, ha='left',
        va='top', fontsize=8, color='dimgrey')
ax.legend(loc='lower left', fontsize=8.5, ncol=1, framealpha=0.95,
          handlelength=1.8, borderpad=0.4, labelspacing=0.35)

axt = ax.twiny()          # secondary *x* labelling only, same y scale
axt.set_xscale('log')
axt.set_xlim(ax.get_xlim())
axt.set_xticks(thresh)
axt.set_xticklabels([f'{a}/{b}' for a, b in zip(ls['size'], hs['size'])],
                    fontsize=8)
axt.xaxis.set_minor_formatter(NullFormatter())
axt.minorticks_off()
axt.set_xlabel('Largest LAS size (triplet/quintet)')

fig.tight_layout()
out = os.path.join(PAPER, 'lno_gap_mol5a.png')
fig.savefig(out, dpi=200, bbox_inches='tight')
print('saved', out)

# ------- main text: dMP2 extrapolation of both states, total energies -------
def ext_total_fig(states, e0, out=None, zoom_x=0.0042, zoom_y=(-2.6, 5.6),
                  note=None):
    """states: (label, color, marker, r) with r from build(); the y axis is the
    total energy E_mf + E_corr relative to e0, in mEh."""
    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    axi = ax.inset_axes([0.60, 0.54, 0.37, 0.42])
    xmin = min(r['mp2cr'].min() for _, _, _, r in states)
    for a, zoomed in ((ax, False), (axi, True)):
        x = np.linspace(xmin * 1.06, -xmin * 0.04, 200)
        for label, color, marker, r in states:
            shift = (r['mf'] - e0) * 1e3
            a.plot(x, shift + (r['ext'] + r['slope'] * x) * 1e3, '-',
                   color=color, lw=1.5)
            a.errorbar(r['mp2cr'], shift + r['afqmc'] * 1e3,
                       r['afqmc_err'] * sigma * 1e3, fmt=marker, capsize=5,
                       ms=10 if marker == '*' else None,   # stars render small
                       color=color, label=f'LNO-AFQMC/pt2CCSD, {label}')
            a.errorbar(0, shift + r['ext'] * 1e3, r['ext_err'] * sigma * 1e3,
                       fmt='x', ms=10, mew=2, capsize=5 if zoomed else 0,
                       color=color, label=f'EXT-LNO-AFQMC/pt2CCSD, {label}')
            if zoomed:
                a.axhspan(shift + (r['ext'] - r['ext_err'] * sigma) * 1e3,
                          shift + (r['ext'] + r['ext_err'] * sigma) * 1e3,
                          color=color, alpha=0.18, lw=0)
        a.grid(True, alpha=0.3)
    r = states[0][3]
    for t, xx, yy in zip(r['thresh'], r['mp2cr'], r['afqmc']):
        ax.annotate(fmt_thresh(t), (xx, (r['mf'] - e0 + yy) * 1e3),
                    textcoords='offset points', xytext=(7, 3), fontsize=8.5,
                    color='dimgrey', ha='left')
    ax.set_xlabel(r'$\Delta_{\mathrm{MP2}}$ (Ha)')
    ax.set_ylabel(r'$E - E_{\mathrm{EXT}}(S=1)$ (m$E_h$)')
    ax.legend(loc='lower left', fontsize=8, framealpha=0.95, handlelength=1.6,
              borderpad=0.4, labelspacing=0.35)
    axi.set_xlim(-zoom_x, zoom_x * 0.12)
    axi.set_ylim(*zoom_y)
    axi.xaxis.set_major_locator(MaxNLocator(4))
    axi.tick_params(labelsize=7)
    axi.text(0.04, 0.05, 'zoom', transform=axi.transAxes, fontsize=8,
             color='dimgrey', va='bottom', ha='left')
    if note is not None:
        axi.text(0.96, 0.95, note, transform=axi.transAxes, fontsize=7.5,
                 va='top', ha='right')
    fig.tight_layout()
    if out is not None:
        fig.savefig(out, dpi=200, bbox_inches='tight')
        print('saved', out)
    return fig


ext_total_fig((('triplet ($S=1$)', 'C2', '^', ls),
               ('quintet ($S=2$)', 'C4', '*', hs)),
              e0=ls['mf'] + ls['ext'],
              note=(r'$E(S{=}2)-E(S{=}1)$' + '\n'
                    + f"$= {gap['ext']:+.2f}({gap['ext_err']*100:.0f})$ kcal/mol"),
              out=os.path.join(PAPER, 'lno_ext_mol5a_total.png'))

# ---------------- Fig. 2: dMP2 extrapolation (SI) ----------------
fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.0))
for ax, r, title, tag in ((axes[0], ls, 'Molecule 5a, triplet ($S=1$)', '(a)'),
                          (axes[1], hs, 'Molecule 5a, quintet ($S=2$)', '(b)')):
    x = np.linspace(r['mp2cr'].min() * 1.06, -r['mp2cr'].min() * 0.04, 100)
    ax.plot(x, r['ext'] + r['slope'] * x, '-', color='C0', lw=1.5,
            label='weighted linear fit')
    ax.errorbar(r['mp2cr'], r['afqmc'], r['afqmc_err'] * sigma,
                fmt='^', capsize=5, color='C0', label='LNO-AFQMC/pt2CCSD')
    ax.errorbar(0, r['ext'], r['ext_err'] * sigma, fmt='x', ms=10, mew=2,
                capsize=5, color='C3', label='EXT-LNO-AFQMC/pt2CCSD')
    ax.axhspan(r['ext'] - r['ext_err'] * sigma, r['ext'] + r['ext_err'] * sigma,
               color='C3', alpha=0.3)
    for t, xx, yy in zip(r['thresh'], r['mp2cr'], r['afqmc']):
        ax.annotate(fmt_thresh(t), (xx, yy), textcoords='offset points',
                    xytext=(8, -4), fontsize=8.5, color='dimgrey')
    ax.set_xlabel(r'$\Delta_{\mathrm{MP2}}$ (Ha)')
    ax.set_ylabel(r'$E_{\mathrm{corr}}$ (Ha)')
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend(loc='upper right', fontsize=9.5)
    ax.text(-0.14, 1.02, tag, transform=ax.transAxes, fontsize=14,
            fontweight='bold', va='bottom', ha='right')

fig.tight_layout()
out = os.path.join(PAPER, 'lno_ext_mol5a.png')
fig.savefig(out, dpi=200, bbox_inches='tight')
print('saved', out)

# ---------------- numbers for the SI tables ----------------
def rows(r, name):
    print(f'--- {name}: E_HF = {r["mf"]:.8f}, canonical DF-MP2 corr = '
          f'{r["ref_mp2"]:.8f}')
    print('thresh  LAS  dMP2      E(LNO-MP2)   E(LNO-CCSD)  E(LNO-AFQMC)      '
          'E(LNO-AFQMC+dMP2)')
    for i in range(len(r['thresh'])):
        print(f'{r["thresh"][i]:.1e} & {r["size"][i]:d} & '
              f'{r["mp2cr"][i]:.5f} & {r["mf"]+r["mp2"][i]:.6f} & '
              f'{r["mf"]+r["ccsd"][i]:.6f} & '
              f'{r["mf"]+r["afqmc"][i]:.6f}({r["afqmc_err"][i]*1e6:.0f}) & '
              f'{r["mf"]+r["afqmc"][i]+r["mp2cr"][i]:.6f}'
              f'({r["afqmc_err"][i]*1e6:.0f}) \\\\')
    print(f'EXT  E_corr = {r["ext"]:.6f}({r["ext_err"]*1e6:.0f})  '
          f'E_tot = {r["mf"]+r["ext"]:.6f}({r["ext_err"]*1e6:.0f})  '
          f'slope = {r["slope"]:.4f}({r["slope_err"]*1e4:.0f})')


rows(ls, 'triplet')
rows(hs, 'quintet')
print()
print(f'UKS  gap = {gap["dft"]:+.2f}')
print(f'UHF  gap = {gap["hf"]:+.2f}')
print(f'MP2  gap = {gap["mp2"]:+.2f}')
for i, t in enumerate(thresh):
    print(f'{t:.1e}  CCSD {gap["ccsd"][i]:+7.2f}   '
          f'AFQMC {gap["afqmc"][i]:+7.2f}({gap["err"][i]*100:.0f})   '
          f'+dMP2 {gap["afqmc_dmp2"][i]:+7.2f}({gap["err"][i]*100:.0f})')
print(f'EXT  gap = {gap["ext"]:+.2f}({gap["ext_err"]*100:.0f})')
