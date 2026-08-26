import numpy as np
from matplotlib import pyplot as plt
from matplotlib.ticker import FuncFormatter, NullFormatter

HA2KCAL = 627.50961
CHEM_AC = 0.0015936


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
        if not line.startswith('#') and len(line) > 0:
            parts = line.split()
            for k, idx in cols.items():
                out[k] = np.hstack((out[k], [float(parts[idx])]))
    return out


def build(mf, ref_mp2, ref_afqmc_abs, ref_afqmc_err, data, cols, m=1):
    '''Return everything conv_panel needs for one state/basis.'''
    d = parse(data, cols)
    thresh = d['thresh']
    afqmc = mf + d['afqmc']                 # total AFQMC energy
    afqmc_err = d['err']
    mp2cr = ref_mp2 - d['mp2']              # dMP2 correction
    (a, b), (da, db) = lin_ext(mp2cr[m:], afqmc[m:], y_err=afqmc_err[m:])
    ext_afqmc, ext_afqmc_err = a, da        # ext -> total energy (dmp2 = 0)
    return dict(thresh=thresh, afqmc=afqmc, afqmc_err=afqmc_err, mp2cr=mp2cr,
                ref_afqmc=ref_afqmc_abs, ref_afqmc_err=ref_afqmc_err,
                ext_afqmc=ext_afqmc, ext_afqmc_err=ext_afqmc_err)


# ---------------- TDZ Quintet (High Spin) ----------------
tdz_hs = build(
    mf=-1727.54381146112,
    ref_mp2=-1.83772516,
    ref_afqmc_abs=-1729.45893,
    ref_afqmc_err=0.00063,
    data='''
    3e-5    -1.80166313     -1.83873355     -1.87518    0.00026
    1e-5    -1.82200553     -1.85827876     -1.89747    0.00028
    3e-6    -1.83193687     -1.86764780     -1.90870    0.00031
    1e-6    -1.83527373     -1.87059412     -1.91260    0.00037
    3e-7    -1.83688828     -1.87201476     -1.914249   0.000349
''',
    cols={'thresh': 0, 'mp2': 1, 'ccsd': 2, 'afqmc': 3, 'err': 4})

# ---------------- TDZ Singlet (Low Spin) ----------------
tdz_ls = build(
    mf=-1727.428292701467,
    ref_mp2=-1.87137723,
    ref_afqmc_abs=-1729.39602,
    ref_afqmc_err=0.00064,
    data='''
    3e-5    -1.83043577  -1.87765831   -1.92070    0.00046
    1e-5    -1.85515381  -1.90230327   -1.95184    0.00050
    3e-6    -1.86464551  -1.91132066   -1.96139    0.00048
    1e-6    -1.86869216  -1.91531318   -1.96630    0.00055
    3e-7    -1.87051517  -1.91737183   -1.96776    0.00042
''',
    cols={'thresh': 0, 'mp2': 1, 'ccsd': 2, 'afqmc': 3, 'err': 4})

# ---------------- TZ Quintet (High Spin) ----------------
tz_hs = build(
    mf=-1727.68684404324,
    ref_mp2=-2.17612417776628,
    ref_afqmc_abs=-1729.94590,
    ref_afqmc_err=0.00063,
    data='''
    3e-5    -2.12478609     -2.14767683     -2.20819  0.00032
    1e-5    -2.15717219     -2.17610159     -2.23971  0.00033
    3e-6    -2.16880616     -2.18616527     -2.25144  0.00035
    1e-6    -2.17312245     -2.18978715     -2.25501  0.00040
    3e-7    -2.17495343     -2.19133487     -2.25729  0.00045
''',
    cols={'thresh': 0, 'mp2': 1, 'ccsd': 2, 'afqmc': 3, 'err': 4})

# ---------------- TZ Singlet (Low Spin) ----------------
tz_ls = build(
    mf=-1727.57157049546,
    ref_mp2=-2.20750043894,
    ref_afqmc_abs=-1729.88043,
    ref_afqmc_err=0.00069,
    data='''
    3e-5    -2.15228375  -2.18542231   -2.25167  0.00042
    1e-5    -2.18762112  -2.21717170   -2.29084  0.00044
    3e-6    -2.19940210  -2.22758754   -2.30279  0.00051
    1e-6    -2.20409160  -2.23186074   -2.30663  0.00056
    3e-7    -2.20618251  -2.23394062   -2.30860  0.00060
''',
    cols={'thresh': 0, 'mp2': 1, 'ccsd': 2, 'afqmc': 3, 'err': 4})


# ---------------- Plot ----------------
sigma = 2


def conv_panel(ax, r, title, tag):
    thresh = r['thresh']
    ax.errorbar(thresh, r['afqmc'] - r['ref_afqmc'], r['afqmc_err'] * sigma,
                fmt='^--', capsize=5, color='C0', label='LNO-AFQMC/pt2CCSD')
    ax.errorbar(thresh, r['afqmc'] + r['mp2cr'] - r['ref_afqmc'], r['afqmc_err'] * sigma,
                fmt='o--', capsize=5, color='C0', label='LNO-AFQMC/pt2CCSD+dMP2')
    ax.axhspan(-r['ref_afqmc_err'] * sigma, r['ref_afqmc_err'] * sigma,
               color='purple', alpha=0.4, label='REF AFQMC/pt2CCSD')
    ax.axhspan(r['ext_afqmc'] - r['ref_afqmc'] - r['ext_afqmc_err'] * sigma,
               r['ext_afqmc'] - r['ref_afqmc'] + r['ext_afqmc_err'] * sigma,
               color='C3', alpha=0.4, label='EXT-LNO-AFQMC/pt2CCSD')
    ax.axhline(CHEM_AC, color='grey', ls=':', lw=1.2, label='Chemical Accuracy')
    ax.axhline(-CHEM_AC, color='grey', ls=':', lw=1.2)
    ax.set_xscale('log')
    ax.set_xticks(thresh)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, p: f'{v:.0e}'))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel('LNO-threshold')
    ax.set_ylabel('Error (Ha)')
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3, which='both')
    ax.text(-0.08, 1.02, tag, transform=ax.transAxes,
            fontsize=16, fontweight='bold', va='bottom', ha='right')


fig, axes = plt.subplots(2, 2, figsize=(16, 11))
conv_panel(axes[0, 0], tdz_hs, '[Fe(H$_2$O)$_6$]$^{2+}$ Quintet (TDZ)', '(a)')
conv_panel(axes[0, 1], tz_hs,  '[Fe(H$_2$O)$_6$]$^{2+}$ Quintet (TZ)',  '(b)')
conv_panel(axes[1, 0], tdz_ls, '[Fe(H$_2$O)$_6$]$^{2+}$ Singlet (TDZ)', '(c)')
conv_panel(axes[1, 1], tz_ls,  '[Fe(H$_2$O)$_6$]$^{2+}$ Singlet (TZ)',  '(d)')

fig.tight_layout()
fig.savefig('lno_convergence_fehydro.png', dpi=200, bbox_inches='tight')
print('saved lno_convergence_fehydro.png')
