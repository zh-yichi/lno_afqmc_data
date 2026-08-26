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


# ---------------- DZ ----------------
dz_dm_hf = -461.43689919798
dz_dm_ref_mp2 = -1.57807205042797
dz_dm_ref_afqmc = -463.16764
dz_dm_ref_afqmc_err = 0.00068

dz_data = '''
    3e-5    -1.55271854  -1.63448613   -1.70590  0.00036     93     2197.68
    1e-5    -1.56841539  -1.64662553   -1.72199  0.00034    119     4387.37
    3e-6    -1.57551461  -1.65168439   -1.72871  0.00037    146     8452.52
    1e-6    -1.57718789  -1.65278609   -1.73005  0.00037    162    12351.98
    3e-7    -1.57786799  -1.65315855   -1.73047  0.00042    180    18889.22
'''
d = parse(dz_data, {'thresh': 0, 'mp2': 1, 'ccsd': 2, 'afqmc': 3, 'err': 4})
dz_thresh = d['thresh']
dz_afqmc = dz_dm_hf + d['afqmc']
dz_afqmc_err = d['err']
dz_mp2cr = dz_dm_ref_mp2 - d['mp2']

# ---------------- TZ ----------------
tz_dm_hf = -461.550950884596
tz_dm_ref_mp2 = -1.91581292006509
tz_dm_ref_afqmc = -463.62279
tz_dm_ref_afqmc_err = 0.00076

tz_data = '''
    3.00e-05    129  -1.86317574  -1.92290770  -2.02251   0.00032     243.39    3605.80
    1.00e-05    176  -1.89616386  -1.94802827  -2.05195   0.00031     673.17    7108.23
    3.00e-06    222  -1.90881721  -1.95708116  -2.06393   0.00029    1899.09   16300.79
    1.00e-06    269  -1.91315888  -1.95993517  -2.06871   0.00033    3865.94   26823.49
    3.00e-07    320  -1.91504602  -1.96102517  -2.07108   0.00033    7298.28   44445.33
'''
d = parse(tz_data, {'thresh': 0, 'las': 1, 'mp2': 2, 'ccsd': 3, 'afqmc': 4, 'err': 5})
tz_thresh = d['thresh']
tz_afqmc = tz_dm_hf + d['afqmc']
tz_afqmc_err = d['err']
tz_mp2cr = tz_dm_ref_mp2 - d['mp2']

# ---------------- Extrapolation ----------------
sigma = 2
m = 1  # skip loosest threshold in the linear fit

(a, b), (da, db) = lin_ext(dz_mp2cr[m:], dz_afqmc[m:], y_err=dz_afqmc_err[m:])
dz_fit, dz_ext_afqmc, dz_ext_afqmc_err = (a, b), a, da
(a, b), (da, db) = lin_ext(tz_mp2cr[m:], tz_afqmc[m:], y_err=tz_afqmc_err[m:])
tz_fit, tz_ext_afqmc, tz_ext_afqmc_err = (a, b), a, da


# ---------------- Plot ----------------
def ext_panel(ax, fit, afqmc, afqmc_err, mp2cr, ref_afqmc, ref_afqmc_err,
              ext_afqmc, ext_afqmc_err, title, tag):
    (a, b) = fit
    print(f'{title}: EXT AFQMC/pt2CCSD DM Energy = {ext_afqmc:.4f} +/- {ext_afqmc_err:.4f}')

    x = np.linspace(mp2cr[m:].min(), 0, 100)
    y = a + b * x

    ax.plot(x, y - ref_afqmc, '-', color='C3', label='FIT LNO-AFQMC/pt2CCSD')
    ax.errorbar(0, ext_afqmc - ref_afqmc, ext_afqmc_err * sigma,
                fmt='x--', capsize=5, color='C3', label='EXT-LNO-AFQMC/pt2CCSD')
    ax.errorbar(mp2cr[m:], afqmc[m:] - ref_afqmc, afqmc_err[m:] * sigma,
                fmt='^--', capsize=5, color='C0', label='LNO-AFQMC/pt2CCSD')
    ax.axhspan(-ref_afqmc_err * sigma, ref_afqmc_err * sigma,
               color='purple', alpha=0.4, label='REF AFQMC/pt2CCSD')
    ax.axhline(CHEM_AC, color='grey', ls=':', lw=1.2, label='Chemical Accuracy')
    ax.axhline(-CHEM_AC, color='grey', ls=':', lw=1.2)
    ax.set_xlabel(r'$\Delta_{mp2}$ (Ha)')
    ax.set_ylabel('Error (Ha)')
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3, which='both')
    ax.text(-0.08, 1.02, tag, transform=ax.transAxes,
            fontsize=16, fontweight='bold', va='bottom', ha='right')


def conv_panel(ax, thresh, afqmc, afqmc_err, mp2cr, ref_afqmc, ref_afqmc_err,
               ext_afqmc, ext_afqmc_err, title, tag):
    ax.errorbar(thresh, afqmc - ref_afqmc, afqmc_err * sigma,
                fmt='^--', capsize=5, color='C0', label='LNO-AFQMC/pt2CCSD')
    ax.errorbar(thresh, afqmc + mp2cr - ref_afqmc, afqmc_err * sigma,
                fmt='o--', capsize=5, color='C0', label='LNO-AFQMC/pt2CCSD+dMP2')
    ax.axhspan(-ref_afqmc_err * sigma, ref_afqmc_err * sigma,
               color='purple', alpha=0.4, label='REF AFQMC/pt2CCSD')
    ax.axhspan(ext_afqmc - ref_afqmc - ext_afqmc_err * sigma,
               ext_afqmc - ref_afqmc + ext_afqmc_err * sigma,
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

# (a) DZ extrapolation      (b) DZ convergence
ext_panel(axes[0, 0], dz_fit, dz_afqmc, dz_afqmc_err, dz_mp2cr,
          dz_dm_ref_afqmc, dz_dm_ref_afqmc_err, dz_ext_afqmc, dz_ext_afqmc_err,
          'Benzene Dimer PD (DZ)', '(a)')
conv_panel(axes[0, 1], dz_thresh, dz_afqmc, dz_afqmc_err, dz_mp2cr,
           dz_dm_ref_afqmc, dz_dm_ref_afqmc_err, dz_ext_afqmc, dz_ext_afqmc_err,
           'Benzene Dimer PD (DZ)', '(b)')
# (c) TZ extrapolation      (d) TZ convergence
ext_panel(axes[1, 0], tz_fit, tz_afqmc, tz_afqmc_err, tz_mp2cr,
          tz_dm_ref_afqmc, tz_dm_ref_afqmc_err, tz_ext_afqmc, tz_ext_afqmc_err,
          'Benzene Dimer PD (TZ)', '(c)')
conv_panel(axes[1, 1], tz_thresh, tz_afqmc, tz_afqmc_err, tz_mp2cr,
           tz_dm_ref_afqmc, tz_dm_ref_afqmc_err, tz_ext_afqmc, tz_ext_afqmc_err,
           'Benzene Dimer PD (TZ)', '(d)')

fig.tight_layout()
fig.savefig('lno_combined_dz_tz.png', dpi=200, bbox_inches='tight')
print('saved lno_combined_dz_tz.png')
