#!/usr/bin/env python
'''
Transition-state optimisation and thermochemistry corrections on the GPU (gpu4pyscf) at
the sfX2C1e-B3LYP/cc-pVDZ-DK (Fe: cc-pwCVTZ-DK) level with density fitting, UKS.  Same
Hamiltonian as afqmc_lab/experiments/fehydro/{hs,ls}_opt_thermo_correction.py; only the
molecule and the optimiser mode differ.

    read TS guess .xyz  ->  SCF  ->  analytic Hessian at the guess  ->  geomeTRIC TS search
                        ->  analytic Hessian at the TS  ->  harmonic analysis
                        ->  RRHO + quasi-RRHO thermochemistry

The guess geometries (mol_TS_triplet.xyz, mol_TS_quintet.xyz) were optimised at another
level of theory, so they only need to be re-converged here.

Transition-state search:
  * geomeTRIC (transition=True) walks uphill along the lowest Hessian mode and downhill
    along all others, updating the Hessian with MSP between steps.  It needs a real
    starting Hessian; its default is a finite-difference one (6N gradients, ~670 here),
    so the analytic Hessian is computed first and handed over as a file.
  * PySCF's optimize(..., hessian='file:...') does not use that file: its _make_hessian
    recomputes the Hessian itself (without grid response) and overwrites it.  It is
    bypassed below so geomeTRIC reads the file as written.
  * Hessians use grid_response = True.  Without it, the DFT Hessian with cc-pwCVTZ-DK on
    Fe has three spurious ~2500i cm^-1 Fe-vs-ligand modes (the default grid cannot
    integrate the 4.3e6 Fe core exponent); the TS search would climb one of them.
  * The guess should have exactly one imaginary mode, shaped like the reaction
    coordinate; that is checked and printed before the search starts.

Requirements (as for the fehydro scripts):
  * gpu4pyscf with sfX2C1e gradients and Hessian (fork branch x2c_hessian).
  * cupy.einsum wrapped to return contiguous arrays (cuTENSOR does not load with cupy 14;
    without the wrapper the UKS hybrid Hessian is wrong).
  * qrrho.py next to this script.
  * A GPU with far more memory than the 16 GB workstation card: 112 atoms, nao ~1100.
Stability analysis is not available on the GPU and is done on a CPU copy (to_cpu()).
Its DF integrals may go out-of-core, so PySCF's TMPDIR is pointed at /resnick/scratch.

The .xyz comment line may be "mult=3 ..." (the files from the paper; CHARGE below is used)
or "<charge> <multiplicity> ..." (as written for the optimised geometry).

Usage:
    python ts_opt_thermo_correction.py [xyz] [chkfile]

    python ts_opt_thermo_correction.py ./mol_TS_triplet.xyz
    python ts_opt_thermo_correction.py ./mol_TS_quintet.xyz

Outputs, for <stem> = the .xyz name without extension:
    <stem>_mf.chk          converged SCF (restart guess)
    <stem>_guess_hess.npy  analytic Hessian at the guess (also <stem>_guess_hess.txt for geomeTRIC)
    <stem>_opt.xyz         optimised TS, "<charge> <multiplicity>" on line 2
    <stem>_opt_hess.npy    analytic Hessian at the optimised TS
'''

import atexit
import os
import re
import shutil
import sys

# PySCF scratch: node-local /tmp and /resnick/home are too small on the Resnick cluster.
SCRATCH = os.environ.get('SCRATCH') or os.environ.get('PYSCF_TMPDIR')
if not SCRATCH and os.path.isdir('/resnick/scratch/%s' % os.environ.get('USER', '')):
    SCRATCH = os.path.join('/resnick/scratch', os.environ['USER'], 'pyscf_tmp',
                           os.environ.get('SLURM_JOB_ID') or str(os.getpid()))
    atexit.register(shutil.rmtree, SCRATCH, True)   # only a directory we made up ourselves
if SCRATCH:
    os.makedirs(SCRATCH, exist_ok=True)
    os.environ['PYSCF_TMPDIR'] = os.environ['TMPDIR'] = SCRATCH

import numpy
import cupy

# cupy.einsum -> always C-contiguous; must be patched before gpu4pyscf is imported.
_einsum = cupy.einsum
def _contiguous_einsum(*args, **kwargs):
    r = _einsum(*args, **kwargs)
    return r if r.ndim == 0 or r.flags.c_contiguous else cupy.ascontiguousarray(r)
cupy.einsum = _contiguous_einsum

from pyscf import gto, dft
from pyscf.data import nist
from pyscf.geomopt import geometric_solver
from pyscf.geomopt.geometric_solver import optimize
from pyscf.hessian import thermo
try:
    from gpu4pyscf.x2c import sfx2c1e_hess  # noqa: F401
except ImportError:
    raise ImportError('This script needs gpu4pyscf with sfX2C1e gradients and Hessian '
                      '(gpu4pyscf fork, branch x2c_hessian)')
import qrrho      # quasi-RRHO entropy (qrrho.py, next to this script)

XYZFILE = './mol_TS_triplet.xyz'
CHKFILE = None                  # SCF chkfile for the initial-guess dm; None -> minao
CHARGE = 0                      # used when the .xyz comment line is "mult=N ..."
BASIS = {'default': 'cc-pvdz-dk',
         'Fe': 'cc-pwcvtz-dk' }
XC = 'b3lyp'
TEMPERATURE, PRESSURE = 298.15, 101325   # 298.15 K, 1 atm
SYM_NUMBER = 1                           # rotational symmetry number (fixed, see step 6)
QRRHO_CUTOFF = 100.                      # quasi-RRHO frequency cutoff omega_0 [cm^-1]
MAX_MEMORY = 32000                       # MB, host memory (CPU stability analysis)

args = sys.argv[1:]
if len(args) > 0: XYZFILE = args[0]
if len(args) > 1: CHKFILE = args[1]
STEM = os.path.splitext(XYZFILE)[0]

# Charge and multiplicity from the second line of the .xyz file.
with open(XYZFILE) as f:
    f.readline()
    comment = f.readline()
m = re.search(r'mult\s*=\s*(\d+)', comment)
if m:
    MULTIPLICITY = int(m.group(1))
else:
    CHARGE, MULTIPLICITY = (int(x) for x in comment.split()[:2])
SPIN = MULTIPLICITY - 1         # SPIN = nelec(alpha) - nelec(beta) = 2S

au2kcal = nist.HARTREE2J * nist.AVOGADRO / 4184.
au2cal_per_K = au2kcal * 1000.


def run_scf(mf, dm0=None):
    '''SCF, then follow internal instabilities (checked on a CPU copy) until stable.'''
    mf.kernel(dm0=dm0)
    for i in range(10):
        print(f'mf stability test {i+1}')
        mo_i, _, stable, _ = mf.to_cpu().stability(return_status=True)
        if stable:
            break
        mf.kernel(dm0=mf.make_rdm1(cupy.asarray(mo_i), mf.mo_occ))
    print('E(%s) = %.10f Eh   <S^2> = %.4f   (exact %.4f)   stable %s'
          % (XC, mf.e_tot, mf.spin_square()[0], SPIN / 2 * (SPIN / 2 + 1), stable))
    return mf


def analytic_hessian(mf):
    '''Analytic Hessian (natm, natm, 3, 3) with the DFT grid response included.'''
    hobj = mf.Hessian()
    hobj.grid_response = True
    return cupy.asnumpy(hobj.kernel())


def report_modes(mol, hess, label):
    freq_info = thermo.harmonic_analysis(mol, hess)
    thermo.dump_normal_mode(mol, freq_info)
    freq = freq_info['freq_wavenumber']
    imag = freq.imag[freq.imag > 0] if numpy.iscomplexobj(freq) else []
    print('%s: %d imaginary mode(s) %s cm^-1;  lowest real modes %s cm^-1'
          % (label, len(imag), ', '.join('%.1fi' % x for x in sorted(imag, reverse=True)),
             numpy.round(freq.real[freq.real > 0][:5], 1)))
    if len(imag) != 1:
        print('WARNING: a first-order saddle point has exactly one imaginary mode, found %d'
              % len(imag))
    return freq_info


#
# 1. Molecule.
#
mol = gto.M(
    atom = XYZFILE,
    basis = BASIS,
    charge = CHARGE,
    spin = SPIN,
    verbose = 4,
    max_memory = MAX_MEMORY,
)
print('%s: charge %d, multiplicity %d, %d atoms, nao %d'
      % (XYZFILE, CHARGE, MULTIPLICITY, mol.natm, mol.nao))

#
# 2. SCF at the guess geometry.  Built with PySCF, then moved to the GPU with .to_gpu().
#
mf = dft.UKS(mol, xc=XC).x2c().density_fit().to_gpu()
mf.conv_tol = 1e-10
mf.max_cycle = 200
mf.chkfile = STEM + '_mf.chk'
run_scf(mf, mf.from_chk(CHKFILE) if CHKFILE else None)

#
# 3. Analytic Hessian at the guess.  It must show one imaginary mode along the reaction
#    coordinate; if not, check the guess (and the SCF state) before trusting the search.
#
hess0 = analytic_hessian(mf)
numpy.save(STEM + '_guess_hess.npy', hess0)
report_modes(mol, hess0, 'TS guess')

# geomeTRIC reads a (3N, 3N) Cartesian Hessian in Eh/Bohr^2 from a text file.
HESS_TXT = os.path.abspath(STEM + '_guess_hess.txt')
natm = mol.natm
numpy.savetxt(HESS_TXT, hess0.transpose(0, 2, 1, 3).reshape(3 * natm, 3 * natm))

#
# 4. Transition-state search.
#
# Pass hessian='file:...' through to geomeTRIC untouched (see the docstring).
geometric_solver._make_hessian = lambda g_scanner, hessian_option, tmpdir: hessian_option

# Same GAU_TIGHT thresholds as the minimisations, so the TS and the minima are converged
# alike.  In TS mode geomeTRIC's default trust radius is 0.01 (max 0.03), so expect more
# cycles than for a minimum.
conv_params = {
    'convergence_energy': 1e-6,   # Eh
    'convergence_grms': 1e-5,     # Eh/Bohr
    'convergence_gmax': 1.5e-5,   # Eh/Bohr
    'convergence_drms': 4e-5,     # Angstrom
    'convergence_dmax': 6e-5,     # Angstrom
}
mol_ts = optimize(mf, maxsteps=200, transition=True, hessian='file:' + HESS_TXT,
                  **conv_params)

# Final SCF at the optimised TS.
mf.reset(mol_ts)
run_scf(mf, mf.make_rdm1())

# Save the optimised geometry (Angstrom); line 2 is "<charge> <multiplicity>" so the file
# can be fed back into this script.
OPT_XYZFILE = STEM + '_opt.xyz'
with open(OPT_XYZFILE, 'w') as f:
    f.write('%d\n' % mol_ts.natm)
    f.write('%d %d  TS, sfX2C1e-%s optimised, E = %.10f Eh\n'
            % (CHARGE, MULTIPLICITY, XC.upper(), mf.e_tot))
    for sym, (x, y, z) in zip(mol_ts.elements, mol_ts.atom_coords(unit='Angstrom')):
        f.write('%-3s %18.12f %18.12f %18.12f\n' % (sym, x, y, z))
print('optimised TS written to %s' % OPT_XYZFILE)

#
# 5. Analytic Hessian at the TS and harmonic analysis.
#
hess = analytic_hessian(mf)
numpy.save(STEM + '_opt_hess.npy', hess)
freq_info = report_modes(mf.mol, hess, 'optimised TS')

#
# 6. RRHO and quasi-RRHO thermochemistry.  The imaginary (reaction-coordinate) mode is
#    left out, as usual for a TS; thermo.thermo drops modes with non-positive real part.
#
# PySCF derives the symmetry number from exact point-group detection (1e-5 tolerance),
# which an optimised geometry never satisfies; fix it explicitly instead.
thermo.rotational_symmetry_number = lambda mol: SYM_NUMBER
thermo_info = thermo.thermo(mf, freq_info['freq_au'], TEMPERATURE, PRESSURE)
thermo.dump_thermo(mf.mol, thermo_info)
qrrho_info = qrrho.thermo_qrrho(thermo_info, freq_info['freq_au'], cutoff=QRRHO_CUTOFF)

#
# 7. Summary of every correction.
#
E0 = thermo_info['E0'][0]
ZPE = thermo_info['ZPE'][0]
U_corr = thermo_info['E_tot'][0] - E0      # ZPE + thermal energy, 0 K -> T
H_corr = thermo_info['H_tot'][0] - E0      # U_corr + kT
G_corr = thermo_info['G_tot'][0] - E0      # H_corr - T*S           (RRHO)
G_corr_q = qrrho_info['G_tot'][0] - E0     # H_corr - T*S(qRRHO)
S_tot = thermo_info['S_tot'][0]
S_tot_q = qrrho_info['S_tot'][0]

freq = freq_info['freq_wavenumber']
imag = sorted(freq.imag[freq.imag > 0], reverse=True) if numpy.iscomplexobj(freq) else []
print('')
print('=' * 72)
print('  Thermochemistry summary   sfX2C1e-%s/%s   (gpu4pyscf)' % (XC.upper(), BASIS))
print('  %s   charge %d   multiplicity %d   <S^2> %.4f'
      % (OPT_XYZFILE, CHARGE, MULTIPLICITY, mf.spin_square()[0]))
print('  imaginary modes: %d  (%s cm^-1, excluded from the thermochemistry)'
      % (len(imag), ', '.join('%.1fi' % x for x in imag)))
print('  T = %.2f K   p = %.0f Pa   symmetry number = %d'
      % (TEMPERATURE, PRESSURE, thermo_info['sym_number'][0]))
print('=' * 72)
print('                                            %14s %12s' % ('[Eh]', '[kcal/mol]'))
print('  E_elec    electronic energy         %18.8f %12s' % (E0, '--'))
print('  ZPE       zero-point energy         %18.8f %12.2f' % (ZPE, ZPE * au2kcal))
print('  dU(0->T)  thermal energy            %18.8f %12.2f'
      % (U_corr - ZPE, (U_corr - ZPE) * au2kcal))
print('  U_corr    = ZPE + dU(0->T)          %18.8f %12.2f' % (U_corr, U_corr * au2kcal))
print('  H_corr    = U_corr + kT             %18.8f %12.2f' % (H_corr, H_corr * au2kcal))
print('-' * 72)
print('  entropy-dependent terms      %20s %20s' % ('RRHO', 'qRRHO (%g cm^-1)' % QRRHO_CUTOFF))
print('                               %13s %6s %13s %6s' % ('[Eh]', '[kcal]', '[Eh]', '[kcal]'))
print('  -T*S      entropy term       %13.8f %6.2f %13.8f %6.2f'
      % (-TEMPERATURE * S_tot, -TEMPERATURE * S_tot * au2kcal,
         -TEMPERATURE * S_tot_q, -TEMPERATURE * S_tot_q * au2kcal))
print('  G_corr    = H_corr - T*S     %13.8f %6.2f %13.8f %6.2f'
      % (G_corr, G_corr * au2kcal, G_corr_q, G_corr_q * au2kcal))
print('-' * 72)
print('  E_0K = E_elec + ZPE                 %18.8f' % (E0 + ZPE))
print('  H    = E_elec + H_corr              %18.8f' % (E0 + H_corr))
print('  G    = E_elec + G_corr   (RRHO)     %18.8f' % (E0 + G_corr))
print('  G    = E_elec + G_corr   (qRRHO)    %18.8f' % (E0 + G_corr_q))
print('-' * 72)
print('  entropy [cal/(mol K)]    trans      rot      vib     elec    total')
for label, info in (('RRHO', thermo_info), ('qRRHO', qrrho_info)):
    print('    %-18s' % label + ''.join('%9.2f' % (info['S_' + k][0] * au2cal_per_K)
                                     for k in ('trans', 'rot', 'vib', 'elec', 'tot')))
print('=' * 72)
