#!/usr/bin/env python
'''
Geometry optimisation (minimum or transition state) and thermochemistry corrections of the
5a / TS set on the GPU (gpu4pyscf) at the sfX2C1e-B3LYP/x2c-TZVPPall level with density
fitting (def2-universal-JKFIT), UKS.  Merges mol5a_opt_thermo_correction.py (minimum, "before
and after" thermochemistry) and ts_opt_thermo_correction.py (TS search) into one script that
differs from them only in the basis set:

    minimum (default):
        read .xyz -> SCF -> analytic Hessian -> harmonic analysis + thermochemistry   (input)
                 -> geomeTRIC minimisation -> SCF -> analytic Hessian
                 -> harmonic analysis + thermochemistry                               (optimised)
    transition state (--ts):
        read .xyz -> SCF -> analytic Hessian (must have exactly one imaginary mode)
                 -> geomeTRIC TS search started from that Hessian -> SCF -> analytic Hessian
                 -> harmonic analysis + thermochemistry
    single point (--sp):
        read .xyz -> SCF only (to test the SCF / GPU memory before committing to Hessians)

Basis set.  x2c-TZVPPall (Pollak & Weigend, JCTC 2017, 13, 3696) is the all-electron,
X2C-adapted member of the Karlsruhe family of def2-TZVPP; x2c-TZVPall is the analogue of
def2-TZVP, the basis of Bhutto et al. (B3LYP/def2-TZVP).  Both are loaded by PySCF from the
Basis Set Exchange.  For 5a (112 atoms) nao = 2439 (TZVPPall) / 1901 (TZVPall) against 1088
for cc-pVDZ-DK(Fe: cc-pwCVTZ-DK); switch with BASIS below.  Density fitting uses Weigend's
def2-universal-JKFIT (naux = 5055 for 5a); PySCF has no JKFIT basis matched to the x2c sets
and would otherwise generate even-tempered Gaussians.

Nuclear model.  The x2c basis sets were optimised with a Gaussian finite-nucleus model, but
the point-nucleus model (PySCF default) is used here on purpose: the gpu4pyscf sfX2C1e code
builds V from point charges (gpu4pyscf/x2c/sfx2c1e.py), its gradient and Hessian use point
rinv operators (sfx2c1e_grad.py, sfx2c1e_hess.py), and gpu4pyscf.scf.hf.get_hcore asserts
`not mol.nucmod`, so nucmod='G' would be ignored or applied inconsistently (W via CPU
integrals honours it, V does not).  The finite-nucleus effect on the Fe total energy is a
few mEh and cancels between spin states and along the reaction path to well below 0.01
kcal/mol (first-order estimate with the cc-pVDZ-DK densities of 5a).  Do NOT set
mol.nucmod unless the gpu4pyscf X2C code has been patched.

Hessians use grid_response = True as before.  The steepest Fe exponent of x2c-TZVPPall is
5.7e5 (cc-pwCVTZ-DK: 4.3e6), so the spurious ~2500i cm^-1 Fe-vs-ligand modes seen with the
default grid are expected to be weaker, but the imaginary modes are still reported and
should be inspected.

Requirements: as for the two parent scripts (gpu4pyscf fork with sfX2C1e gradients and
Hessian, branch x2c_hessian; the cupy.einsum wrapper below; qrrho.py next to this script;
a large-memory GPU -- the DF tensor and the Hessian are ~5x larger than with 1088 AOs).
Stability analysis is done on a CPU copy; PySCF's TMPDIR is pointed at /resnick/scratch.

The .xyz comment line may be "mult=N ..." (the files from the paper; CHARGE below is used)
or "<charge> <multiplicity> ..." (as written by this script for the optimised geometry).
An SCF chkfile from another basis (e.g. the cc-pVDZ-DK runs) can be given as the initial
guess; PySCF projects the density onto the new basis.

Usage:
    python x2c_opt_thermo_correction.py <xyz> [chkfile] [--ts] [--sp]

    python x2c_opt_thermo_correction.py ./mol_5a_triplet.xyz  ../chkfiles/mol5a_triplet_uks.chk
    python x2c_opt_thermo_correction.py ./mol_5a_quintet.xyz  ../chkfiles/mol5a_quintet_uks.chk
    python x2c_opt_thermo_correction.py ./mol_TS_triplet.xyz  ../chkfiles/molts_triplet_uks.chk --ts
    python x2c_opt_thermo_correction.py ./mol_TS_quintet.xyz  ../chkfiles/molts_quintet_uks.chk --ts

Outputs, for <stem> = the .xyz name without extension:
    <stem>_mf.chk            converged SCF (restart guess)
    <stem>_guess_hess.npy    analytic Hessian at the input geometry  (+ _guess_hess.txt for --ts)
    <stem>_opt.xyz           optimised geometry, "<charge> <multiplicity>" on line 2
    <stem>_opt_hess.npy      analytic Hessian at the optimised geometry
    <stem>_thermo.txt        thermochemistry summaries (and, for a minimum, input vs optimised)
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

# ----------------------------------------------------------------------------- settings
XYZFILE = './mol_5a_triplet.xyz'
CHKFILE = None                  # SCF chkfile for the initial-guess dm; None -> minao
CHARGE = 0                      # used when the .xyz comment line is "mult=N ..."
BASIS = 'x2c-tzvppall'          # or 'x2c-tzvpall' (analogue of Bhutto's def2-TZVP)
AUXBASIS = 'def2-universal-jkfit'
XC = 'b3lyp'
TEMPERATURE, PRESSURE = 298.15, 101325   # 298.15 K, 1 atm
SYM_NUMBER = 1                           # rotational symmetry number (fixed, see thermo())
QRRHO_CUTOFF = 100.                      # quasi-RRHO frequency cutoff omega_0 [cm^-1]
MAX_MEMORY = 64000                       # MB, host memory (CPU stability analysis)

TS_MODE = '--ts' in sys.argv
SP_MODE = '--sp' in sys.argv
args = [a for a in sys.argv[1:] if not a.startswith('--')]
if len(args) > 0: XYZFILE = args[0]
if len(args) > 1: CHKFILE = args[1]
STEM = os.path.splitext(XYZFILE)[0]
KIND = 'TS' if TS_MODE else 'minimum'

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

# PySCF derives the symmetry number from exact point-group detection (1e-5 tolerance),
# which these geometries never satisfy; fix it explicitly instead.
thermo.rotational_symmetry_number = lambda mol: SYM_NUMBER

# geomeTRIC's GAU_TIGHT thresholds for minima and TS alike.
CONV_PARAMS = {
    'convergence_energy': 1e-6,   # Eh
    'convergence_grms': 1e-5,     # Eh/Bohr
    'convergence_gmax': 1.5e-5,   # Eh/Bohr
    'convergence_drms': 4e-5,     # Angstrom
    'convergence_dmax': 6e-5,     # Angstrom
}


# ----------------------------------------------------------------------------- helpers
def run_scf(mf, dm0=None):
    '''SCF, then follow internal instabilities (checked on a CPU copy) until stable.'''
    mf.kernel(dm0=dm0)
    stable = None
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


def report_modes(mol, hess, label, expect_imag=0):
    freq_info = thermo.harmonic_analysis(mol, hess)
    thermo.dump_normal_mode(mol, freq_info)
    freq = freq_info['freq_wavenumber']
    imag = sorted(freq.imag[freq.imag > 0], reverse=True) if numpy.iscomplexobj(freq) else []
    print('%s: %d imaginary mode(s) %s cm^-1;  lowest real modes %s cm^-1'
          % (label, len(imag), ', '.join('%.1fi' % x for x in imag),
             numpy.round(freq.real[freq.real > 0][:5], 1)))
    if expect_imag is not None and len(imag) != expect_imag:
        print('WARNING: %s expected %d imaginary mode(s), found %d'
              % (label, expect_imag, len(imag)))
    return freq_info, imag


def thermochemistry(mf, freq_info):
    '''RRHO and quasi-RRHO corrections at T, p; returns the quantities of the summary.
    Imaginary modes are left out (thermo.thermo drops modes with non-positive real part).'''
    thermo_info = thermo.thermo(mf, freq_info['freq_au'], TEMPERATURE, PRESSURE)
    thermo.dump_thermo(mf.mol, thermo_info)
    qrrho_info = qrrho.thermo_qrrho(thermo_info, freq_info['freq_au'], cutoff=QRRHO_CUTOFF)
    E0 = thermo_info['E0'][0]
    return dict(
        E0=E0,
        ZPE=thermo_info['ZPE'][0],
        U_corr=thermo_info['E_tot'][0] - E0,      # ZPE + thermal energy, 0 K -> T
        H_corr=thermo_info['H_tot'][0] - E0,      # U_corr + kT
        G_corr=thermo_info['G_tot'][0] - E0,      # H_corr - T*S           (RRHO)
        G_corr_q=qrrho_info['G_tot'][0] - E0,     # H_corr - T*S(qRRHO)
        S_tot=thermo_info['S_tot'][0],
        S_tot_q=qrrho_info['S_tot'][0],
        S_parts={lab: [info['S_' + k][0] * au2cal_per_K for k in ('trans', 'rot', 'vib', 'elec', 'tot')]
                 for lab, info in (('RRHO', thermo_info), ('qRRHO', qrrho_info))},
        s2=mf.spin_square()[0],
        sym_number=thermo_info['sym_number'][0],
    )


def summary(label, geom_file, r, imag):
    '''The thermochemistry summary of the parent scripts, as a list of lines.'''
    L = []
    L.append('=' * 72)
    L.append('  Thermochemistry summary   sfX2C1e-%s/%s (DF: %s)   (gpu4pyscf)'
             % (XC.upper(), BASIS, AUXBASIS))
    L.append('  %s: %s   charge %d   multiplicity %d   <S^2> %.4f'
             % (label, geom_file, CHARGE, MULTIPLICITY, r['s2']))
    L.append('  imaginary modes: %d  (%s cm^-1, excluded from the thermochemistry)'
             % (len(imag), ', '.join('%.1fi' % x for x in imag)))
    L.append('  T = %.2f K   p = %.0f Pa   symmetry number = %d'
             % (TEMPERATURE, PRESSURE, r['sym_number']))
    L.append('=' * 72)
    L.append('                                            %14s %12s' % ('[Eh]', '[kcal/mol]'))
    L.append('  E_elec    electronic energy         %18.8f %12s' % (r['E0'], '--'))
    L.append('  ZPE       zero-point energy         %18.8f %12.2f' % (r['ZPE'], r['ZPE'] * au2kcal))
    L.append('  dU(0->T)  thermal energy            %18.8f %12.2f'
             % (r['U_corr'] - r['ZPE'], (r['U_corr'] - r['ZPE']) * au2kcal))
    L.append('  U_corr    = ZPE + dU(0->T)          %18.8f %12.2f' % (r['U_corr'], r['U_corr'] * au2kcal))
    L.append('  H_corr    = U_corr + kT             %18.8f %12.2f' % (r['H_corr'], r['H_corr'] * au2kcal))
    L.append('-' * 72)
    L.append('  entropy-dependent terms      %20s %20s' % ('RRHO', 'qRRHO (%g cm^-1)' % QRRHO_CUTOFF))
    L.append('                               %13s %6s %13s %6s' % ('[Eh]', '[kcal]', '[Eh]', '[kcal]'))
    L.append('  -T*S      entropy term       %13.8f %6.2f %13.8f %6.2f'
             % (-TEMPERATURE * r['S_tot'], -TEMPERATURE * r['S_tot'] * au2kcal,
                -TEMPERATURE * r['S_tot_q'], -TEMPERATURE * r['S_tot_q'] * au2kcal))
    L.append('  G_corr    = H_corr - T*S     %13.8f %6.2f %13.8f %6.2f'
             % (r['G_corr'], r['G_corr'] * au2kcal, r['G_corr_q'], r['G_corr_q'] * au2kcal))
    L.append('-' * 72)
    L.append('  E_0K = E_elec + ZPE                 %18.8f' % (r['E0'] + r['ZPE']))
    L.append('  H    = E_elec + H_corr              %18.8f' % (r['E0'] + r['H_corr']))
    L.append('  G    = E_elec + G_corr   (RRHO)     %18.8f' % (r['E0'] + r['G_corr']))
    L.append('  G    = E_elec + G_corr   (qRRHO)    %18.8f' % (r['E0'] + r['G_corr_q']))
    L.append('-' * 72)
    L.append('  entropy [cal/(mol K)]    trans      rot      vib     elec    total')
    for lab, parts in r['S_parts'].items():
        L.append('    %-18s' % lab + ''.join('%9.2f' % x for x in parts))
    L.append('=' * 72)
    return L


def write_xyz(fname, mol_opt, e_tot):
    '''Geometry in Angstrom; line 2 is "<charge> <multiplicity>" so the file can be fed back.'''
    with open(fname, 'w') as f:
        f.write('%d\n' % mol_opt.natm)
        f.write('%d %d  %s, sfX2C1e-%s/%s optimised, E = %.10f Eh\n'
                % (CHARGE, MULTIPLICITY, KIND, XC.upper(), BASIS, e_tot))
        for sym, (x, y, z) in zip(mol_opt.elements, mol_opt.atom_coords(unit='Angstrom')):
            f.write('%-3s %18.12f %18.12f %18.12f\n' % (sym, x, y, z))
    print('optimised %s written to %s' % (KIND, fname))


# ----------------------------------------------------------------------------- 1. molecule
mol = gto.M(
    atom = XYZFILE,
    basis = BASIS,
    charge = CHARGE,
    spin = SPIN,
    verbose = 4,
    max_memory = MAX_MEMORY,
)
assert not mol.nucmod, 'point nuclei only with the gpu4pyscf X2C code (see docstring)'
print('%s: charge %d, multiplicity %d, %d atoms, nao %d (%s), %s'
      % (XYZFILE, CHARGE, MULTIPLICITY, mol.natm, mol.nao, BASIS, KIND))

# ----------------------------------------------------------------------------- 2. SCF
# Built with PySCF, then moved to the GPU with .to_gpu().  A chkfile in another basis is
# projected onto this one by PySCF's init_guess_by_chkfile.
mf = dft.UKS(mol, xc=XC).x2c().density_fit(auxbasis=AUXBASIS).to_gpu()
mf.conv_tol = 1e-10
mf.max_cycle = 200
mf.chkfile = STEM + '_mf.chk'
run_scf(mf, mf.from_chk(CHKFILE) if CHKFILE else None)
if SP_MODE:
    print('single point only (--sp); done')
    sys.exit(0)

# ----------------------------------------------------------------------------- 3. Hessian at the input geometry
hess0 = analytic_hessian(mf)
numpy.save(STEM + '_guess_hess.npy', hess0)
if TS_MODE:
    # The guess must show one imaginary mode along the reaction coordinate; if not, check
    # the guess (and the SCF state) before trusting the search.
    freq0, imag0 = report_modes(mol, hess0, 'TS guess', expect_imag=1)
    # geomeTRIC reads a (3N, 3N) Cartesian Hessian in Eh/Bohr^2 from a text file.  PySCF's
    # optimize(..., hessian='file:...') would recompute and overwrite it (without grid
    # response); bypass its _make_hessian so geomeTRIC reads the file as written.
    HESS_TXT = os.path.abspath(STEM + '_guess_hess.txt')
    natm = mol.natm
    numpy.savetxt(HESS_TXT, hess0.transpose(0, 2, 1, 3).reshape(3 * natm, 3 * natm))
    geometric_solver._make_hessian = lambda g_scanner, hessian_option, tmpdir: hessian_option
    res0 = None
else:
    freq0, imag0 = report_modes(mol, hess0, 'input geometry', expect_imag=None)
    if imag0:
        print('NOTE: the input geometry is not a minimum at this level (%d imaginary mode(s)); '
              'they are left out of the thermochemistry below' % len(imag0))
    res0 = thermochemistry(mf, freq0)
    print('\n'.join(summary('input geometry', XYZFILE, res0, imag0)))

# ----------------------------------------------------------------------------- 4. optimisation
if TS_MODE:
    # geomeTRIC (transition=True) walks uphill along the lowest Hessian mode and downhill
    # along all others, updating the Hessian with MSP between steps; default trust radius
    # 0.01 (max 0.03), so expect more cycles than for a minimum.
    mol_eq = optimize(mf, maxsteps=200, transition=True, hessian='file:' + HESS_TXT,
                      **CONV_PARAMS)
else:
    mol_eq = optimize(mf, maxsteps=200, **CONV_PARAMS)

# Final SCF at the optimised geometry.
mf.reset(mol_eq)
run_scf(mf, mf.make_rdm1())

OPT_XYZFILE = STEM + '_opt.xyz'
write_xyz(OPT_XYZFILE, mol_eq, mf.e_tot)
rmsd = numpy.sqrt(numpy.mean(numpy.sum((mol_eq.atom_coords(unit='Angstrom')
                                        - mol.atom_coords(unit='Angstrom'))**2, axis=1)))
print('RMS atomic displacement input -> optimised: %.4f Angstrom (no alignment)' % rmsd)

# ----------------------------------------------------------------------------- 5. Hessian and thermochemistry at the optimised geometry
hess = analytic_hessian(mf)
numpy.save(STEM + '_opt_hess.npy', hess)
freq1, imag1 = report_modes(mf.mol, hess, 'optimised %s' % KIND, expect_imag=1 if TS_MODE else 0)
res1 = thermochemistry(mf, freq1)
print('\n'.join(summary('optimised %s' % KIND, OPT_XYZFILE, res1, imag1)))

# ----------------------------------------------------------------------------- 6. output file
lines = []
if res0 is not None:
    lines += summary('input geometry', XYZFILE, res0, imag0) + ['']
lines += summary('optimised %s' % KIND, OPT_XYZFILE, res1, imag1) + ['']
if res0 is not None:
    cmp = []
    cmp.append('=' * 72)
    cmp.append('  Thermal corrections of %s: input geometry vs. optimised minimum' % XYZFILE)
    cmp.append('  (kcal/mol; corrections are relative to E_elec of the same geometry)')
    cmp.append('=' * 72)
    cmp.append('  %-30s %12s %12s %12s' % ('', 'input', 'optimised', 'difference'))
    for key, lab in (('ZPE', 'ZPE'), ('U_corr', 'U_corr'), ('H_corr', 'H_corr'),
                     ('G_corr', 'G_corr (RRHO)'), ('G_corr_q', 'G_corr (qRRHO)')):
        a, b = res0[key] * au2kcal, res1[key] * au2kcal
        cmp.append('  %-30s %12.2f %12.2f %12.2f' % (lab, a, b, b - a))
    for key, lab in (('S_tot', 'S (RRHO)'), ('S_tot_q', 'S (qRRHO)')):
        a, b = res0[key] * au2cal_per_K, res1[key] * au2cal_per_K
        cmp.append('  %-30s %12.2f %12.2f %12.2f   [cal/(mol K)]' % (lab, a, b, b - a))
    cmp.append('-' * 72)
    cmp.append('  %-30s %18.8f %18.8f %12.2f' % ('E_elec [Eh], diff in kcal/mol', res0['E0'], res1['E0'],
                                                 (res1['E0'] - res0['E0']) * au2kcal))
    cmp.append('  imaginary modes: input %d (%s), optimised %d (%s)'
               % (len(imag0), ', '.join('%.1fi' % x for x in imag0),
                  len(imag1), ', '.join('%.1fi' % x for x in imag1)))
    cmp.append('  RMS displacement input -> optimised: %.4f Angstrom' % rmsd)
    cmp.append('=' * 72)
    print('\n' + '\n'.join(cmp))
    lines += cmp + ['']
with open(STEM + '_thermo.txt', 'w') as f:
    f.write('\n'.join(lines))
print('summaries written to %s' % (STEM + '_thermo.txt'))
