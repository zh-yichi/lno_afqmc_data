#!/usr/bin/env python
'''
Thermochemistry corrections of molecule 5a (a minimum) on the GPU (gpu4pyscf) at the
sfX2C1e-B3LYP/cc-pVDZ-DK (Fe: cc-pwCVTZ-DK) level with density fitting, UKS, both at the
geometry read from the .xyz file and after re-optimising it at this level.  Companion of
ts_opt_thermo_correction.py (same Hamiltonian, thresholds and output format; a minimisation
instead of a transition-state search, and the thermochemistry is evaluated twice):

    read 5a .xyz  ->  SCF  ->  analytic Hessian  ->  harmonic analysis + thermochemistry   (guess)
                  ->  geomeTRIC minimisation  ->  SCF  ->  analytic Hessian
                  ->  harmonic analysis + thermochemistry                                  (optimised)

The input geometries (mol_5a_triplet.xyz, mol_5a_quintet.xyz) were optimised at another level
of theory (B3LYP/def2-TZVP of Bhutto et al.), so at this level they are not stationary: the
"guess" Hessian will in general show a few small imaginary modes and the corrections at that
geometry are those of a non-stationary point (thermo.thermo drops modes with non-positive real
part, so the imaginary ones are simply left out).  They are printed next to the corrections at
the re-optimised minimum, which is what the comparison asks for.

Hessians use grid_response = True for the same reason as in the TS script (spurious ~2500i
cm^-1 Fe-vs-ligand modes with the default grid and cc-pwCVTZ-DK on Fe).

Requirements: as for ts_opt_thermo_correction.py (gpu4pyscf fork with sfX2C1e gradients and
Hessian, the cupy.einsum wrapper below, qrrho.py next to this script, a large-memory GPU).
Stability analysis is done on a CPU copy; PySCF's TMPDIR is pointed at /resnick/scratch.

The .xyz comment line may be "mult=3 ..." (the files from the paper; CHARGE below is used)
or "<charge> <multiplicity> ..." (as written for the optimised geometry).

Usage:
    python mol5a_opt_thermo_correction.py [xyz] [chkfile]

    python mol5a_opt_thermo_correction.py ./mol_5a_triplet.xyz
    python mol5a_opt_thermo_correction.py ./mol_5a_quintet.xyz

Outputs, for <stem> = the .xyz name without extension:
    <stem>_mf.chk            converged SCF (restart guess)
    <stem>_guess_hess.npy    analytic Hessian at the input geometry
    <stem>_opt.xyz           optimised minimum, "<charge> <multiplicity>" on line 2
    <stem>_opt_hess.npy      analytic Hessian at the optimised minimum
    <stem>_thermo.txt        the two thermochemistry summaries and their differences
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
from pyscf.geomopt.geometric_solver import optimize
from pyscf.hessian import thermo
try:
    from gpu4pyscf.x2c import sfx2c1e_hess  # noqa: F401
except ImportError:
    raise ImportError('This script needs gpu4pyscf with sfX2C1e gradients and Hessian '
                      '(gpu4pyscf fork, branch x2c_hessian)')
import qrrho      # quasi-RRHO entropy (qrrho.py, next to this script)

XYZFILE = './mol_5a_triplet.xyz'
CHKFILE = None                  # SCF chkfile for the initial-guess dm; None -> minao
CHARGE = 0                      # used when the .xyz comment line is "mult=N ..."
BASIS = {'default': 'cc-pvdz-dk',
         'Fe': 'cc-pwcvtz-dk' }
XC = 'b3lyp'
TEMPERATURE, PRESSURE = 298.15, 101325   # 298.15 K, 1 atm
SYM_NUMBER = 1                           # rotational symmetry number (fixed, see thermo())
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

# PySCF derives the symmetry number from exact point-group detection (1e-5 tolerance),
# which these geometries never satisfy; fix it explicitly instead.
thermo.rotational_symmetry_number = lambda mol: SYM_NUMBER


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
    return freq_info, sorted(imag, reverse=True)


def thermochemistry(mf, freq_info):
    '''RRHO and quasi-RRHO corrections at T, p; returns the quantities of the summary.'''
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
    '''The thermochemistry summary of ts_opt_thermo_correction.py, as a list of lines.'''
    L = []
    L.append('=' * 72)
    L.append('  Thermochemistry summary   sfX2C1e-%s/%s   (gpu4pyscf)' % (XC.upper(), BASIS))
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
# 2. SCF at the input geometry.  Built with PySCF, then moved to the GPU with .to_gpu().
#
mf = dft.UKS(mol, xc=XC).x2c().density_fit().to_gpu()
mf.conv_tol = 1e-10
mf.max_cycle = 200
mf.chkfile = STEM + '_mf.chk'
run_scf(mf, mf.from_chk(CHKFILE) if CHKFILE else None)

#
# 3. Hessian and thermochemistry at the input geometry ("before" the optimisation).
#
hess0 = analytic_hessian(mf)
numpy.save(STEM + '_guess_hess.npy', hess0)
freq0, imag0 = report_modes(mol, hess0, 'input geometry')
if imag0:
    print('NOTE: the input geometry is not a minimum at this level (%d imaginary mode(s)); '
          'they are left out of the thermochemistry below' % len(imag0))
res0 = thermochemistry(mf, freq0)
print('\n'.join(summary('input geometry', XYZFILE, res0, imag0)))

#
# 4. Geometry optimisation (minimum).  geomeTRIC's GAU_TIGHT thresholds, as for the TS
#    and the Fe(H2O)6 minima, so that reactant and transition state are converged alike.
#
conv_params = {
    'convergence_energy': 1e-6,   # Eh
    'convergence_grms': 1e-5,     # Eh/Bohr
    'convergence_gmax': 1.5e-5,   # Eh/Bohr
    'convergence_drms': 4e-5,     # Angstrom
    'convergence_dmax': 6e-5,     # Angstrom
}
mol_eq = optimize(mf, maxsteps=200, **conv_params)

# Final SCF at the optimised geometry.
mf.reset(mol_eq)
run_scf(mf, mf.make_rdm1())

# Save the optimised geometry (Angstrom); line 2 is "<charge> <multiplicity>" so the file
# can be fed back into this script.
OPT_XYZFILE = STEM + '_opt.xyz'
with open(OPT_XYZFILE, 'w') as f:
    f.write('%d\n' % mol_eq.natm)
    f.write('%d %d  5a minimum, sfX2C1e-%s optimised, E = %.10f Eh\n'
            % (CHARGE, MULTIPLICITY, XC.upper(), mf.e_tot))
    for sym, (x, y, z) in zip(mol_eq.elements, mol_eq.atom_coords(unit='Angstrom')):
        f.write('%-3s %18.12f %18.12f %18.12f\n' % (sym, x, y, z))
print('optimised geometry written to %s' % OPT_XYZFILE)
rmsd = numpy.sqrt(numpy.mean(numpy.sum((mol_eq.atom_coords(unit='Angstrom')
                                        - mol.atom_coords(unit='Angstrom'))**2, axis=1)))
print('RMS atomic displacement input -> optimised: %.4f Angstrom (no alignment)' % rmsd)

#
# 5. Hessian and thermochemistry at the optimised minimum ("after").
#
hess = analytic_hessian(mf)
numpy.save(STEM + '_opt_hess.npy', hess)
freq1, imag1 = report_modes(mf.mol, hess, 'optimised geometry')
if imag1:
    print('WARNING: a minimum has no imaginary modes, found %d' % len(imag1))
res1 = thermochemistry(mf, freq1)
print('\n'.join(summary('optimised geometry', OPT_XYZFILE, res1, imag1)))

#
# 6. Before / after side by side.
#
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

with open(STEM + '_thermo.txt', 'w') as f:
    f.write('\n'.join(summary('input geometry', XYZFILE, res0, imag0)) + '\n\n')
    f.write('\n'.join(summary('optimised geometry', OPT_XYZFILE, res1, imag1)) + '\n\n')
    f.write('\n'.join(cmp) + '\n')
print('summaries written to %s' % (STEM + '_thermo.txt'))
