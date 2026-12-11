'''
DF-UHF / sfX2C1e / cc-pVTZ-DK (Fe: cc-pwCVTZ-DK) for the transition state, triplet.

Same protocol as ../script/mol5a_quintet_uhf.py (cc-pVDZ-DK, Fe: cc-pwCVTZ-DK), but
  - the geometry, charge and spin are read from the mixed-basis chkfile,
  - the initial guess is the mixed-basis UHF density matrix projected onto the new basis,
  - the basis is cc-pVTZ-DK on all atoms except Fe, which keeps cc-pwCVTZ-DK.

Run from any directory, on a disk with room for the DF integrals (246 GB).  Writes
<name>_uhf_tz.chk and <name>_cderi_tz.h5 there; a rerun restarts from the first and reads
the DF integrals from the second instead of rebuilding them.
'''
import os
from pyscf import scf
from pyscf.scf import chkfile
from pyscf.data import elements

name = 'molts_triplet'
basis = {'default': 'cc-pvtz-dk', 'Fe': 'cc-pwCVTZ-DK'}

chk_dz = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                      '..', 'chkfiles', f'{name}_uhf.chk')
chk_tz = f'./{name}_uhf_tz.chk'
cderi = f'./{name}_cderi_tz.h5'      # DF integrals, kept for restarts and post-HF steps

mol = chkfile.load_mol(chk_dz)     # geometry, charge and spin of the mixed-basis run
mol.basis = basis
mol.verbose = 4
mol.max_memory = 80000
mol.build()

print('number of electrons: ', mol.nelectron, mol.nelec)
print('number of basis: ', mol.nao)
print('number of core electrons: ', elements.chemcore(mol))

# the orbitals of the chkfile are projected onto the basis of mol when the two differ
guess = chk_tz if os.path.isfile(chk_tz) else chk_dz
print('initial guess from: ', guess)
dm = scf.uhf.init_guess_by_chkfile(mol, guess)

# auxiliary basis: PySCF's even-tempered Gaussians, as in the mixed-basis runs
# (naux = 10529, 246 GB of DF integrals)
mf = scf.UHF(mol).density_fit()
mf = mf.x2c()
mf.chkfile = chk_tz
mf.init_guess = 'chk'
mf.level_shift = 0.3
mf.max_cycle = 200

if os.path.isfile(cderi):
    mf.with_df._cderi = cderi
else:
    # built under a temporary name so that a killed job cannot leave a partial file
    mf.with_df._cderi_to_save = cderi + '.tmp'
    mf.with_df.build()
    os.rename(cderi + '.tmp', cderi)
    mf.with_df._cderi = mf.with_df._cderi_to_save = cderi

mf.kernel(dm0=dm)

stable = False
for i in range(10):
    print('mf stability test', i)
    mo_i, _, stable, _ = mf.stability(return_status=True)
    if stable:
        break
    dm = mf.make_rdm1(mo_i, mf.mo_occ)
    mf.kernel(dm0=dm)

ss, mult = mf.spin_square()
print(f'{name}: converged {mf.converged}, stable {stable}')
print(f'mf energy: {mf.e_tot:.10f}, <S^2> = {ss:.6f}, 2S+1 = {mult:.6f}')
