import numpy as np
from pyscf import gto, scf
from pyscf.data import elements

xyzfile = "./mol5a_quintet.xyz"

with open(xyzfile) as f:
    lines = f.readlines()

second_line = lines[1]
# charge   = int(second_line.split("charge=")[1].split()[0])
spin     = int(second_line.split("mult=")[1].split()[0]) - 1
mol_name = second_line.split()[0]
atoms    = "".join(lines[2:])

mol = gto.M(atom = atoms,
            basis = {
                'default': 'cc-pvdz-dk',
                'Fe': 'cc-pwCVTZ-DK'},
            verbose=4,
            unit='angstrom',
            spin=spin,
            max_memory=80000)

#dm = scf.uhf.init_guess_by_chkfile(mol, '../uks/mf.chk')

print('number of electrons: ', mol.nelectron)
print('number of basis: ', mol.nao)
print('number of core electrons: ', elements.chemcore(mol))

mf = scf.UHF(mol).density_fit()
mf = mf.x2c()
mf.chkfile = './mf.chk'
mf.init_guess = 'chk'
mf.level_shift = 0.3
mf.max_cycle = 200
mf.kernel()

stable = False
while not stable:
   print(f'mf stability test')
   if not stable:
       mo_i, _, stable,_ = mf.stability(return_status=True)
       dm = mf.make_rdm1(mo_i,mf.mo_occ)
       mf.kernel(dm0=dm)
   elif stable:
       print(f'mf energy: {mf.e_tot}, stability {stable}')
       break

