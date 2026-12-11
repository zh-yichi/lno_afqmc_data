"""
LNO-MP2 / LNO-CCSD of [Fe(H2O)6]2+ with trot, CPU only (no AFQMC), to test the IAO reference basis:

    python lno_mp2cc.py <hs|ls> <thresh> [no4s|with4s] [mp2]

no4s    free_atom_minao with pyscf's NRSRHF_CONFIGURATION (Fe 3d8 4s0: no 4s reference function)
with4s  trot's default, elements.CONFIGURATION (Fe 3d6 4s2), as the cluster runs in ../download
mp2     skip the fragment CCSD

Same molecule, basis, frozen core, fragments and trot commit as ../download/*/lno/lno_hfpt2.py; the
mean field is read from the local copies of the checkfiles. Writes <state>_<ref>/thresh_<thresh>/.
"""
import json
import os
import re
import sys
import time

import trot.lnoafqmc  # noqa: F401  before jax
import numpy as np
from pyscf import gto, scf, lib
from pyscf.data import elements
from pyscf.data.elements import chemcore

from trot.lnoafqmc import LnoAfqmcMixed, iao_fragment
from trot.lnoafqmc.fragments import free_atom_minao

state, thresh_str = sys.argv[1], sys.argv[2]
ref = sys.argv[3] if len(sys.argv) > 3 else "no4s"
mp2_only = "mp2" in sys.argv[4:]
thresh = float(thresh_str)

here = os.path.dirname(os.path.abspath(__file__))
src = open(f"{here}/../download/{'quintet' if state == 'hs' else 'singlet'}/lno/lno_hfpt2.py").read()
atomstring = re.search(r"atomstring = '''(.*?)'''", src, re.S).group(1)
chk = f"/home/sharmagroup/sharmagroup/afqmc_lab/experiments/fehydro/{state}_tdz_mf.chk"
outdir = f"{here}/{state}_{ref}/thresh_{thresh_str}" + ("_mp2" if mp2_only else "")
os.makedirs(outdir, exist_ok=True)

mol = gto.M(atom=atomstring,
            basis={'default': 'cc-pvdz-dk', 'Fe': 'cc-pwCVTZ-DK'},
            verbose=4, unit='angstrom', symmetry=0, charge=2,
            spin=4 if state == "hs" else 0,
            max_memory=int(os.environ.get("MAX_MEMORY", 10000)))

# the mean field of the checkfile, read as it is: no SCF
mf = scf.UHF(mol).density_fit()
mf = mf.x2c()
mf.__dict__.update(lib.chkfile.load(chk, "scf"))
e_chk, e_new = mf.e_tot, mf.energy_tot(mf.make_rdm1())
ss, mult = mf.spin_square()
print(f"UHF energy: chk = {e_chk:.10f}  recomputed = {e_new:.10f}  <S^2> = {ss:.6f}", flush=True)
assert abs(e_new - e_chk) < 1e-6
assert tuple(int(round(n)) for n in mf.mo_occ.sum(axis=1)) == mol.nelec

nfrozen = int(chemcore(mol))
config = elements.NRSRHF_CONFIGURATION if ref == "no4s" else elements.CONFIGURATION
minao = free_atom_minao(mol, x2c=True, atomic_configuration=config)
print(f"IAO reference: {ref}; Fe shells (l): {[sh[0] for sh in minao['Fe']]}")
lo_coeff, frag_list, frag_name = iao_fragment(mf, nfrozen, frag_type="h2heavy", minao=minao)
print(f"{len(frag_list)} IAO fragments: {frag_name}; Fe LOs: {len(frag_list[0][0])}; nfrozen = {nfrozen}")

t0 = time.time()
lno = LnoAfqmcMixed(
    mf, lo_coeff, frag_list,
    frag_name=frag_name,
    run_frag=[1, 2, 3, 4, 5, 6, 0],
    lno_thresh=thresh,          # -> [10 thresh, thresh] for occupied / virtual
    nfrozen=nfrozen,
    run_cc=not mp2_only,
    run_qmc=False,
    pipeline=False,             # one fragment at a time
    trial="upt2ccsd",
    guide="uhf",
    lno_output=f"{outdir}/lno_result.out",
)
lno.kernel()
wall = time.time() - t0

summary = dict(
    state=state, iao_ref=ref, lno_thresh=thresh,
    frag_name=list(lno.frag_name),
    lno_size=[int(np.max(s)) for s in lno.lno_size],
    lno_nocc=[[int(x) for x in np.atleast_1d(n)] for n in lno.lno_nocc],
    lno_emp=[float(x) for x in lno.lno_emp],
    lno_ecc=[float(x) for x in lno.lno_ecc],
    e_lno_mp2=float(lno.e_mp), e_lno_ccsd=float(lno.e_cc),
    e_uhf=float(mf.e_tot), wall_s=wall, n_threads=lib.num_threads(),
)
with open(f"{outdir}/summary.json", "w") as f:
    json.dump(summary, f, indent=1)
print(f"\n{state} {ref} thresh {thresh:g}: LNO-MP2 {lno.e_mp:.8f}  LNO-CCSD {lno.e_cc:.8f}  ({wall:.0f} s)")
