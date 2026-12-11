"""
LNO-AFQMC/pt2CCSD of Cr(CO)6 with the fragment UCISD guide, one pipelined process per LNO
threshold on a multi-GPU node:

    python lno_ucisd_multigpu.py <thresh>
"""

import json
import os
import sys
import time

# XLA's Triton GEMM emitter fails to tile the real float32 products of meas/ucisd_uh.py on
# jaxlib 0.8.x ("Couldn't find output tile sizes"); cuBLAS does not. Before any JAX import.
os.environ["XLA_FLAGS"] = "--xla_gpu_enable_triton_gemm=false " + os.environ.get("XLA_FLAGS", "")

import trot.lnoafqmc  # noqa: F401  before jax: the allocator that frees memory between fragments
import jax
import numpy as np
from pyscf import gto, scf, lib
from pyscf.data.elements import chemcore

from trot.lnoafqmc import LnoAfqmcMixed, iao_fragment
from trot.sharding import make_data_mesh

thresh_str = sys.argv[1]
thresh = float(thresh_str)
outdir = f"thresh_{thresh_str}"
os.makedirs(outdir, exist_ok=True)

atomstring = '''
Fe -0.64147387529051 0.51990405379180 0.11450483185168
O 0.33915564253394 2.18819453520299 -0.84159903476570
H 0.65823736209818 2.99799985286513 -0.40575899522591
O -1.29914529040912 -0.20924466129350 -1.80322550106302
H -2.11419692217693 0.03267722517314 -2.27701147100162
O 0.01237770373627 1.24396717111997 2.03533113813669
H 0.83097217272839 1.00756306178418 2.50577204385612
O -1.62284672685044 -1.15048542622041 1.07007991103536
H -1.94592790838151 -1.95766677806096 0.63237073377438
O -2.41866907277644 1.66373032346654 0.25658821238371
H -2.55381601393967 2.56024091790599 -0.09930153080408
O 1.13404022498401 -0.62623224778001 -0.02436092147139
H 1.26370551457750 -1.52400168391753 0.33034524187694
H -3.28110369794222 1.35873477131317 0.59094893393907
H -0.81032015579443 -0.82248643308581 -2.37966496653734
H 1.99795010138314 -0.32692539271158 -0.36001715946551
H 0.57998322602479 2.26642229799559 -1.78148703231078
H -0.47668197075682 1.85673194452426 2.61208351578631
H -1.85653031374812 -1.23356353207299 2.011352050005
'''

mol = gto.M(atom = atomstring,
            basis = {
                'default': 'cc-pvdz-dk',
                'Fe': 'cc-pwCVTZ-DK'
                },
            verbose=4,
            unit='angstrom',
            symmetry=0,
            charge=2,
            spin=4,
            max_memory=180000,
            )

# the mean field of mf.chk, read as it is: no SCF, so the orbitals are the ones of the checkfile
mf = scf.UHF(mol).density_fit()
mf = mf.x2c()
mf.__dict__.update(lib.chkfile.load("../ref/mf.chk", "scf"))
dm = mf.make_rdm1()
e_chk = mf.e_tot
e_new = mf.energy_tot(dm)
ss, mult = mf.spin_square()
print(f"UHF energy: chk = {e_chk:.10f}  recomputed = {e_new:.10f}  <S^2> = {ss:.6f}  2S+1 = {mult:.6f}", flush=True)
assert abs(e_new - e_chk) < 1e-6, "mf.chk does not belong to this molecule / basis / spin state"
assert tuple(int(round(n)) for n in mf.mo_occ.sum(axis=1)) == mol.nelec, "mf.chk has another spin state"

nfrozen = int(chemcore(mol))  # 17: Cr's Ne core and the 1s of C / O
# one IAO fragment per atom (no hydrogens, so "h2heavy" would give the same); for a UHF
# mean field lo_coeff is an (alpha, beta) pair and each fragment a pair of LO lists
lo_coeff, frag_list, frag_name = iao_fragment(mf, nfrozen, frag_type="h2heavy")
nfrag = len(frag_list)
print(f"{nfrag} IAO fragments: {frag_name}; nfrozen = {nfrozen}")

n_gpu = jax.local_device_count()
print(f"JAX sees {n_gpu} device(s): {jax.devices()}")
mesh = make_data_mesh()
n_walkers = 300
assert n_walkers % n_gpu == 0, f"n_walkers={n_walkers} is not divisible by {n_gpu} devices"

t0 = time.time()
lno = LnoAfqmcMixed(
    mf,
    lo_coeff,
    frag_list,
    frag_name=frag_name,
    run_frag=[1,2,3,4,5,6,0],
    lno_thresh=thresh,  # -> [10 thresh, thresh] for occupied / virtual
    nfrozen=nfrozen,
    pipeline=True,  # the CPU stage of the next fragment runs behind the GPU stage
    prefetch=3,
    trial="upt2ccsd",  # the bar estimator, chunked over the cholesky index
    guide="uhf",  # the fragment UCISD (from its UCCSD amplitudes) propagates the walkers
    mesh=mesh,  # every fragment's walkers over all the GPUs
    target_error=7e-4,  # on the total; a fragment stops at 0.7 * target / sqrt(nfrag)
    min_blocks=300,
    n_walkers=n_walkers,
    n_eql_blocks=200,  # tau 50 at dt 0.005
    n_blocks=2000,
    seed=7,
    mixed_precision=True,
    frag_output=f"{outdir}/fragment.out",
    lno_output=f"{outdir}/lno_result.out",
)
e_qmc, e_qmc_err = lno.kernel()
wall = time.time() - t0

summary = dict(
    lno_thresh=thresh,
    lno_thresh_occ_vir=[float(x) for x in np.atleast_1d(lno.lno_thresh_in)],
    nfrag=nfrag,
    run_frag=list(lno.run_frag),
    frag_name=list(lno.frag_name),
    lno_size=[int(np.max(s)) for s in lno.lno_size],
    lno_emp=[float(x) for x in lno.lno_emp],
    lno_ecc=[float(x) for x in lno.lno_ecc],
    lno_eqmc=[float(x) for x in lno.lno_eqmc],
    lno_eqmc_err=[float(x) for x in lno.lno_eqmc_err],
    e_lno_mp2=lno.e_mp,
    e_lno_ccsd=lno.e_cc,
    e_lno_afqmc=e_qmc,
    e_lno_afqmc_err=e_qmc_err,
    n_gpu=n_gpu,
    wall_s=wall,
)
with open(f"{outdir}/summary.json", "w") as f:
    json.dump(summary, f, indent=1)
print(f"\nthresh {thresh:g}: LNO-MP2 {lno.e_mp:.6f}  LNO-CCSD {lno.e_cc:.6f}  "
      f"LNO-AFQMC {e_qmc:.6f} +/- {e_qmc_err:.6f}  ({wall:.0f} s on {n_gpu} GPUs)")

