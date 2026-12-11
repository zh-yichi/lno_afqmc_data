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
Fe -0.64257176050830 0.51803920561668 0.11515259480577
O 0.11174687498777 2.15027362958097 -0.78003307659188
H 0.70766775417542 2.71590643817051 -0.25346860209865
O -1.31193844940493 -0.30254437211926 -1.59153974321848
H -1.93648366806763 0.13093135988795 -2.20090760771949
O 0.02720918798052 1.33940572113505 1.82122676893196
H 0.65258765622944 0.90686870076571 2.43040311553976
O -1.39648053530566 -1.11444807905756 1.01023916292248
H -1.99331392681300 -1.67940484230818 0.48397490889195
O -2.28682023617329 1.63340828371306 0.41005372492049
H -2.35377021104600 2.47291065207153 -0.08301808819513
O 1.00194372931180 -0.59712335622834 -0.17950165163229
H 1.06807766676477 -1.43758842942053 0.31202545851205
H -3.18922098471738 1.27280247171927 0.48036417156888
H -0.66521991563992 -0.78352006296416 -2.14179468111308
H 1.90454646424149 -0.23678289755293 -0.24845043594753
H 0.43776650602076 2.17113603799071 -1.69794346797289
H -0.61875604533523 1.82123954705219 2.37159866149671
H -1.72126010670064 -1.13595000805262 1.92856878689935
'''

mol = gto.M(atom = atomstring,
            basis = {
                'default': 'cc-pvdz-dk',
                'Fe': 'cc-pwCVTZ-DK'
                },
            verbose = 4,
            unit = 'angstrom',
            symmetry = 0,
            charge = 2,
            spin = 0,
            max_memory = 200000,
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

