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
from pyscf import gto, scf
from pyscf.data.elements import chemcore

from trot.lnoafqmc import LnoAfqmcMixed, iao_fragment
from trot.sharding import make_data_mesh

thresh_str = sys.argv[1]
thresh = float(thresh_str)
outdir = f"thresh_{thresh_str}"
os.makedirs(outdir, exist_ok=True)

#### C2C2PD complex, L7 dataset ####
path2geo = '../ref/c.xyz'
path2chk = '../ref/mf.chk'
path2eri = '../ref/cderi.h5'

atoms = ''.join(open(path2geo).readlines()[2:])  # skip the atom count and comment lines
####################################

mol = gto.M(atom=atoms,
            basis='ccpvdz',
            verbose=4,
            unit='A',
            symmetry=0,
            charge=0,
            spin=0,
            max_memory=250000,
            )

mf = scf.RHF(mol).density_fit()
mf.with_df._cderi_to_save = path2eri
# mf.with_df._cderi = path2eri
mf.chkfile = path2chk
mf.init_guess = 'chk'
mf.kernel()

# for _ in range(5):
#     mo_i, _, stable, _ = mf.stability(return_status=True)
#     if stable:
#         break
#     mf.kernel(dm0=mf.make_rdm1(mo_i, mf.mo_occ))
# print(f"RHF energy: {mf.e_tot:.10f}")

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
    lno_thresh=thresh,  # -> [10 thresh, thresh] for occupied / virtual
    nfrozen=nfrozen,
    #run_frag=list(range(nfrag - 1, -1, -1)),  # 12, 11, ..., 0: the Cr fragment last
    pipeline=True,  # the CPU stage of the next fragment runs behind the GPU stage
    prefetch=1,
    trial="pt2ccsd",  # the bar estimator, chunked over the cholesky index
    guide="rhf",  # the fragment UCISD (from its UCCSD amplitudes) propagates the walkers
    mesh=mesh,  # every fragment's walkers over all the GPUs
    target_error=6e-4,  # on the total; a fragment stops at 0.7 * target / sqrt(nfrag)
    min_blocks=300,
    n_walkers=n_walkers,
    n_eql_blocks=200,  # tau 50 at dt 0.005
    n_blocks=2000,
    seed=7,
    mixed_precision=True,
    mixed_outlier='none',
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

