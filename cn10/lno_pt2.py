"""
LNO-AFQMC/pt2CCSD of the (CN)_n ring of run_cn_ring.py (default n = 10, 6-31G, high spin
2S = n DF-UHF), one process per LNO threshold and guide:

    python lno_pt2.py <thresh> [guide]      e.g.  python lno_pt2.py 1e-5 ucisd

guide is "ucisd" (default, the fragment UCISD from its UCCSD amplitudes) or "uhf".

The converged mean field is read from mf.chk, the chkfile that run_cn_ring.py writes in this same directory,
without any SCF iteration, so the solution cannot drift and is the one of the canonical
reference. One IAO fragment per CN molecule: the atoms are ordered C, N molecule by molecule,
so fragment i is the IAOs of atoms (2i, 2i+1). Writes lno_<guide>_<thresh>/{lno_result.out,
fragment.out<i>, summary.json}. submit_lno.sh loops over the thresholds and guides.

The system, the length of the AFQMC run and the outlier handling (N_MOL, BASIS, N_BLOCKS,
N_EQL_BLOCKS, SEED, MIXED_OUTLIER) and the chkfile (MF_CHK) are set at the top of this file and are
not read from the environment. Environment variables (defaults): N_WALKERS (300), MIN_BLOCKS (300),
TARGET_ERROR (6e-4).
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

MF_CHK = "mf.chk"    # the mean field of run_cn_ring.py, which runs in this same directory
N_MOL = 10           # number of CN molecules of the ring
BASIS = "6-31g"
N_BLOCKS = 2000      # AFQMC sampling blocks (maximum per fragment)
N_EQL_BLOCKS = 200   # AFQMC equilibration blocks: tau 50 at dt 0.005
SEED = 7
# Outlier handling on the single walker level. "clamp": a walker whose guide local energy is
# further than sqrt(2/dt) from the running energy estimate keeps its weight, its guide energy
# is replaced by that estimate and its trial samples by the block average over the other walkers
MIXED_OUTLIER = "clamp"

thresh_str = sys.argv[1]
thresh = float(thresh_str)
guide = sys.argv[2] if len(sys.argv) > 2 else "ucisd"
assert guide in ("ucisd", "uhf"), guide
outdir = f"lno_{guide}_{thresh_str}"
os.makedirs(outdir, exist_ok=True)

path2chk = MF_CHK

# ---------------------------------------------------------------------------------------------
# geometry (A), built exactly as in run_cn_ring.py (which wrote the chkfile): the bond midpoints
# of the n CN on a planar regular n-gon, neighbours 3.6787 A apart, the bonds perpendicular to
# the plane and alternating up and down, C-N 1.17 A; each C is followed by its own N
R_CN = 1.17
D_NN = 3.6787
SPIN = N_MOL  # 2S: the high spin state, one unpaired alpha electron per CN
assert N_MOL % 2 == 0, "the up / down alternation needs an even number of molecules"

radius = D_NN / (2 * np.sin(np.pi / N_MOL))
mono = np.array([[0, 0, -R_CN / 2], [0, 0, R_CN / 2]])  # C at -z, N at +z
atoms = []
for k in range(N_MOL):
    phi = 2 * np.pi * k / N_MOL
    rot = np.array([[np.cos(phi), -np.sin(phi), 0], [np.sin(phi), np.cos(phi), 0], [0, 0, 1.0]])
    if k % 2:  # the molecules pointing down: C2 about x first
        rot = rot @ np.diag([1.0, -1.0, -1.0])
    xyz = mono @ rot.T + radius * np.array([np.cos(phi), np.sin(phi), 0.0])
    atoms += [("C", xyz[0]), ("N", xyz[1])]

mol = gto.M(atom=atoms, basis=BASIS, verbose=4, unit="A", symmetry=0,
            charge=0, spin=SPIN, max_memory=250000)

# the mean field from its chkfile, no SCF cycles; the DF tensor is rebuilt when needed
mf = scf.UHF(mol).density_fit()
mf.chkfile = path2chk
mf.__dict__.update(scf.chkfile.load(path2chk, "scf"))
mf.converged = True
e_chk = float(mf.e_tot)
# the energy of the stored orbitals on this geometry: checks that the chkfile belongs to it
dm = mf.make_rdm1()
e_here = float(mf.energy_tot(dm))
s2 = mf.spin_square()[0]
print(f"UHF from {path2chk}: E = {e_chk:.10f}  recomputed E = {e_here:.10f}  <S^2> = {s2:.4f}")
assert abs(e_here - e_chk) < 1e-6, "mf.chk does not match this geometry / basis"
spin_ao = np.einsum("ij,ji->i", dm[0] - dm[1], mf.get_ovlp())
spin_atom = np.array([spin_ao[p0:p1].sum() for _, _, p0, p1 in mol.aoslice_by_atom()])
print("Mulliken spin density (alpha - beta) per molecule:   C       N")
for i in range(N_MOL):
    print(f"  CN {i}:  {spin_atom[2 * i]:+.3f}  {spin_atom[2 * i + 1]:+.3f}")

nfrozen = int(chemcore(mol))  # 2 n: the 1s of C / N
# IAO fragments per atom, merged pairwise into one fragment per CN; for a UHF mean field
# lo_coeff is an (alpha, beta) pair and each fragment an (alpha LOs, beta LOs) pair
lo_coeff, frag_atoms, _ = iao_fragment(mf, nfrozen, frag_type="atom")
assert len(frag_atoms) == 2 * N_MOL
frag_list = [
    [list(frag_atoms[2 * i][s]) + list(frag_atoms[2 * i + 1][s]) for s in (0, 1)]
    for i in range(N_MOL)
]
frag_name = [f"CN_{i}" for i in range(N_MOL)]
nfrag = len(frag_list)
print(f"{nfrag} IAO fragments: {frag_name}; nfrozen = {nfrozen}")

n_gpu = jax.local_device_count()
print(f"JAX sees {n_gpu} device(s): {jax.devices()}")
mesh = make_data_mesh()
n_walkers = int(os.environ.get("N_WALKERS", 300))
assert n_walkers % n_gpu == 0, f"n_walkers={n_walkers} is not divisible by {n_gpu} devices"

t0 = time.time()
lno = LnoAfqmcMixed(
    mf,
    lo_coeff,
    frag_list,
    frag_name=frag_name,
    lno_thresh=thresh,  # -> [10 thresh, thresh] for occupied / virtual
    nfrozen=nfrozen,
    pipeline=True,  # the CPU stage of the next fragment runs behind the GPU stage
    prefetch=1,
    trial="upt2ccsd",  # the fragment pt2CCSD estimator
    guide=guide,  # the fragment UCISD or UHF propagates the walkers
    mesh=mesh,  # every fragment's walkers over all the GPUs
    target_error=float(os.environ.get("TARGET_ERROR", 6e-4)),  # on the total; a fragment stops at 0.7 * target / sqrt(nfrag)
    min_blocks=int(os.environ.get("MIN_BLOCKS", 300)),
    n_walkers=n_walkers,
    n_eql_blocks=N_EQL_BLOCKS,
    n_blocks=N_BLOCKS,
    seed=SEED,
    mixed_precision=True,
    mixed_outlier=MIXED_OUTLIER,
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
    n_mol=N_MOL,
    basis=BASIS,
    e_uhf=e_chk,
    s2_uhf=float(s2),
    e_lno_mp2=lno.e_mp,
    e_lno_ccsd=lno.e_cc,
    e_lno_afqmc=e_qmc,
    e_lno_afqmc_err=e_qmc_err,
    guide=guide,
    mixed_outlier=MIXED_OUTLIER,
    n_gpu=n_gpu,
    wall_s=wall,
)
with open(f"{outdir}/summary.json", "w") as f:
    json.dump(summary, f, indent=1)
print(f"\nthresh {thresh:g} ({guide} guide): LNO-MP2 {lno.e_mp:.6f}  LNO-CCSD {lno.e_cc:.6f}  "
      f"LNO-AFQMC {e_qmc:.6f} +/- {e_qmc_err:.6f}  ({wall:.0f} s on {n_gpu} GPUs)")
