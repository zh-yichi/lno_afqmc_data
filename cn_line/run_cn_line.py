"""
Canonical reference of the (CN)_n line: high spin DF-UHF, UCCSD and AFQMC/pt2CCSD with the UHF
and the UCISD guide. The open chain counterpart of ../cn10/run_cn_ring.py.

Geometry: the bond midpoints of the n CN on a straight line (the x axis), neighbours 3.6787 A
apart, the bonds perpendicular to the line (along z) and alternating up and down, so the dipoles
of nearest neighbours are antiparallel; C-N 1.17 A. All the atoms are in the xz plane. Unlike in
the ring the molecules are not equivalent: molecule k and n-1-k are (C2 about the y axis through
the centre of the line, n even), the two ends have one neighbour only. High spin state, 2S = n
(one unpaired alpha electron per CN). Frozen core of C 1s and N 1s (2 n orbitals).

SCF. One CN doublet is solved first (second order SCF, followed to a stable UHF solution). Its
alpha and beta density matrices, rotated to the orientation of every molecule of the line, are
put on the diagonal blocks of the initial guess of the cluster. The cluster UHF is converged
from it, followed to a stable solution, and written to mf.chk. If mf.chk is there already it is
read as it is and no SCF is run.

    python -u run_cn_line.py             SCF (unless mf.chk is there), UCCSD and AFQMC/pt2CCSD with both guides
    python -u run_cn_line.py scf         SCF only -> mf.chk (a local test)

UCCSD keeps its DIIS vectors in ccdiis.h5 and a later run restarts from that file. Each guide
writes afqmc_<guide>.json when it finishes. Outliers are clamped walker by walker
(MIXED_OUTLIER = "clamp").

The system, the guides and the length of the AFQMC run (N_MOL, BASIS, GUIDES, SEED,
N_BLOCKS, TAU_EQL) are set at the top of this file and are not read from the environment.
Environment variable (default): N_WALKERS (300).
"""
import json
import os
import sys

# XLA's Triton GEMM emitter fails to tile the real float32 products of meas/ucisd_uh.py on
# jaxlib 0.8.x ("Couldn't find output tile sizes"); cuBLAS does not. Before any JAX import.
os.environ["XLA_FLAGS"] = "--xla_gpu_enable_triton_gemm=false " + os.environ.get("XLA_FLAGS", "")

import numpy as np
from pyscf import gto, scf, cc, lib

N_MOL = 10               # number of CN molecules of the line
BASIS = "6-31g"
GUIDES = ["uhf", "ucisd"]  # AFQMC guides, run one after the other
SEED = 7
N_BLOCKS = 2000          # AFQMC sampling blocks
TAU_EQL = 50.0           # AFQMC equilibration time
# Outlier handling on the single walker level. "clamp": a walker whose guide local energy is
# further than sqrt(2/dt) from the running energy estimate keeps its weight, its guide energy
# is replaced by that estimate and its trial samples by the block average over the other walkers
MIXED_OUTLIER = "clamp"
R_CN = 1.17      # C-N bond length (A)
D_NN = 3.6787    # distance between the bond midpoints of neighbouring molecules (A)
SCF_ONLY = len(sys.argv) > 1 and sys.argv[1] == "scf"
assert N_MOL % 2 == 0, "the up / down alternation needs an even number of molecules"


def frames(n):
    """Rotation and translation taking the monomer (C at -z, N at +z, centred at the origin) to every molecule."""
    out = []
    for k in range(n):
        # the molecules pointing down (odd k): C2 about x, the axis of the line
        rot = np.diag([1.0, -1.0, -1.0]) if k % 2 else np.eye(3)
        out.append((rot, np.array([k * D_NN, 0.0, 0.0])))
    return out


MONO = np.array([[0, 0, -R_CN / 2], [0, 0, R_CN / 2]])
FRAMES = frames(N_MOL)
atoms = []
for rot, shift in FRAMES:
    xyz = MONO @ rot.T + shift
    atoms += [("C", xyz[0]), ("N", xyz[1])]

mol = gto.M(atom=atoms, basis=BASIS, unit="angstrom", spin=N_MOL, symmetry=0, verbose=4, max_memory=200000)


def stable_uhf(mf, dm0=None):
    """Converge a UHF (second order SCF) and follow the internal instabilities to a stable solution."""
    so = mf.newton()
    so.kernel(dm0=dm0)
    for _ in range(10):
        mo_new = so.stability()[0]
        if all(np.allclose(a, b) for a, b in zip(mo_new, so.mo_coeff)):
            break
        so.kernel(dm0=so.make_rdm1(mo_new, so.mo_occ))
    else:
        raise RuntimeError("UHF still unstable after 10 restarts")
    assert so.converged
    mf.mo_coeff, mf.mo_energy, mf.mo_occ, mf.e_tot, mf.converged = so.mo_coeff, so.mo_energy, so.mo_occ, so.e_tot, True
    return mf


def monomer_guess():
    """Stable UHF of one CN doublet; the block diagonal density matrix of the line built from it."""
    mono = gto.M(atom=[("C", MONO[0]), ("N", MONO[1])], basis=BASIS, unit="angstrom", spin=1, verbose=3)
    mf1 = scf.UHF(mono).density_fit()
    mf1.conv_tol = 1e-11
    stable_uhf(mf1)
    dm1 = mf1.make_rdm1()
    s2 = mf1.spin_square()[0]
    print(f"monomer: E(UHF) = {mf1.e_tot:.10f}  <S^2> = {s2:.6f}", flush=True)

    nao1 = mono.nao
    dm0 = np.zeros((2, mol.nao, mol.nao))
    for k, (rot, _) in enumerate(FRAMES):
        u = mono.ao_rotation_matrix(rot)  # AOs of the rotated molecule = AOs of the monomer . u
        dmk = np.array([u.T @ d @ u for d in dm1])
        if k == 1:  # the rotated density matrix on the rotated molecule gives the monomer energy back
            mono_k = gto.M(atom=[("C", MONO[0] @ rot.T), ("N", MONO[1] @ rot.T)], basis=BASIS, unit="angstrom", spin=1, verbose=0)
            e_k = scf.UHF(mono_k).density_fit().energy_tot(dmk)
            assert abs(e_k - mf1.e_tot) < 1e-8, f"rotation of the monomer density matrix is wrong: {e_k} vs {mf1.e_tot}"
        sl = slice(k * nao1, (k + 1) * nao1)
        dm0[:, sl, sl] = dmk
    return dm0, float(mf1.e_tot), float(s2)


mf = scf.UHF(mol).density_fit()
mf.conv_tol = 1e-10
if os.path.exists("mf.chk"):
    # the mean field of mf.chk, read as it is: no SCF, so the orbitals are the ones of the checkfile
    mf.__dict__.update(lib.chkfile.load("mf.chk", "scf"))
    e_new = mf.energy_tot(mf.make_rdm1())
    print(f"UHF energy: chk = {mf.e_tot:.10f}  recomputed = {e_new:.10f}", flush=True)
    assert abs(e_new - mf.e_tot) < 1e-6, "mf.chk does not belong to this molecule / basis / spin state"
    assert tuple(int(round(x)) for x in mf.mo_occ.sum(axis=1)) == mol.nelec, "mf.chk has another spin state"
else:
    dm0, e_mono, s2_mono = monomer_guess()
    e_guess = mf.energy_tot(dm0)
    print(f"initial guess: E = {e_guess:.10f}  {N_MOL} x monomer = {N_MOL * e_mono:.10f}", flush=True)
    stable_uhf(mf, dm0)
    scf.chkfile.dump_scf(mol, "mf.chk", mf.e_tot, mf.mo_energy, mf.mo_coeff, mf.mo_occ)
    print(f"E(UHF) = {mf.e_tot:.10f}  interaction = {1e3 * (mf.e_tot - N_MOL * e_mono):.4f} mHa "
          f"({1e3 * (mf.e_tot - N_MOL * e_mono) / N_MOL:.4f} per CN)", flush=True)

ss, mult = mf.spin_square()
print(f"E(UHF) = {mf.e_tot:.10f}  <S^2> = {ss:.6f} (pure high spin {N_MOL / 2 * (N_MOL / 2 + 1):.2f})  2S+1 = {mult:.6f}", flush=True)
# Mulliken charge and spin of every CN (equal for molecule k and n-1-k)
dma, dmb = mf.make_rdm1()
s_ao = mf.get_ovlp()
pop_a, pop_b = np.einsum("ij,ji->i", dma, s_ao), np.einsum("ij,ji->i", dmb, s_ao)
nao1 = mol.nao // N_MOL
spin_k = (pop_a - pop_b).reshape(N_MOL, nao1).sum(axis=1)
nel_k = (pop_a + pop_b).reshape(N_MOL, nao1).sum(axis=1)
print("Mulliken electrons per CN:", np.round(nel_k, 5))
print("Mulliken spin per CN:     ", np.round(spin_k, 5), flush=True)
if SCF_ONLY:
    sys.exit()

# UCCSD with the frozen core of pyscf (C 1s, N 1s). The DIIS vectors are kept in ccdiis.h5:
# a later run starts from the amplitudes saved there and only confirms the convergence
mycc = cc.CCSD(mf).set_frozen()
mycc.conv_tol = 1e-6
mycc.conv_tol_normt = 1e-5
mycc.max_cycle = 200
mycc.verbose = 5
print(f"frozen orbitals: {mycc.frozen}", flush=True)
if os.path.exists("ccdiis.h5"):
    mycc.restore_from_diis_("ccdiis.h5")   # sets mycc.t1, mycc.t2
    mycc.kernel(mycc.t1, mycc.t2)
else:
    mycc.diis_file = "ccdiis.h5"
    mycc.kernel()
assert mycc.converged, "UCCSD not converged: resubmit, it continues from ccdiis.h5"
print(f"E(UCCSD) = {mycc.e_tot:.10f}  E_corr = {mycc.e_corr:.10f}  ({mycc.e_corr / N_MOL:.10f} per CN)", flush=True)

from trot import config

config.configure_once()  # before jax is used
from trot.afqmc import AfqmcMixed

# the walkers are sharded over all the GPUs the job sees
import jax
from trot.sharding import make_data_mesh

N_WALKERS = int(os.environ.get("N_WALKERS", 300))
n_gpu = jax.local_device_count()
print(f"JAX sees {n_gpu} device(s): {jax.devices()}", flush=True)
assert N_WALKERS % n_gpu == 0, f"n_walkers={N_WALKERS} is not divisible by {n_gpu} devices"
mesh = make_data_mesh()

summary = []
for guide in GUIDES:
    af = AfqmcMixed(
        mycc,
        guide=guide,
        trial="upt2ccsd_bar",
        n_walkers=N_WALKERS,
        n_blocks=N_BLOCKS,
        tau_eql=TAU_EQL,
        seed=SEED,
        mixed_precision=True,
        )
    af.mixed_outlier = MIXED_OUTLIER
    e, err = af.kernel(mesh=mesh)
    print(f"AFQMC/pt2CCSD ({guide} guide)  energy: {e:.6f} +/- {err:.6f}")
    print(f"  guide energy: {af.guide_e_tot:.6f} +/- {af.guide_e_err:.6f}", flush=True)
    # <T|phi>/<G|phi> averaged with the walker weights: sum of wp / sum of w over the
    # sampling blocks (the guide weights also hold the equilibration blocks, dropped here)
    res = af.qmc_result
    wp = np.asarray(res.trial_block_weights)
    w = np.asarray(res.guide_block_weights)[-len(wp):]
    keep = np.asarray(res.trial_block_keep_mask, dtype=bool)
    ovlp_ratio = (wp[keep].sum() / w[keep].sum()).real
    nb = 20  # error from the scatter between 20 groups of blocks
    grp = [(a.sum() / b.sum()).real for a, b in zip(np.array_split(wp[keep], nb), np.array_split(w[keep], nb))]
    ovlp_ratio_err = float(np.std(grp, ddof=1) / np.sqrt(nb))
    print(f"  <trial|phi>/<guide|phi> = sum(wp)/sum(w) = {ovlp_ratio:.6f} +/- {ovlp_ratio_err:.6f}", flush=True)
    w_avg, wp_avg = float(w[keep].mean()), complex(wp[keep].mean())
    out = dict(n_mol=N_MOL, basis=BASIS, guide=guide, n_devices=n_gpu, n_walkers=N_WALKERS, w_block_avg=w_avg,
               wp_block_avg=wp_avg.real, wp_block_avg_imag=wp_avg.imag, n_blocks_kept=int(keep.sum()),
               ovlp_ratio=float(ovlp_ratio), ovlp_ratio_err=ovlp_ratio_err, trial="upt2ccsd_bar", mixed_outlier=MIXED_OUTLIER,
               e_uhf=float(mf.e_tot), s2=float(ss), e_ccsd_corr=float(mycc.e_corr), e_pt2=float(e), err_pt2=float(err),
               e_pt2_corr=float(e) - float(mf.e_tot), e_guide=float(af.guide_e_tot), err_guide=float(af.guide_e_err),
               nodes_total=int(af.qmc_result.final_state.node_encounters))
    with open(f"afqmc_{guide}.json", "w") as f:
        json.dump(out, f, indent=1)
    summary.append(out)

# per block averages over the sampling blocks kept by the analysis:
# weight = sum_i w_i, weightp = sum_i w_i <exp(T1)HF|phi_i>/<guide|phi_i>
print(f"\n{'guide':>6s}{'blocks':>8s}{'weight':>16s}{'weightp':>16s}{'Im weightp':>14s}{'weightp/weight':>26s}"
      f"{'E(pt2CCSD)':>28s}")
for o in summary:
    print(f"{o['guide']:>6s}{o['n_blocks_kept']:>8d}{o['w_block_avg']:>16.6f}{o['wp_block_avg']:>16.6f}"
          f"{o['wp_block_avg_imag']:>14.2e}{o['ovlp_ratio']:>14.6f} +/- {o['ovlp_ratio_err']:.6f}"
          f"{o['e_pt2']:>16.6f} +/- {o['err_pt2']:.6f}")
