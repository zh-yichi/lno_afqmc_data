"""
Canonical reference of the low-spin (singlet) [Fe(H2O)6]2+: UCCSD and AFQMC/pt2CCSD with the UHF and the
UCISD guide. sf-X2C DF-UHF, cc-pwCVTZ-DK on Fe and cc-pVDZ-DK on O and H (246 basis functions),
frozen core of Fe 1s2s2p and O 1s (11 orbitals), so Fe 3s3p is correlated.

The mean field is read from mf.chk in the directory of this script; no SCF is run. The UCCSD
DIIS vectors go to ccdiis.h5, and a later run restarts the amplitudes from that file. Walkers
are not clamped or rejected one by one (mixed_outlier = "none").

    python -u run_ls_reference.py                 both guides, one after the other
    GUIDES=ucisd python -u run_ls_reference.py    one guide

Environment variables (defaults): GUIDES ("uhf ucisd"), N_WALKERS (300), N_BLOCKS (2000),
TAU_EQL (50), SEED (7). Each guide writes afqmc_<guide>.json when it finishes.
"""
import json
import os

import numpy as np
from pyscf import gto, scf, cc, lib
from trot import config

config.configure_once()  # before jax is used
from trot.afqmc import AfqmcMixed

STATE = "ls"
os.chdir(os.path.dirname(os.path.abspath(__file__)))  # mf.chk, ccdiis.h5 and the outputs are next to this script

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
mf.__dict__.update(lib.chkfile.load("mf.chk", "scf"))
dm = mf.make_rdm1()
e_chk = mf.e_tot
e_new = mf.energy_tot(dm)
ss, mult = mf.spin_square()
print(f"UHF energy: chk = {e_chk:.10f}  recomputed = {e_new:.10f}  <S^2> = {ss:.6f}  2S+1 = {mult:.6f}", flush=True)
assert abs(e_new - e_chk) < 1e-6, "mf.chk does not belong to this molecule / basis / spin state"
assert tuple(int(round(n)) for n in mf.mo_occ.sum(axis=1)) == mol.nelec, "mf.chk has another spin state"

# UCCSD with the frozen core of pyscf (Fe 1s2s2p, O 1s). The DIIS vectors are kept in ccdiis.h5:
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
print(f"E(UCCSD) = {mycc.e_tot:.10f}  E_corr = {mycc.e_corr:.10f}", flush=True)

# the walkers are sharded over all the GPUs the job sees
import jax
from trot.sharding import make_data_mesh

N_WALKERS = int(os.environ.get("N_WALKERS", 300))
n_gpu = jax.local_device_count()
print(f"JAX sees {n_gpu} device(s): {jax.devices()}", flush=True)
assert N_WALKERS % n_gpu == 0, f"n_walkers={N_WALKERS} is not divisible by {n_gpu} devices"
mesh = make_data_mesh()

summary = []
for guide in os.environ.get("GUIDES", "uhf ucisd").split():
    af = AfqmcMixed(
        mycc,
        guide=guide,
        trial="upt2ccsd_bar",
        n_walkers=N_WALKERS,
        n_blocks=int(os.environ.get("N_BLOCKS", 2000)),
        tau_eql=float(os.environ.get("TAU_EQL", 50)),
        seed=int(os.environ.get("SEED", 7)),
        mixed_precision=True,
        )
    af.mixed_outlier = "none"   # no clamping / rejection of single walkers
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
    out = dict(state=STATE, guide=guide, n_devices=n_gpu, n_walkers=N_WALKERS, w_block_avg=w_avg, wp_block_avg=wp_avg.real,
               wp_block_avg_imag=wp_avg.imag, n_blocks_kept=int(keep.sum()), ovlp_ratio=float(ovlp_ratio),
               ovlp_ratio_err=ovlp_ratio_err, trial="upt2ccsd_bar", mixed_outlier="none", e_uhf=float(mf.e_tot), s2=float(ss),
               e_ccsd_corr=float(mycc.e_corr), e_pt2=float(e), err_pt2=float(err),
               e_pt2_corr=float(e) - float(mf.e_tot), e_guide=float(af.guide_e_tot),
               err_guide=float(af.guide_e_err),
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
