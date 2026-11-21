"""
Canonical reference of the high-spin (quintet) [Fe(H2O)6]2+: UCCSD and AFQMC/pt2CCSD with the UHF and the
UCISD guide. sf-X2C DF-UHF, cc-pwCVTZ-DK on Fe and cc-pVDZ-DK on O and H (246 basis functions),
frozen core of Fe 1s2s2p and O 1s (11 orbitals), so Fe 3s3p is correlated.

The mean field is read from mf.chk in the directory of this script; no SCF is run. The UCCSD
DIIS vectors go to ccdiis.h5, and a later run restarts the amplitudes from that file. Walkers
are not clamped or rejected one by one (mixed_outlier = "none").

    python -u run_hs_reference.py                 both guides, one after the other
    GUIDES=ucisd python -u run_hs_reference.py    one guide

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

STATE = "hs"
os.chdir(os.path.dirname(os.path.abspath(__file__)))  # mf.chk, ccdiis.h5 and the outputs are next to this script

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
