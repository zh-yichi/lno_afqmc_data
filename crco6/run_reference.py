"""
AFQMC/pt2CCSD of Cr(CO)6 with the UHF and the UCISD guide, restarted from the files of the
reference run: the mean field from umf.chk and the UCCSD amplitudes from ccdiis.h5. No SCF,
stability analysis or MP2 is run again. Walkers are not clamped or rejected one by one
(mixed_outlier = "none"); the blocking analysis of the blocks is unchanged.

    python -u run_reference.py            both guides, one after the other
    GUIDES=ucisd python -u run_reference.py   one guide

Each guide writes afqmc_<guide>.json when it finishes.
"""
import json
import os

import numpy as np
from pyscf import gto, scf, cc, lib
from trot import config

config.configure_once()  # as in the N2 runs, before jax is used
from trot.afqmc import AfqmcMixed

atomstring = '''
 Cr   -0.0066108   -0.1060851   -0.0142322
 O     3.0539701   -0.1449420   -0.0130450
 C     1.9042656   -0.1303342   -0.0134924
 C    -0.0308678   -2.0163838    0.0325709
 O    -0.0454743   -3.1657441    0.0607213
 C    -1.9174832   -0.0818437   -0.0149591
 O    -3.0671882   -0.0672528   -0.0153919
 C    -0.0064673   -0.1529156   -1.9246855
 O    -0.0063789   -0.1810938   -3.0741377
 C    -0.0067499   -0.0592618    1.8962297
 O    -0.0068340   -0.0311032    3.0456818
 C     0.0176377    1.8042283   -0.0610562
 O     0.0322296    2.9535872   -0.0892409
'''

mol = gto.M(atom=atomstring,
            verbose=4,
            basis={
                'Cr': 'def2-tzvpp',
                'C': 'def2-svp',
                'O': 'def2-svp'
                }
            )

# the mean field of the reference run, read as it is: these are the orbitals the saved
# amplitudes are expressed in, so nothing is diagonalized again
umf = scf.UHF(mol).density_fit()
umf.__dict__.update(lib.chkfile.load("umf.chk", "scf"))
dm = umf.make_rdm1()
print(f"UHF energy: chk = {umf.e_tot:.10f}  recomputed = {umf.energy_tot(dm):.10f}", flush=True)
assert abs(umf.energy_tot(dm) - umf.e_tot) < 1e-6, "umf.chk does not belong to this molecule / basis"

# the UCCSD amplitudes of the reference run. kernel() starts from them, so it only takes
# the iterations needed to confirm the convergence and sets e_corr
mycc = cc.CCSD(umf).set_frozen()
mycc.conv_tol = 1e-6
mycc.conv_tol_normt = 1e-5
mycc.verbose = 5
mycc.restore_from_diis_("ccdiis.h5")   # sets mycc.t1, mycc.t2; new DIIS vectors are not written to it
mycc.kernel(mycc.t1, mycc.t2)
assert mycc.converged
print(f"E(UCCSD) = {mycc.e_tot:.10f}  E_corr = {mycc.e_corr:.10f}", flush=True)

# the walkers are sharded over all the GPUs the job sees
import jax
from trot.sharding import make_data_mesh

N_WALKERS = 300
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
        n_blocks=2000,
        tau_eql=50,
        seed=7,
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
    out = dict(guide=guide, n_devices=n_gpu, w_block_avg=w_avg, wp_block_avg=wp_avg.real, wp_block_avg_imag=wp_avg.imag,
               n_blocks_kept=int(keep.sum()), ovlp_ratio=float(ovlp_ratio), ovlp_ratio_err=ovlp_ratio_err, trial="upt2ccsd_bar", mixed_outlier="none", e_uhf=float(umf.e_tot),
               e_ccsd_corr=float(mycc.e_corr), e_pt2=float(e), err_pt2=float(err),
               e_pt2_corr=float(e) - float(umf.e_tot), e_guide=float(af.guide_e_tot),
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
