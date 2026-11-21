"""
HF and CISD guided AFQMC of N non-interacting H2 built as a product of one H2, with the
probe of the importance sampling (AfqmcMixed(probe=True)): the force bias, the phase of
the phaseless constraint and the importance function.

One H2 (R_HH bohr, STO-6G, restricted solution) is solved once: RHF and CCSD, which is FCI
for two electrons. With DENSITY_FIT=1 (the default) the mean field is density fitted, and
CCSD and trot use the same density fitted integrals. The hamiltonian of the N molecules is
then built from the monomer as well, H = sum_a H_a: the core hamiltonian, the nuclear
repulsion and the density fitting tensor are block diagonal copies of the monomer ones, so
the molecules do not interact at all and no integral of the N molecules is computed. With
DENSITY_FIT=0 the integrals are the exact ones of the N molecules DIST apart (trot through
its own cholesky decomposition), where the interaction is negligible but not zero. The system of N molecules, DIST bohr apart, is NOT
solved again. Its RHF determinant is the product of the monomer ones (the occupied and the
virtual orbital of every monomer, localized on it) and its CCSD amplitudes are the monomer
amplitudes on the diagonal blocks, T = sum_a T_a, which is the exact wavefunction. The
pyscf RHF and CCSD objects of the N molecules are filled with these and handed to trot.

For every N and every guide (rhf, cisd) there is ONE propagation, measured against the
pt2CCSD trial. AFQMC/HF is taken from the same run: T1 of H2 in a minimal basis vanishes
by symmetry, so the bra of pt2CCSD is the RHF determinant and its component "electronic_0"
is the local energy of AFQMC/HF, with the same weights. (If max|T1| > T1_TOL, or with
SEPARATE_HF=1, AFQMC/HF is run on its own with trial="rhf" and the same seed.)

    python -u h2_product_probe.py run N GUIDE      one calculation -> results/N<N>_<GUIDE>.json (+ .npz)
    python -u h2_product_probe.py worker           runs the calculations not done yet, one after
                                                   the other (see submit_h2_probe.sh)
    python -u h2_product_probe.py collect          the table of all the finished calculations

Environment variables (defaults): NS ("1 5 10 20 40 60 80 100"), GUIDES ("rhf cisd"), R_HH (2.4),
DIST (200), N_WALKERS (300), N_BLOCKS (2000), TAU_EQL (50), OUTDIR (results),
DENSITY_FIT (1), SEPARATE_HF (0), CHECK_CC_MAX_N (100: up to this N the product amplitudes are checked
to be a converged CCSD solution of the N molecules, by one CCSD iteration; the SCF
convergence of the product determinant is checked at every N).

The walkers of a calculation are sharded over all the GPUs the process sees
(trot.sharding.make_data_mesh, kernel(mesh=mesh)); N_WALKERS has to be divisible by their
number. The calculations are independent: a finished one (its .json exists) is skipped, so a
resubmission continues with the ones that are left.
"""

import json
import os
import sys
import time

import numpy as np

R_HH = float(os.environ.get("R_HH", 2.4))  # bohr
DIST = float(os.environ.get("DIST", 200.0))  # bohr
BASIS = "sto6g"
NS = [int(n) for n in os.environ.get("NS", "1 5 10 20 40 60 80 100").split()]
GUIDES = os.environ.get("GUIDES", "rhf cisd").split()
QMC = dict(n_walkers=int(os.environ.get("N_WALKERS", 300)), n_blocks=int(os.environ.get("N_BLOCKS", 2000)),
           tau_eql=float(os.environ.get("TAU_EQL", 50)), mixed_precision=True)
MIXED_OUTLIER = "none"  # no per walker outlier handling
OUTDIR = os.environ.get("OUTDIR", "results")
SEPARATE_HF = os.environ.get("SEPARATE_HF", "0") == "1"
DENSITY_FIT = os.environ.get("DENSITY_FIT", "1") == "1"
CHECK_CC_MAX_N = int(os.environ.get("CHECK_CC_MAX_N", 100))
T1_TOL = 1e-8


def seed_of(n, guide):
    return 1000 + 10 * n + ("rhf", "cisd").index(guide)


# ------------------------------------------------------------------ the product system
def monomer():
    """RHF and CCSD (= FCI) of one H2, restricted solution."""
    from pyscf import cc, gto, scf

    mol = gto.M(atom=[("H", (0.0, 0.0, -R_HH / 2)), ("H", (0.0, 0.0, R_HH / 2))], basis=BASIS,
                unit="Bohr", verbose=0)
    mf = scf.RHF(mol).density_fit() if DENSITY_FIT else scf.RHF(mol)
    mf.conv_tol = 1e-12
    mf.kernel()
    assert mf.converged
    mycc = cc.CCSD(mf)
    mycc.conv_tol, mycc.conv_tol_normt, mycc.max_cycle, mycc.verbose = 1e-11, 1e-9, 500, 0
    mycc.kernel()
    assert mycc.converged
    return mf, mycc


def product(n, mf1, cc1):
    """
    The pyscf RHF and CCSD objects of n H2, filled with the product of the monomer
    solutions; no SCF and no CC iteration on the n molecules.

    Orbitals: the occupied orbitals of monomers 0..n-1, then their virtual orbitals,
    each one localized on its monomer. Amplitudes: t1[i,a] and t2[i,j,a,b] of the monomer
    on the blocks with all the indices on the same monomer, zero elsewhere.
    """
    from pyscf import cc, gto, scf

    atoms = []
    for k in range(n):
        atoms += [("H", (k * DIST, 0.0, -R_HH / 2)), ("H", (k * DIST, 0.0, R_HH / 2))]
    mol = gto.M(atom=atoms, basis=BASIS, unit="Bohr", verbose=0)

    c1 = np.asarray(mf1.mo_coeff)
    nao1 = c1.shape[0]
    no1 = int(np.count_nonzero(mf1.mo_occ > 0))
    nv1 = c1.shape[1] - no1
    nocc, nvir = n * no1, n * nv1
    occ = [np.arange(k * no1, (k + 1) * no1) for k in range(n)]  # occupied orbitals of monomer k
    vir = [np.arange(k * nv1, (k + 1) * nv1) for k in range(n)]  # its virtual orbitals (within the virtuals)

    mo_coeff = np.zeros((n * nao1, nocc + nvir))
    mo_energy = np.zeros(nocc + nvir)
    for k in range(n):
        ao = slice(k * nao1, (k + 1) * nao1)
        mo_coeff[ao, occ[k]] = c1[:, :no1]
        mo_coeff[ao, nocc + vir[k]] = c1[:, no1:]
        mo_energy[occ[k]] = mf1.mo_energy[:no1]
        mo_energy[nocc + vir[k]] = mf1.mo_energy[no1:]

    mf = scf.RHF(mol)
    if DENSITY_FIT:
        # H = sum_a H_a: block diagonal copies of the monomer's core hamiltonian, overlap and
        # density fitting tensor (packed lower triangle), and n times its nuclear repulsion
        mf = mf.density_fit()
        nao = n * nao1
        h1, s1, e_nuc1 = mf1.get_hcore(), mf1.get_ovlp(), float(mf1.energy_nuc())
        cderi1 = np.asarray(mf1.with_df._cderi)
        naux1 = cderi1.shape[0]
        p1, q1 = np.tril_indices(nao1)
        hcore, ovlp = np.zeros((nao, nao)), np.zeros((nao, nao))
        cderi = np.zeros((n * naux1, nao * (nao + 1) // 2))
        for k in range(n):
            ao = slice(k * nao1, (k + 1) * nao1)
            hcore[ao, ao], ovlp[ao, ao] = h1, s1
            pk, qk = p1 + k * nao1, q1 + k * nao1
            cderi[k * naux1 : (k + 1) * naux1, pk * (pk + 1) // 2 + qk] = cderi1
        mf.with_df._cderi = cderi
        mf.get_hcore = lambda *args, **kwargs: hcore
        mf.get_ovlp = lambda *args, **kwargs: ovlp
        mf.energy_nuc = lambda *args, **kwargs: n * e_nuc1
    mf.mo_coeff = mo_coeff
    mf.mo_energy = mo_energy
    mf.mo_occ = np.array([2.0] * nocc + [0.0] * nvir)
    mf.converged = True
    # the energy of the product determinant, from one Fock build: N times the monomer's
    mf.e_tot = float(mf.energy_tot(mf.make_rdm1()))
    assert abs(mf.e_tot - n * mf1.e_tot) < 1e-8 * n, mf.e_tot - n * mf1.e_tot
    s = mf.get_ovlp()
    assert abs(mo_coeff.T @ s @ mo_coeff - np.eye(nocc + nvir)).max() < 1e-10
    # the product determinant is a converged SCF solution of the n molecules: the occupied-virtual
    # block of its Fock matrix (the orbital gradient) vanishes. One Fock build, at every n.
    fock = mo_coeff.T @ mf.get_fock(dm=mf.make_rdm1()) @ mo_coeff
    scf_grad = float(abs(fock[:nocc, nocc:]).max())
    assert scf_grad < 1e-7, scf_grad

    t1 = np.zeros((nocc, nvir))
    t2 = np.zeros((nocc, nocc, nvir, nvir))
    for k in range(n):
        t1[np.ix_(occ[k], vir[k])] = cc1.t1
        t2[np.ix_(occ[k], occ[k], vir[k], vir[k])] = cc1.t2
    mycc = cc.CCSD(mf)
    mycc.verbose = 0
    mycc.t1, mycc.t2 = t1, t2
    mycc.e_corr = n * float(cc1.e_corr)
    mycc.converged = True
    cc_resid = None
    if n <= CHECK_CC_MAX_N:
        # the product amplitudes are a converged CCSD solution of the n molecules: one CCSD
        # iteration leaves them unchanged, and the energy expression gives n times the monomer's
        eris = mycc.ao2mo()
        e = float(mycc.energy(t1, t2, eris))
        assert abs(e - mycc.e_corr) < 1e-8 * n, e - mycc.e_corr
        t1_new, t2_new = mycc.update_amps(t1, t2, eris)
        cc_resid = float(max(abs(t1_new - t1).max(), abs(t2_new - t2).max()))
        assert cc_resid < 1e-6, cc_resid
    mf.product_checks = dict(scf_grad_max=scf_grad, cc_resid_max=cc_resid)
    return mf, mycc


# ------------------------------------------------------------------ one calculation
def hf_from_pt2(res, h0):
    """
    AFQMC/HF from the blocks of the pt2CCSD measurement: h0 + <electronic_0>, weighted with
    the block weights of the trial (see the module docstring), with the block outlier mask
    and the blocking analysis trot applies to a trial="rhf" run.
    """
    from trot.mixed import single_component_energy
    from trot.stat_utils import blocking_analysis_ratio, component_estimator_outlier_mask

    w = np.real(np.asarray(res.trial_block_weights)).astype(float)
    e_blk = float(np.real(h0)) + np.real(np.asarray(res.trial_block_components["electronic_0"]))
    _, keep = component_estimator_outlier_mask(h0, w, e_blk[:, None], single_component_energy, zeta=20.0)
    stats = blocking_analysis_ratio(e_blk[keep], w[keep], print_q=False)
    return float(stats["mu"]), float(stats["se_star"]), int((~keep).sum())


def run(n, guide):
    from trot import config

    config.configure_once()
    import jax

    from trot.afqmc import AfqmcMixed
    from trot.sharding import make_data_mesh

    # the walkers over all the devices of this process
    n_gpu = jax.local_device_count()
    print(f"JAX sees {n_gpu} device(s): {jax.devices()}", flush=True)
    assert QMC["n_walkers"] % n_gpu == 0, f"n_walkers={QMC['n_walkers']} is not divisible by {n_gpu} devices"
    mesh = make_data_mesh()

    os.makedirs(OUTDIR, exist_ok=True)
    tag = f"N{n}_{guide}"
    t0 = time.time()
    mf1, cc1 = monomer()
    e_fci1 = float(cc1.e_corr)
    t1_max = float(abs(cc1.t1).max())
    mf, mycc = product(n, mf1, cc1)
    print(f"[{tag}] one H2 at {R_HH} bohr: E(RHF) = {mf1.e_tot:.10f}  E_corr(FCI) = {e_fci1:.10f}  max|t1| = {t1_max:.1e}")
    print(f"[{tag}] product of {n}: E(RHF) = {mf.e_tot:.10f}  E_corr(CCSD) = {mycc.e_corr:.10f}  "
          f"built in {time.time() - t0:.1f} s")
    chk = mf.product_checks
    print(f"[{tag}] convergence of the product state: max |F_ov| = {chk['scf_grad_max']:.1e}  CCSD max |t(new) - t| = "
          + ("not checked (N > CHECK_CC_MAX_N)" if chk["cc_resid_max"] is None else f"{chk['cc_resid_max']:.1e}"), flush=True)

    seed = seed_of(n, guide)
    af = AfqmcMixed(mycc, guide=guide, trial="pt2ccsd", seed=seed, probe=True, **QMC)
    af.mixed_outlier = MIXED_OUTLIER
    e_pt2, err_pt2 = af.kernel(mesh=mesh)
    res = af.qmc_result
    wall_pt2 = time.time() - t0
    nchol = int(af.job.ham_data.nchol)
    h0 = af.job.ham_data.h0

    hf_separate = SEPARATE_HF or t1_max > T1_TOL
    if hf_separate:
        af_hf = AfqmcMixed(mycc, guide=guide, trial="rhf", seed=seed, **QMC)
        af_hf.mixed_outlier = MIXED_OUTLIER
        e_hf, err_hf = af_hf.kernel(mesh=mesh)
        hf_rejected = None
        # the two propagations are the same walk: the estimate from the pt2CCSD blocks is kept as a check
        e_hf_chk, err_hf_chk, _ = hf_from_pt2(res, h0)
    else:
        e_hf, err_hf, hf_rejected = hf_from_pt2(res, h0)
        e_hf_chk = err_hf_chk = None

    def per_monomer(e):
        return 1e3 * ((float(e) - mf.e_tot) / n - e_fci1)

    out = dict(
        n=n, guide=guide, seed=seed, nchol=nchol, n_devices=n_gpu, density_fit=DENSITY_FIT, r_hh=R_HH, dist=DIST, basis=BASIS, **QMC,
        e_rhf=mf.e_tot, e_fci_corr=n * e_fci1, e_rhf_monomer=float(mf1.e_tot), e_fci_corr_monomer=e_fci1,
        **mf.product_checks, t1_max=t1_max, norm_c2_monomer=float(2 * (cc1.t2**2).sum() - np.einsum("jiab,ijab", cc1.t2, cc1.t2)),
        e_pt2=float(e_pt2), err_pt2=float(err_pt2), e_pt2_corr=float(e_pt2) - mf.e_tot,
        e_hf=float(e_hf), err_hf=float(err_hf), e_hf_corr=float(e_hf) - mf.e_tot, hf_separate_run=hf_separate,
        hf_rejected_blocks=hf_rejected, e_hf_from_pt2_blocks=e_hf_chk, err_hf_from_pt2_blocks=err_hf_chk,
        e_guide=float(af.guide_e_tot), err_guide=float(af.guide_e_err),
        pt2_error_per_monomer_mha=per_monomer(e_pt2), pt2_err_per_monomer_mha=1e3 * float(err_pt2) / n,
        hf_error_per_monomer_mha=per_monomer(e_hf), hf_err_per_monomer_mha=1e3 * float(err_hf) / n,
        nodes_total=int(res.final_state.node_encounters), wall_pt2_s=wall_pt2, wall_s=time.time() - t0,
    )
    for key, (mu, se) in af.probe_means.items():
        out[key], out[key + "_err"] = mu, se
    out["one_minus_cos_theta"] = 1.0 - out["probe_cos_theta"]

    # the sampling blocks, for another analysis later
    np.savez_compressed(
        os.path.join(OUTDIR, tag + ".npz"),
        h0=np.real(h0), trial_block_weights=np.asarray(res.trial_block_weights),
        trial_block_keep_mask=np.asarray(res.trial_block_keep_mask),
        guide_block_energies=np.asarray(res.guide_block_energies),
        guide_block_weights=np.asarray(res.guide_block_weights),
        probe_block_weights=np.asarray(res.probe_block_weights),
        **{"trial_" + k: np.asarray(v) for k, v in res.trial_block_components.items()},
        **{k: np.asarray(v) for k, v in res.probe_blocks.items()},
    )
    tmp = os.path.join(OUTDIR, tag + ".json.tmp")
    with open(tmp, "w") as f:
        json.dump(out, f, indent=1)
    os.replace(tmp, os.path.join(OUTDIR, tag + ".json"))  # the .json marks the calculation as done
    print(f"[{tag}] AFQMC/pt2CCSD error per monomer = {out['pt2_error_per_monomer_mha']:.3f} +/- {out['pt2_err_per_monomer_mha']:.3f} mHa   "
          f"AFQMC/HF = {out['hf_error_per_monomer_mha']:.3f} +/- {out['hf_err_per_monomer_mha']:.3f} mHa   nodes = {out['nodes_total']}")
    print(f"[{tag}] rms fb per field = {out['probe_fb_rms']:.5f}  <|fb|> = {out['probe_fb_norm']:.5f}  "
          f"1-cos(theta) = {out['one_minus_cos_theta']:.4e}  ln|I| = {out['probe_ln_imp']:.4e}  "
          f"var ln|I| = {out['probe_var_ln_imp']:.4e}  wall = {out['wall_s']:.0f} s", flush=True)
    return out


# ------------------------------------------------------------------ worker and table
def worker():
    """Run the calculations that are not done, the small ones first, each in its own process."""
    import subprocess

    os.makedirs(OUTDIR, exist_ok=True)
    for n in sorted(NS):
        for guide in GUIDES:
            tag = f"N{n}_{guide}"
            if os.path.exists(os.path.join(OUTDIR, tag + ".json")):
                print(f"[worker] {tag} done already, skipped", flush=True)
                continue
            print(f"[worker] {tag} started {time.ctime()}", flush=True)
            with open(os.path.join(OUTDIR, tag + ".log"), "w") as log:
                status = subprocess.call([sys.executable, "-u", os.path.abspath(__file__), "run", str(n), guide],
                                         stdout=log, stderr=subprocess.STDOUT)
            print(f"[worker] {tag} "
                  f"{'finished' if status == 0 else f'FAILED (exit {status}), see {OUTDIR}/{tag}.log'} {time.ctime()}", flush=True)


def collect():
    runs = {}
    for n in sorted(NS):
        for guide in GUIDES:
            path = os.path.join(OUTDIR, f"N{n}_{guide}.json")
            if os.path.exists(path):
                runs[f"N{n}_{guide}"] = json.load(open(path))
    with open(os.path.join(OUTDIR, "summary.json"), "w") as f:
        json.dump(runs, f, indent=1)
    print(f"N non-interacting H2 at {R_HH} bohr, {BASIS}: errors with respect to FCI per monomer (mHa);")
    print("force bias with the mean field part subtracted; 1-cos, ln|I| and var ln|I| per monomer\n")
    print(f"{'N':>4s}{'guide':>6s}{'AFQMC/HF':>18s}{'AFQMC/pt2CCSD':>18s}{'nodes':>7s}{'/N':>7s}{'rms fb':>9s}"
          f"{'<|fb|>':>9s}{'(1-cos)/N':>12s}{'ln|I|/N':>12s}{'var/N':>12s}{'wall (s)':>10s}")
    for o in runs.values():
        n = o["n"]
        print(f"{n:>4d}{o['guide']:>6s}"
              f"{o['hf_error_per_monomer_mha']:>9.3f} +/- {o['hf_err_per_monomer_mha']:.3f}"
              f"{o['pt2_error_per_monomer_mha']:>9.3f} +/- {o['pt2_err_per_monomer_mha']:.3f}"
              f"{o['nodes_total']:>7d}{o['nodes_total'] / n:>7.1f}{o['probe_fb_rms']:>9.4f}{o['probe_fb_norm']:>9.4f}"
              f"{o['one_minus_cos_theta'] / n:>12.3e}{o['probe_ln_imp'] / n:>12.3e}{o['probe_var_ln_imp'] / n:>12.3e}"
              f"{o['wall_s']:>10.0f}")
    missing = [f"N{n}_{g}" for n in sorted(NS) for g in GUIDES if f"N{n}_{g}" not in runs]
    if missing:
        print("\nnot done:", " ".join(missing))


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "run":
        run(int(sys.argv[2]), sys.argv[3])
    elif mode == "worker":
        worker()
    elif mode == "collect":
        collect()
    else:
        sys.exit(__doc__)
