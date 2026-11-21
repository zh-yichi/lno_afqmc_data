"""
HF and CISD guided AFQMC/pt2CCSD of N non-interacting N2 built as a product of one N2, with
the probe of the importance sampling (AfqmcMixed(probe=True)): the force bias, the phase of
the phaseless constraint and the importance function. The N2 version of
../h2_sc/h2_product_probe.py.

One N2 (R_NN bohr, STO-6G, density fitting, restricted solution) is solved once: RHF, RCCSD
with the two 1s cores frozen, and FCI of the same frozen core hamiltonian in the same
density fitted integrals, which is the reference. The hamiltonian of the N molecules is
built from the monomer, H = sum_a H_a: the core hamiltonian, the overlap and the density
fitting tensor are block diagonal copies of the monomer ones and the nuclear repulsion is
N times the monomer one, so the molecules do not interact at all and no integral of the N
molecules is computed. The system of N molecules is NOT solved again. Its RHF determinant
is the product of the monomer ones (the orbitals of every monomer, localized on it) and its
CCSD amplitudes are the monomer amplitudes on the diagonal blocks, T = sum_a T_a. The pyscf
RHF and CCSD objects of the N molecules are filled with these and handed to trot. The
orbitals are ordered as: the core orbitals of all the monomers, their active occupied
orbitals, their virtual orbitals, so that the frozen core is the first 2N orbitals.

For every N and every guide (rhf, cisd) there is ONE propagation, measured against the
pt2CCSD trial. Unlike H2, T1 of N2 does not vanish, so AFQMC/HF cannot be read from the
pt2CCSD measurement; with SEPARATE_HF=1 it is run on its own with trial="rhf" and the same
seed (the same walk).

    python -u n2_product_probe.py run N GUIDE      one calculation -> <OUTDIR>/N<N>_<GUIDE>.json (+ .npz)
    python -u n2_product_probe.py worker           runs the calculations not done yet, one after
                                                   the other (see submit_n2_probe.sh)
    python -u n2_product_probe.py collect          the table of all the finished calculations

Environment variables (defaults): NS ("1 3 5 10 15 20 25"), GUIDES ("rhf cisd"), R_NN (2.4),
DIST (200), N_WALKERS (300), N_BLOCKS (2000), TAU_EQL (50), OUTDIR (results_n),
SEPARATE_HF (0), CHECK_CC_MAX_N (25: up to this N the product amplitudes are checked to be
a converged CCSD solution of the N molecules, by one CCSD iteration; the SCF convergence of
the product determinant is checked at every N).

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

R_NN = float(os.environ.get("R_NN", 2.4))  # bohr
DIST = float(os.environ.get("DIST", 200.0))  # bohr, only the geometry of the pyscf Mole object
BASIS = "sto6g"
NCORE1 = 2  # frozen 1s orbitals of one N2
NS = [int(n) for n in os.environ.get("NS", "1 3 5 10 15 20 25").split()]
GUIDES = os.environ.get("GUIDES", "rhf cisd").split()
QMC = dict(n_walkers=int(os.environ.get("N_WALKERS", 300)), n_blocks=int(os.environ.get("N_BLOCKS", 2000)),
           tau_eql=float(os.environ.get("TAU_EQL", 50)), mixed_precision=True)
MIXED_OUTLIER = "none"  # no per walker outlier handling
OUTDIR = os.environ.get("OUTDIR", "results_n")
SEPARATE_HF = os.environ.get("SEPARATE_HF", "0") == "1"
CHECK_CC_MAX_N = int(os.environ.get("CHECK_CC_MAX_N", 25))


def seed_of(n, guide):
    return 5000 + 10 * n + ("rhf", "cisd").index(guide)


# ------------------------------------------------------------------ the product system
def monomer():
    """RHF, frozen core RCCSD and frozen core FCI (the reference) of one N2, restricted solution."""
    from pyscf import cc, fci, gto, lib, scf

    mol = gto.M(atom=[("N", (0.0, 0.0, -R_NN / 2)), ("N", (0.0, 0.0, R_NN / 2))], basis=BASIS,
                unit="Bohr", verbose=0)
    mf = scf.RHF(mol).density_fit()
    mf.conv_tol = 1e-12
    mf.kernel()
    assert mf.converged
    # internal (RHF -> RHF) stability only: the calculation is spin restricted by design
    mo_new = mf.stability(internal=True, external=False)[0]
    assert np.allclose(mo_new, mf.mo_coeff), "the RHF solution of one N2 is not stable within RHF"
    mycc = cc.CCSD(mf, frozen=NCORE1)
    mycc.conv_tol, mycc.conv_tol_normt, mycc.max_cycle, mycc.verbose = 1e-11, 1e-9, 500, 0
    mycc.kernel()
    assert mycc.converged

    # FCI of the frozen core hamiltonian in the density fitted integrals, the singlet ground state
    c = mf.mo_coeff
    c_core, c_act = c[:, :NCORE1], c[:, NCORE1:]
    dm_core = 2.0 * c_core @ c_core.T
    vhf_core = mf.get_veff(mol, dm_core)
    h_ao = mf.get_hcore()
    e_core = mol.energy_nuc() + np.einsum("ij,ji->", dm_core, h_ao) + 0.5 * np.einsum("ij,ji->", dm_core, vhf_core)
    h1 = c_act.T @ (h_ao + vhf_core) @ c_act
    l_mo = np.einsum("lpq,pi,qj->lij", lib.unpack_tril(mf.with_df._cderi), c_act, c_act)
    eri = np.einsum("lij,lkm->ijkm", l_mo, l_mo)
    nact, nelec = c_act.shape[1], mol.nelectron - 2 * NCORE1
    solver = fci.addons.fix_spin_(fci.direct_spin1.FCI(), ss=0)
    solver.conv_tol = 1e-12
    e_fci = solver.kernel(h1, eri, nact, nelec, ecore=e_core)[0]
    # the same integrals give back the RHF energy
    o = slice(0, nelec // 2)
    e_chk = e_core + 2 * np.trace(h1[o, o]) + 2 * np.einsum("iijj->", eri[o, o, o, o]) - np.einsum("ijji->", eri[o, o, o, o])
    assert abs(e_chk - mf.e_tot) < 1e-8, (e_chk, mf.e_tot)
    return mf, mycc, float(e_fci - mf.e_tot)


def product(n, mf1, cc1):
    """
    The pyscf RHF and CCSD objects of n N2, filled with the product of the monomer
    solutions; no SCF and no CC iteration on the n molecules.

    Orbitals: the core orbitals of monomers 0..n-1, then their active occupied orbitals,
    then their virtual orbitals, each one localized on its monomer. Amplitudes: t1[i,a] and
    t2[i,j,a,b] of the monomer on the blocks with all the indices on the same monomer, zero
    elsewhere (the indices of the amplitudes do not include the frozen core).
    """
    from pyscf import cc, gto, scf

    atoms = []
    for k in range(n):
        atoms += [("N", (k * DIST, 0.0, -R_NN / 2)), ("N", (k * DIST, 0.0, R_NN / 2))]
    mol = gto.M(atom=atoms, basis=BASIS, unit="Bohr", verbose=0)

    c1 = np.asarray(mf1.mo_coeff)
    e1 = np.asarray(mf1.mo_energy)
    nao1 = c1.shape[0]
    nocc1 = int(np.count_nonzero(mf1.mo_occ > 0))  # with the core
    nc1, no1, nv1 = NCORE1, nocc1 - NCORE1, c1.shape[1] - nocc1
    ncore, nocc, nvir = n * nc1, n * no1, n * nv1
    core = [np.arange(k * nc1, (k + 1) * nc1) for k in range(n)]  # core orbitals of monomer k
    occ = [np.arange(k * no1, (k + 1) * no1) for k in range(n)]  # its active occupied orbitals (within these)
    vir = [np.arange(k * nv1, (k + 1) * nv1) for k in range(n)]  # its virtual orbitals (within the virtuals)

    nmo = ncore + nocc + nvir
    mo_coeff = np.zeros((n * nao1, nmo))
    mo_energy = np.zeros(nmo)
    for k in range(n):
        ao = slice(k * nao1, (k + 1) * nao1)
        mo_coeff[ao, core[k]] = c1[:, :nc1]
        mo_coeff[ao, ncore + occ[k]] = c1[:, nc1:nocc1]
        mo_coeff[ao, ncore + nocc + vir[k]] = c1[:, nocc1:]
        mo_energy[core[k]] = e1[:nc1]
        mo_energy[ncore + occ[k]] = e1[nc1:nocc1]
        mo_energy[ncore + nocc + vir[k]] = e1[nocc1:]

    # H = sum_a H_a: block diagonal copies of the monomer's core hamiltonian, overlap and
    # density fitting tensor (packed lower triangle), and n times its nuclear repulsion
    mf = scf.RHF(mol).density_fit()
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
    mf.mo_occ = np.array([2.0] * (ncore + nocc) + [0.0] * nvir)
    mf.converged = True
    # the energy of the product determinant, from one Fock build: N times the monomer's
    mf.e_tot = float(mf.energy_tot(mf.make_rdm1()))
    assert abs(mf.e_tot - n * mf1.e_tot) < 1e-8 * n, mf.e_tot - n * mf1.e_tot
    assert abs(mo_coeff.T @ ovlp @ mo_coeff - np.eye(nmo)).max() < 1e-10
    # the product determinant is a converged SCF solution of the n molecules: the occupied-virtual
    # block of its Fock matrix (the orbital gradient) vanishes. One Fock build, at every n.
    fock = mo_coeff.T @ mf.get_fock(dm=mf.make_rdm1()) @ mo_coeff
    scf_grad = float(abs(fock[: ncore + nocc, ncore + nocc :]).max())
    assert scf_grad < 1e-7, scf_grad

    t1 = np.zeros((nocc, nvir))
    t2 = np.zeros((nocc, nocc, nvir, nvir))
    for k in range(n):
        t1[np.ix_(occ[k], vir[k])] = cc1.t1
        t2[np.ix_(occ[k], occ[k], vir[k], vir[k])] = cc1.t2
    mycc = cc.CCSD(mf, frozen=ncore)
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
    mf1, cc1, e_fci1 = monomer()
    mf, mycc = product(n, mf1, cc1)
    print(f"[{tag}] one N2 at {R_NN} bohr: E(RHF) = {mf1.e_tot:.10f}  E_corr(CCSD) = {cc1.e_corr:.10f}  "
          f"E_corr(FCI) = {e_fci1:.10f}  max|t1| = {abs(cc1.t1).max():.1e}  max|t2| = {abs(cc1.t2).max():.3f}")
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

    def per_monomer(e):
        return 1e3 * ((float(e) - mf.e_tot) / n - e_fci1)

    out = dict(
        n=n, guide=guide, seed=seed, nchol=nchol, n_devices=n_gpu, density_fit=True, r_nn=R_NN, dist=DIST, basis=BASIS,
        ncore_monomer=NCORE1, **QMC,
        e_rhf=mf.e_tot, e_fci_corr=n * e_fci1, e_rhf_monomer=float(mf1.e_tot), e_fci_corr_monomer=e_fci1,
        e_ccsd_corr_monomer=float(cc1.e_corr), **mf.product_checks,
        t1_max=float(abs(cc1.t1).max()), t2_max=float(abs(cc1.t2).max()),
        norm_c2_monomer=float(2 * (cc1.t2**2).sum() - np.einsum("jiab,ijab", cc1.t2, cc1.t2)),
        e_pt2=float(e_pt2), err_pt2=float(err_pt2), e_pt2_corr=float(e_pt2) - mf.e_tot,
        e_guide=float(af.guide_e_tot), err_guide=float(af.guide_e_err),
        pt2_error_per_monomer_mha=per_monomer(e_pt2), pt2_err_per_monomer_mha=1e3 * float(err_pt2) / n,
        nodes_total=int(res.final_state.node_encounters), wall_pt2_s=wall_pt2,
    )
    if SEPARATE_HF:
        # AFQMC/HF on its own, the same walk (same guide and seed) measured with the RHF trial
        af_hf = AfqmcMixed(mycc, guide=guide, trial="rhf", seed=seed, **QMC)
        af_hf.mixed_outlier = MIXED_OUTLIER
        e_hf, err_hf = af_hf.kernel(mesh=mesh)
        out.update(e_hf=float(e_hf), err_hf=float(err_hf), e_hf_corr=float(e_hf) - mf.e_tot,
                   hf_error_per_monomer_mha=per_monomer(e_hf), hf_err_per_monomer_mha=1e3 * float(err_hf) / n)
    out["wall_s"] = time.time() - t0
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
          f"nodes = {out['nodes_total']}")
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
    print(f"N non-interacting N2 at {R_NN} bohr, {BASIS}, frozen core: errors with respect to FCI per monomer (mHa);")
    print("force bias with the mean field part subtracted; 1-cos, ln|I| and var ln|I| per monomer\n")
    print(f"{'N':>4s}{'guide':>6s}{'AFQMC/pt2CCSD':>18s}{'AFQMC/HF':>18s}{'nodes':>7s}{'/N':>7s}{'rms fb':>9s}"
          f"{'<|fb|>':>9s}{'(1-cos)/N':>12s}{'ln|I|/N':>12s}{'var/N':>12s}{'wall (s)':>10s}")
    for o in runs.values():
        n = o["n"]
        hf = f"{o['hf_error_per_monomer_mha']:>9.3f} +/- {o['hf_err_per_monomer_mha']:.3f}" if "e_hf" in o else f"{'-':>18s}"
        print(f"{n:>4d}{o['guide']:>6s}"
              f"{o['pt2_error_per_monomer_mha']:>9.3f} +/- {o['pt2_err_per_monomer_mha']:.3f}{hf}"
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
