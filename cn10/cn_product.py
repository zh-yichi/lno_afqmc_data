"""
UHF and UCISD guided AFQMC/pt2CCSD of N non-interacting CN radicals in the high spin state
2S = N (every monomer spin up), built as a product of one CN, with the probe of the importance
sampling (AfqmcMixed(probe=True)): the force bias, the phase of the phaseless constraint and
the importance function. The CN version of ../cisd_guide/n2_sc/n2_product_probe.py.

One CN doublet (R_CN Angstrom, STO-6G, density fitting) is solved once: UHF (second order SCF,
followed to a stable solution), UCCSD with the two 1s cores frozen, and FCI of the same frozen
core hamiltonian in the same density fitted integrals, which is the reference. The hamiltonian
of the N molecules is built from the monomer, H = sum_a H_a: the core hamiltonian, the overlap
and the density fitting tensor are block diagonal copies of the monomer ones and the nuclear
repulsion is N times the monomer one, so the molecules do not interact at all and no integral
of the N molecules is computed. The system of N molecules is NOT solved again. Its UHF
determinant is the product of the monomer ones (the alpha and the beta orbitals of every
monomer, localized on it; N alpha electrons more than beta ones) and its UCCSD amplitudes are
the monomer amplitudes on the diagonal blocks, T = sum_a T_a. The pyscf UHF and UCCSD objects
of the N molecules are filled with these and handed to trot. In each spin the orbitals are
ordered as: the core orbitals of all the monomers, their active occupied orbitals, their
virtual orbitals, so that the frozen core is the first 2N alpha and the first 2N beta orbitals.

For every N and every guide (uhf, ucisd) there is ONE propagation, measured against the
pt2CCSD trial (upt2ccsd_bar).

    python -u cn_product.py run N GUIDE      one calculation -> results_product/N<N>_<GUIDE>.json (+ .npz,
                                             the sampling blocks)
    python -u cn_product.py worker           the calculations not done yet, one after the other,
                                             then the table (see submit_cn_product.sh)
    python -u cn_product.py collect          the table of all the finished calculations

All the settings are the constants below; nothing is read from the environment.

The walkers of a calculation are sharded over all the GPUs the process sees
(trot.sharding.make_data_mesh, kernel(mesh=mesh)); N_WALKERS has to be divisible by their
number. The calculations are independent: a finished one (its .json exists) is skipped, so a
resubmission continues with the ones that are left.
"""

import json
import os
import sys
import time

# XLA's Triton GEMM emitter fails to tile the real float32 products of meas/ucisd_uh.py on
# jaxlib 0.8.x ("Couldn't find output tile sizes"); cuBLAS does not. Before any JAX import.
os.environ["XLA_FLAGS"] = "--xla_gpu_enable_triton_gemm=false " + os.environ.get("XLA_FLAGS", "")

import numpy as np

NS = [1, 3, 5, 8, 12, 16, 20]  # numbers of CN
GUIDES = ["uhf", "ucisd"]
R_CN = 1.17  # C-N bond length (A)
DIST = 100.0  # A, between the molecules: only the geometry of the pyscf Mole object
BASIS = "sto6g"
NCORE1 = 2  # frozen 1s orbitals of one CN (C 1s, N 1s), in each spin
N_WALKERS = 300
N_BLOCKS = 2000  # AFQMC sampling blocks
TAU_EQL = 50.0  # AFQMC equilibration time
TRIAL = "upt2ccsd_bar"
# Outlier handling on the single walker level. "clamp": a walker whose guide local energy is
# further than sqrt(2/dt) from the running energy estimate keeps its weight, its guide energy
# is replaced by that estimate and its trial samples by the block average over the other walkers
MIXED_OUTLIER = "clamp"
CHECK_CC_MAX_N = 20  # up to this N the product amplitudes are checked to be a converged UCCSD solution
HERE = os.path.dirname(os.path.abspath(__file__))
OUTDIR = os.path.join(HERE, "results_product")


def seed_of(n, guide):
    return 9000 + 10 * n + ("uhf", "ucisd").index(guide)


# ------------------------------------------------------------------ the product system
def monomer():
    """Stable UHF, frozen core UCCSD and frozen core FCI (the reference) of one CN doublet."""
    from pyscf import cc, fci, gto, lib, scf

    mol = gto.M(atom=[("C", (0.0, 0.0, 0.0)), ("N", (0.0, 0.0, R_CN))], basis=BASIS, unit="angstrom",
                spin=1, verbose=0)
    mf = scf.UHF(mol).density_fit()
    mf.conv_tol = 1e-12
    # second order SCF: DIIS does not converge (degenerate pi orbitals in the minimal basis)
    so = mf.newton()
    so.kernel()
    for _ in range(10):  # follow the internal instability until the solution is stable
        mo_new = so.stability()[0]
        if all(np.allclose(a, b) for a, b in zip(mo_new, so.mo_coeff)):
            break
        so.kernel(so.make_rdm1(mo_new, so.mo_occ))
    else:
        raise RuntimeError("UHF of one CN still unstable after 10 restarts")
    assert so.converged
    # the plain DF-UHF object with the converged orbitals
    mf.mo_coeff, mf.mo_energy, mf.mo_occ, mf.e_tot, mf.converged = so.mo_coeff, so.mo_energy, so.mo_occ, so.e_tot, True
    assert abs(mf.energy_tot(mf.make_rdm1()) - mf.e_tot) < 1e-9
    for occ in mf.mo_occ:  # the occupied orbitals first, as product() takes them
        nocc = int(np.count_nonzero(occ > 0))
        assert np.all(occ[:nocc] > 0) and np.all(occ[nocc:] == 0)

    mycc = cc.CCSD(mf, frozen=NCORE1)
    mycc.conv_tol, mycc.conv_tol_normt, mycc.max_cycle, mycc.verbose = 1e-11, 1e-9, 500, 0
    mycc.kernel()
    assert mycc.converged, "UCCSD of one CN not converged"

    # FCI of the frozen core hamiltonian (the lowest NCORE1 alpha and beta UHF orbitals frozen)
    # in the density fitted integrals
    h_ao = mf.get_hcore()
    dm_core = [c[:, :NCORE1] @ c[:, :NCORE1].T for c in mf.mo_coeff]
    v_core = mf.get_veff(mol, np.array(dm_core))
    e_core = mol.energy_nuc() + sum(np.einsum("ij,ji->", d, h_ao + 0.5 * v) for d, v in zip(dm_core, v_core))
    c_act = [c[:, NCORE1:] for c in mf.mo_coeff]
    h1 = [c.T @ (h_ao + v) @ c for c, v in zip(c_act, v_core)]
    cderi = lib.unpack_tril(mf.with_df._cderi)
    la, lb = (np.einsum("Lpq,pi,qj->Lij", cderi, c, c) for c in c_act)
    eri = (np.einsum("Lij,Lkl->ijkl", la, la), np.einsum("Lij,Lkl->ijkl", la, lb), np.einsum("Lij,Lkl->ijkl", lb, lb))
    norb = c_act[0].shape[1]
    nelec = (mol.nelec[0] - NCORE1, mol.nelec[1] - NCORE1)
    solver = fci.direct_uhf.FCI()
    solver.conv_tol = 1e-12
    e_fci = solver.kernel(h1, eri, norb, nelec, ecore=e_core)[0]
    return mf, mycc, float(e_fci - mf.e_tot)


def product(n, mf1, cc1):
    """
    The pyscf UHF and UCCSD objects of n CN in the high spin state 2S = n, filled with the
    product of the monomer solutions; no SCF and no CC iteration on the n molecules.

    Orbitals of each spin: the core orbitals of monomers 0..n-1, then their active occupied
    orbitals, then their virtual orbitals, each one localized on its monomer. Amplitudes:
    t1 and t2 of the monomer (every spin block) on the blocks with all the indices on the
    same monomer, zero elsewhere (the indices of the amplitudes do not include the frozen core).
    """
    from pyscf import cc, gto, scf

    atoms = []
    for k in range(n):
        atoms += [("C", (k * DIST, 0.0, 0.0)), ("N", (k * DIST, 0.0, R_CN))]
    mol = gto.M(atom=atoms, basis=BASIS, unit="angstrom", spin=n, verbose=0)  # 2S = n: all the monomers spin up

    nao1 = mf1.mo_coeff[0].shape[0]
    nao = n * nao1
    nc1 = NCORE1
    mo_coeff, mo_energy, mo_occ = [], [], []
    occ_idx, vir_idx = [], []  # per spin: the active occupied / the virtual orbitals of every monomer
    for s in (0, 1):
        c1, e1 = np.asarray(mf1.mo_coeff[s]), np.asarray(mf1.mo_energy[s])
        nocc1 = int(np.count_nonzero(mf1.mo_occ[s] > 0))  # with the core
        no1, nv1 = nocc1 - nc1, c1.shape[1] - nocc1
        ncore, nocc, nvir = n * nc1, n * no1, n * nv1
        core = [np.arange(k * nc1, (k + 1) * nc1) for k in range(n)]
        occ = [np.arange(k * no1, (k + 1) * no1) for k in range(n)]  # within the active occupied orbitals
        vir = [np.arange(k * nv1, (k + 1) * nv1) for k in range(n)]  # within the virtual orbitals
        c = np.zeros((nao, ncore + nocc + nvir))
        e = np.zeros(ncore + nocc + nvir)
        for k in range(n):
            ao = slice(k * nao1, (k + 1) * nao1)
            c[ao, core[k]] = c1[:, :nc1]
            c[ao, ncore + occ[k]] = c1[:, nc1:nocc1]
            c[ao, ncore + nocc + vir[k]] = c1[:, nocc1:]
            e[core[k]] = e1[:nc1]
            e[ncore + occ[k]] = e1[nc1:nocc1]
            e[ncore + nocc + vir[k]] = e1[nocc1:]
        mo_coeff.append(c)
        mo_energy.append(e)
        mo_occ.append(np.array([1.0] * (ncore + nocc) + [0.0] * nvir))
        occ_idx.append(occ)
        vir_idx.append(vir)
    ncore = n * nc1

    # H = sum_a H_a: block diagonal copies of the monomer's core hamiltonian, overlap and
    # density fitting tensor (packed lower triangle), and n times its nuclear repulsion
    mf = scf.UHF(mol).density_fit()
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
    mf.mo_coeff = np.array(mo_coeff)
    mf.mo_energy = np.array(mo_energy)
    mf.mo_occ = np.array(mo_occ)
    mf.converged = True
    assert tuple(int(x.sum()) for x in mf.mo_occ) == mol.nelec, "the product determinant is not the 2S = n state"
    # the energy of the product determinant, from one Fock build: n times the monomer's
    dm = mf.make_rdm1()
    mf.e_tot = float(mf.energy_tot(dm))
    assert abs(mf.e_tot - n * mf1.e_tot) < 1e-8 * n, mf.e_tot - n * mf1.e_tot
    # the product determinant is a converged SCF solution of the n molecules: the occupied-virtual
    # blocks of its Fock matrices (the orbital gradient) vanish. One Fock build, at every n.
    fock = mf.get_fock(dm=dm)
    scf_grad = 0.0
    for s in (0, 1):
        c, nocc_s = mf.mo_coeff[s], int(mf.mo_occ[s].sum())
        assert abs(c.T @ ovlp @ c - np.eye(c.shape[1])).max() < 1e-10
        scf_grad = max(scf_grad, float(abs((c.T @ fock[s] @ c)[:nocc_s, nocc_s:]).max()))
    assert scf_grad < 1e-6, scf_grad

    (oa, ob), (va, vb) = occ_idx, vir_idx
    noa, nob, nva, nvb = n * len(oa[0]), n * len(ob[0]), n * len(va[0]), n * len(vb[0])
    t1a, t1b = np.zeros((noa, nva)), np.zeros((nob, nvb))
    t2aa, t2ab, t2bb = np.zeros((noa, noa, nva, nva)), np.zeros((noa, nob, nva, nvb)), np.zeros((nob, nob, nvb, nvb))
    for k in range(n):
        t1a[np.ix_(oa[k], va[k])] = cc1.t1[0]
        t1b[np.ix_(ob[k], vb[k])] = cc1.t1[1]
        t2aa[np.ix_(oa[k], oa[k], va[k], va[k])] = cc1.t2[0]
        t2ab[np.ix_(oa[k], ob[k], va[k], vb[k])] = cc1.t2[1]
        t2bb[np.ix_(ob[k], ob[k], vb[k], vb[k])] = cc1.t2[2]
    mycc = cc.CCSD(mf, frozen=ncore)
    mycc.verbose = 0
    mycc.t1, mycc.t2 = (t1a, t1b), (t2aa, t2ab, t2bb)
    mycc.e_corr = n * float(cc1.e_corr)
    mycc.converged = True
    cc_resid = None
    if n <= CHECK_CC_MAX_N:
        # the product amplitudes are a converged UCCSD solution of the n molecules: one UCCSD
        # iteration leaves them unchanged, and the energy expression gives n times the monomer's
        eris = mycc.ao2mo()
        e = float(mycc.energy(mycc.t1, mycc.t2, eris))
        assert abs(e - mycc.e_corr) < 1e-8 * n, e - mycc.e_corr
        t1_new, t2_new = mycc.update_amps(mycc.t1, mycc.t2, eris)
        cc_resid = float(max(abs(x - y).max() for x, y in zip(t1_new + t2_new, mycc.t1 + mycc.t2)))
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
    assert N_WALKERS % n_gpu == 0, f"n_walkers={N_WALKERS} is not divisible by {n_gpu} devices"
    mesh = make_data_mesh()

    os.makedirs(OUTDIR, exist_ok=True)
    tag = f"N{n}_{guide}"
    t0 = time.time()
    mf1, cc1, e_fci1 = monomer()
    s2_1 = float(mf1.spin_square()[0])
    mf, mycc = product(n, mf1, cc1)
    t1_max = float(max(abs(t).max() for t in cc1.t1))
    t2_max = float(max(abs(t).max() for t in cc1.t2))
    print(f"[{tag}] one CN at {R_CN} A: E(UHF) = {mf1.e_tot:.10f}  <S^2> = {s2_1:.4f}  E_corr(CCSD) = {cc1.e_corr:.10f}  "
          f"E_corr(FCI) = {e_fci1:.10f}  max|t1| = {t1_max:.3f}  max|t2| = {t2_max:.3f}")
    print(f"[{tag}] product of {n}, 2S = {mf.mol.spin}, nelec = {mf.mol.nelec}: E(UHF) = {mf.e_tot:.10f}  "
          f"E_corr(CCSD) = {mycc.e_corr:.10f}  built in {time.time() - t0:.1f} s")
    chk = mf.product_checks
    print(f"[{tag}] convergence of the product state: max |F_ov| = {chk['scf_grad_max']:.1e}  UCCSD max |t(new) - t| = "
          + ("not checked (N > CHECK_CC_MAX_N)" if chk["cc_resid_max"] is None else f"{chk['cc_resid_max']:.1e}"), flush=True)

    seed = seed_of(n, guide)
    af = AfqmcMixed(mycc, guide=guide, trial=TRIAL, seed=seed, n_walkers=N_WALKERS, n_blocks=N_BLOCKS,
                    tau_eql=TAU_EQL, mixed_precision=True, probe=True)
    af.mixed_outlier = MIXED_OUTLIER
    e_pt2, err_pt2 = af.kernel(mesh=mesh)
    res = af.qmc_result
    # <T|phi>/<G|phi> averaged with the walker weights over the sampling blocks kept by the analysis
    wp = np.asarray(res.trial_block_weights)
    w = np.asarray(res.guide_block_weights)[-len(wp):]
    keep = np.asarray(res.trial_block_keep_mask, dtype=bool)

    def per_monomer(e):
        return 1e3 * ((float(e) - mf.e_tot) / n - e_fci1)

    out = dict(
        n=n, spin=int(mf.mol.spin), guide=guide, trial=TRIAL, seed=seed, n_devices=n_gpu, density_fit=True, r_cn=R_CN,
        basis=BASIS, ncore_monomer=NCORE1, n_walkers=N_WALKERS, n_blocks=N_BLOCKS, tau_eql=TAU_EQL,
        mixed_precision=True, mixed_outlier=MIXED_OUTLIER,
        e_uhf=mf.e_tot, e_ccsd_corr=float(mycc.e_corr), e_fci_corr=n * e_fci1,
        e_uhf_monomer=float(mf1.e_tot), s2_uhf_monomer=s2_1, e_ccsd_corr_monomer=float(cc1.e_corr),
        e_fci_corr_monomer=e_fci1, t1_max=t1_max, t2_max=t2_max, **mf.product_checks,
        e_pt2=float(e_pt2), err_pt2=float(err_pt2), e_pt2_corr=float(e_pt2) - mf.e_tot,
        e_guide=float(af.guide_e_tot), err_guide=float(af.guide_e_err), e_guide_corr=float(af.guide_e_tot) - mf.e_tot,
        pt2_error_per_monomer_mha=per_monomer(e_pt2), pt2_err_per_monomer_mha=1e3 * float(err_pt2) / n,
        guide_error_per_monomer_mha=per_monomer(af.guide_e_tot), guide_err_per_monomer_mha=1e3 * float(af.guide_e_err) / n,
        ovlp_ratio=float((wp[keep].sum() / w[keep].sum()).real), n_blocks_kept=int(keep.sum()),
        nodes_total=int(res.final_state.node_encounters), wall_s=time.time() - t0,
    )
    # the probe of the importance sampling: averages over the sampling, (mean, error or None)
    for key, (mu, se) in af.probe_means.items():
        out[key], out[key + "_err"] = mu, se
    out["one_minus_cos_theta"] = 1.0 - out["probe_cos_theta"]

    # the sampling blocks, for another analysis later
    np.savez_compressed(
        os.path.join(OUTDIR, tag + ".npz"),
        h0=np.real(af.job.ham_data.h0), trial_block_weights=wp, trial_block_keep_mask=keep,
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
    print(f"[{tag}] AFQMC/pt2CCSD E = {out['e_pt2']:.6f} +/- {out['err_pt2']:.6f}  error per monomer = "
          f"{out['pt2_error_per_monomer_mha']:.3f} +/- {out['pt2_err_per_monomer_mha']:.3f} mHa  "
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
    collect()


def collect():
    runs = {}
    for n in sorted(NS):
        for guide in GUIDES:
            path = os.path.join(OUTDIR, f"N{n}_{guide}.json")
            if os.path.exists(path):
                with open(path) as f:
                    runs[f"N{n}_{guide}"] = json.load(f)
    with open(os.path.join(OUTDIR, "summary.json"), "w") as f:
        json.dump(runs, f, indent=1)
    lines = [f"N non-interacting CN at {R_CN} A, high spin 2S = N, {BASIS}, frozen core, 1 sigma.",
             "Total energies in Ha; errors of the correlation energy with respect to FCI per monomer in mHa.",
             "Force bias with the mean field part subtracted; 1-cos(theta), ln|I| and var ln|I| per monomer.", "",
             f"{'N':>4s}{'guide':>7s}{'E(UHF)':>16s}{'E(AFQMC/pt2CCSD)':>28s}{'E(FCI)':>16s}{'pt2CCSD error/N':>20s}"
             f"{'guide error/N':>20s}{'<T|phi>/<G|phi>':>17s}{'nodes':>7s}{'rms fb':>9s}{'<|fb|>':>9s}{'(1-cos)/N':>12s}"
             f"{'ln|I|/N':>12s}{'var/N':>12s}{'wall (s)':>10s}"]
    for o in runs.values():
        n = o["n"]
        lines.append(
            f"{o['n']:>4d}{o['guide']:>7s}{o['e_uhf']:>16.6f}{o['e_pt2']:>16.6f} +/- {o['err_pt2']:.6f}"
            f"{o['e_uhf'] + o['e_fci_corr']:>16.6f}"
            f"{o['pt2_error_per_monomer_mha']:>11.3f} +/- {o['pt2_err_per_monomer_mha']:.3f}"
            f"{o['guide_error_per_monomer_mha']:>11.3f} +/- {o['guide_err_per_monomer_mha']:.3f}"
            f"{o['ovlp_ratio']:>17.6f}{o['nodes_total']:>7d}{o['probe_fb_rms']:>9.4f}{o['probe_fb_norm']:>9.4f}"
            f"{o['one_minus_cos_theta'] / n:>12.3e}{o['probe_ln_imp'] / n:>12.3e}{o['probe_var_ln_imp'] / n:>12.3e}"
            f"{o['wall_s']:>10.0f}")
    missing = [f"N{n}_{g}" for n in sorted(NS) for g in GUIDES if f"N{n}_{g}" not in runs]
    if missing:
        lines += ["", "not done: " + " ".join(missing)]
    text = "\n".join(lines)
    with open(os.path.join(OUTDIR, "summary.txt"), "w") as f:
        f.write(text + "\n")
    print(text)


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
