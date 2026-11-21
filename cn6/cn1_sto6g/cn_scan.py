"""
UHF and UCISD guided AFQMC/pt2CCSD of one CN radical along the bond length.

CN doublet at R Angstrom, STO-6G, density fitting, UHF (second order SCF) followed to a stable solution, the two
1s cores frozen. UCCSD gives the amplitudes of the pt2CCSD trial (upt2ccsd_bar) and of the
UCISD guide (AfqmcMixed). For every R and every guide (uhf, ucisd) there is one propagation,
measured against the pt2CCSD trial. The reference is FCI of the frozen core hamiltonian in the
same density fitted integrals.

    python -u cn_scan.py run R GUIDE     one calculation -> results/R<R>_<GUIDE>.json
    python -u cn_scan.py all             the calculations not done yet, each in its own process
    python -u cn_scan.py collect         the table of the finished calculations -> results/summary.txt

Environment variables (defaults): RS ("1.14 1.17 1.20"), GUIDES ("uhf ucisd"),
N_WALKERS (300), N_BLOCKS (2000), TAU_EQL (50), OUTDIR (results).
"""

import json
import os
import subprocess
import sys
import time

import numpy as np

BASIS = "sto6g"
RS = os.environ.get("RS", "1.14 1.17 1.20").split()
GUIDES = os.environ.get("GUIDES", "uhf ucisd").split()
QMC = dict(n_walkers=int(os.environ.get("N_WALKERS", 300)), n_blocks=int(os.environ.get("N_BLOCKS", 2000)),
           tau_eql=float(os.environ.get("TAU_EQL", 50)), mixed_precision=True)
TRIAL = "upt2ccsd_bar"
MIXED_OUTLIER = "none"  # no clamping / rejection of single walkers
HERE = os.path.dirname(os.path.abspath(__file__))
OUTDIR = os.path.join(HERE, os.environ.get("OUTDIR", "results"))


def seed_of(r, guide):
    return 7000 + int(round(100 * float(r))) + ("uhf", "ucisd").index(guide)


def solve(r):
    """Stable UHF, UCCSD, UCCSD(T) and the frozen core FCI reference."""
    from pyscf import cc, fci, gto, lib, scf

    mol = gto.M(atom=f"C 0 0 0; N 0 0 {r}", unit="angstrom", basis=BASIS, spin=1, verbose=3)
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
        raise RuntimeError("UHF still unstable")
    assert so.converged
    # the plain DF-UHF object with the converged orbitals, for UCCSD and the AFQMC
    mf.mo_coeff, mf.mo_energy, mf.mo_occ, mf.e_tot, mf.converged = so.mo_coeff, so.mo_energy, so.mo_occ, so.e_tot, True
    assert abs(mf.energy_tot(mf.make_rdm1()) - mf.e_tot) < 1e-9
    s2 = mf.spin_square()[0]

    mycc = cc.CCSD(mf).set_frozen()
    ncore = mycc.frozen
    mycc.conv_tol = 1e-9
    mycc.conv_tol_normt = 1e-7
    mycc.max_cycle = 400
    mycc.kernel()
    assert mycc.converged, f"UCCSD not converged at R = {r}"
    e_t = mycc.ccsd_t()

    # FCI of the frozen core hamiltonian (the lowest ncore alpha and beta UHF orbitals doubly frozen)
    # in the density fitted integrals
    h_ao = mf.get_hcore()
    dm_core = [c[:, :ncore] @ c[:, :ncore].T for c in mf.mo_coeff]
    v_core = mf.get_veff(mol, np.array(dm_core))
    e_core = mol.energy_nuc() + sum(np.einsum("ij,ji->", d, h_ao + 0.5 * v) for d, v in zip(dm_core, v_core))
    c_act = [c[:, ncore:] for c in mf.mo_coeff]
    h1 = [c.T @ (h_ao + v) @ c for c, v in zip(c_act, v_core)]
    cderi = lib.unpack_tril(mf.with_df._cderi)
    la, lb = (np.einsum("Lpq,pi,qj->Lij", cderi, c, c) for c in c_act)
    eri = (np.einsum("Lij,Lkl->ijkl", la, la), np.einsum("Lij,Lkl->ijkl", la, lb), np.einsum("Lij,Lkl->ijkl", lb, lb))
    norb = c_act[0].shape[1]
    nelec = (mol.nelec[0] - ncore, mol.nelec[1] - ncore)
    solver = fci.direct_uhf.FCI()
    solver.conv_tol = 1e-12
    e_fci = solver.kernel(h1, eri, norb, nelec, ecore=e_core)[0]

    info = dict(e_uhf=float(mf.e_tot), s2_uhf=float(s2), ncore=int(ncore), norb_act=int(norb), nelec_act=list(nelec),
                e_ccsd_corr=float(mycc.e_corr), e_ccsd_t_corr=float(mycc.e_corr + e_t), e_fci_corr=float(e_fci - mf.e_tot),
                t1_max=float(max(np.abs(t).max() for t in mycc.t1)), t2_max=float(max(np.abs(t).max() for t in mycc.t2)))
    return mf, mycc, info


def run(r, guide):
    from trot import config

    config.configure_once()
    from trot.afqmc import AfqmcMixed

    os.makedirs(OUTDIR, exist_ok=True)
    tag = f"R{r}_{guide}"
    t0 = time.time()
    mf, mycc, info = solve(r)
    print(f"[{tag}] E(UHF) = {info['e_uhf']:.10f}  <S^2> = {info['s2_uhf']:.4f}  E_corr: CCSD = {info['e_ccsd_corr']:.8f}  "
          f"CCSD(T) = {info['e_ccsd_t_corr']:.8f}  FCI = {info['e_fci_corr']:.8f}  max|t1| = {info['t1_max']:.3f}  "
          f"max|t2| = {info['t2_max']:.3f}", flush=True)

    seed = seed_of(r, guide)
    af = AfqmcMixed(mycc, guide=guide, trial=TRIAL, seed=seed, **QMC)
    af.mixed_outlier = MIXED_OUTLIER
    e_pt2, err_pt2 = af.kernel()
    res = af.qmc_result
    # <T|phi>/<G|phi> averaged with the walker weights over the sampling blocks kept by the analysis
    wp = np.asarray(res.trial_block_weights)
    w = np.asarray(res.guide_block_weights)[-len(wp):]
    keep = np.asarray(res.trial_block_keep_mask, dtype=bool)

    out = dict(r=float(r), guide=guide, trial=TRIAL, seed=seed, basis=BASIS, density_fit=True, mixed_outlier=MIXED_OUTLIER, **QMC, **info,
               e_pt2=float(e_pt2), err_pt2=float(err_pt2), e_pt2_corr=float(e_pt2) - info["e_uhf"],
               pt2_error_mha=1e3 * (float(e_pt2) - info["e_uhf"] - info["e_fci_corr"]), pt2_err_mha=1e3 * float(err_pt2),
               e_guide=float(af.guide_e_tot), err_guide=float(af.guide_e_err),
               guide_error_mha=1e3 * (float(af.guide_e_tot) - info["e_uhf"] - info["e_fci_corr"]), guide_err_mha=1e3 * float(af.guide_e_err),
               ovlp_ratio=float((wp[keep].sum() / w[keep].sum()).real), n_blocks_kept=int(keep.sum()),
               nodes_total=int(res.final_state.node_encounters), wall_s=time.time() - t0)
    tmp = os.path.join(OUTDIR, tag + ".json.tmp")
    with open(tmp, "w") as f:
        json.dump(out, f, indent=1)
    os.replace(tmp, os.path.join(OUTDIR, tag + ".json"))  # the .json marks the calculation as done
    print(f"[{tag}] AFQMC/pt2CCSD E_corr = {out['e_pt2_corr']:.6f} +/- {out['err_pt2']:.6f}  error = {out['pt2_error_mha']:.3f} +/- "
          f"{out['pt2_err_mha']:.3f} mHa  nodes = {out['nodes_total']}  wall = {out['wall_s']:.0f} s", flush=True)


def run_all():
    os.makedirs(OUTDIR, exist_ok=True)
    for r in RS:
        for g in GUIDES:
            tag = f"R{r}_{g}"
            if os.path.exists(os.path.join(OUTDIR, tag + ".json")):
                print(f"{tag}: done already, skipped", flush=True)
                continue
            with open(os.path.join(OUTDIR, tag + ".log"), "w") as log:
                status = subprocess.call([sys.executable, "-u", os.path.abspath(__file__), "run", r, g], stdout=log, stderr=subprocess.STDOUT)
            print(f"{tag}: " + ("finished" if status == 0 else f"FAILED (exit {status})"), flush=True)
    collect()


def collect():
    lines = ["CN doublet, sto6g, frozen core: errors of the correlation energy with respect to FCI (mHa), 1 sigma",
             f"{'R (A)':>6s}{'guide':>7s}{'<S^2>':>8s}{'E_corr(FCI)':>13s}{'CCSD':>9s}{'CCSD(T)':>9s}{'AFQMC/pt2CCSD':>20s}"
             f"{'AFQMC/guide':>20s}{'<T|phi>/<G|phi>':>17s}{'nodes':>7s}{'blocks':>8s}"]
    for r in RS:
        for g in GUIDES:
            path = os.path.join(OUTDIR, f"R{r}_{g}.json")
            if not os.path.exists(path):
                continue
            o = json.load(open(path))
            lines.append(f"{o['r']:>6.2f}{g:>7s}{o['s2_uhf']:>8.4f}{o['e_fci_corr']:>13.6f}{1e3 * (o['e_ccsd_corr'] - o['e_fci_corr']):>9.3f}"
                         f"{1e3 * (o['e_ccsd_t_corr'] - o['e_fci_corr']):>9.3f}{o['pt2_error_mha']:>11.3f} +- {o['pt2_err_mha']:.3f}"
                         f"{o['guide_error_mha']:>11.3f} +- {o['guide_err_mha']:.3f}{o['ovlp_ratio']:>17.5f}{o['nodes_total']:>7d}{o['n_blocks_kept']:>8d}")
    text = "\n".join(lines)
    print(text)
    with open(os.path.join(OUTDIR, "summary.txt"), "w") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(sys.argv[2], sys.argv[3])
    elif sys.argv[1] == "all":
        run_all()
    else:
        collect()
