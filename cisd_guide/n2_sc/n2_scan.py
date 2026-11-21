"""
RHF and CISD guided AFQMC/pt2CCSD of one N2 along the bond length, spin restricted.

N2 at R bohr, STO-6G, density fitting, the restricted (D2h symmetric) RHF solution, the two
1s cores frozen. RCCSD gives the amplitudes of the pt2CCSD trial and of the CISD guide
(AfqmcMixed, as in ../h2_sc/h2_product_probe.py). For every R and every guide (rhf, cisd)
there is one propagation, measured against the pt2CCSD trial, with the probe of the
importance sampling. The reference is FCI of the frozen core hamiltonian in the same
density fitted integrals.

    python -u n2_scan.py run R GUIDE     one calculation -> results/R<R>_<GUIDE>.json (+ .npz)
    python -u n2_scan.py all             the calculations not done yet, each in its own process
    python -u n2_scan.py collect         the table of the finished calculations -> results/summary.txt

Environment variables (defaults): RS ("2.2 2.4 2.6 2.8 3.0"), GUIDES ("rhf cisd"),
N_WALKERS (300), N_BLOCKS (2000), TAU_EQL (50), OUTDIR (results).
"""

import json
import os
import subprocess
import sys
import time

import numpy as np

BASIS = "sto6g"
NCORE = 2
RS = os.environ.get("RS", "2.2 2.4 2.6 2.8 3.0").split()
GUIDES = os.environ.get("GUIDES", "rhf cisd").split()
QMC = dict(n_walkers=int(os.environ.get("N_WALKERS", 300)), n_blocks=int(os.environ.get("N_BLOCKS", 2000)),
           tau_eql=float(os.environ.get("TAU_EQL", 50)), mixed_precision=True)
MIXED_OUTLIER = "none"  # no per walker outlier handling, as in the H2 runs
HERE = os.path.dirname(os.path.abspath(__file__))
OUTDIR = os.path.join(HERE, os.environ.get("OUTDIR", "results"))


def seed_of(r, guide):
    return 3000 + int(round(100 * float(r))) + ("rhf", "cisd").index(guide)


def solve(r):
    """RHF (symmetric, stability checked within RHF), RCCSD and the FCI reference."""
    from pyscf import cc, fci, gto, lib, scf

    mol = gto.M(atom=f"N 0 0 0; N 0 0 {r}", unit="bohr", basis=BASIS, symmetry="D2h", verbose=3)
    mf = scf.RHF(mol).density_fit()
    mf.conv_tol = 1e-12
    mf.kernel()
    assert mf.converged
    # internal (RHF -> RHF) stability only: the calculation is spin restricted by design
    mo_new = mf.stability(internal=True, external=False)[0]
    stable = bool(np.allclose(mo_new, mf.mo_coeff))

    mycc = cc.CCSD(mf, frozen=NCORE)
    mycc.conv_tol = 1e-9
    mycc.conv_tol_normt = 1e-7
    mycc.max_cycle = 400
    mycc.kernel()
    assert mycc.converged, f"RCCSD not converged at R = {r}"
    e_t = mycc.ccsd_t()

    # FCI of the frozen core hamiltonian in the density fitted integrals
    c = mf.mo_coeff
    c_core, c_act = c[:, :NCORE], c[:, NCORE:]
    dm_core = 2.0 * c_core @ c_core.T
    vhf_core = mf.get_veff(mol, dm_core)
    h_ao = mf.get_hcore()
    e_core = mol.energy_nuc() + np.einsum("ij,ji->", dm_core, h_ao) + 0.5 * np.einsum("ij,ji->", dm_core, vhf_core)
    h1 = c_act.T @ (h_ao + vhf_core) @ c_act
    l_ao = lib.unpack_tril(mf.with_df._cderi)
    l_mo = np.einsum("lpq,pi,qj->lij", l_ao, c_act, c_act)
    eri = np.einsum("lij,lkm->ijkm", l_mo, l_mo)
    nact, nelec = c_act.shape[1], mol.nelectron - 2 * NCORE
    solver = fci.addons.fix_spin_(fci.direct_spin1.FCI(), ss=0)  # the singlet ground state
    solver.conv_tol = 1e-12
    e_fci = solver.kernel(h1, eri, nact, nelec, ecore=e_core)[0]
    # the same integrals give back the RHF energy
    nocc = nelec // 2
    e_chk = e_core + 2 * np.trace(h1[:nocc, :nocc]) + 2 * np.einsum("iijj->", eri[:nocc, :nocc, :nocc, :nocc]) \
        - np.einsum("ijji->", eri[:nocc, :nocc, :nocc, :nocc])
    assert abs(e_chk - mf.e_tot) < 1e-8, (e_chk, mf.e_tot)
    info = dict(e_rhf=float(mf.e_tot), rhf_internal_stable=stable, e_ccsd_corr=float(mycc.e_corr), e_ccsd_t_corr=float(mycc.e_corr + e_t),
                e_fci_corr=float(e_fci - mf.e_tot), t1_max=float(abs(mycc.t1).max()), t2_max=float(abs(mycc.t2).max()),
                t1_diag=float(np.linalg.norm(mycc.t1) / np.sqrt(nelec)))
    return mf, mycc, info


def run(r, guide):
    from trot import config

    config.configure_once()
    from trot.afqmc import AfqmcMixed

    os.makedirs(OUTDIR, exist_ok=True)
    tag = f"R{r}_{guide}"
    t0 = time.time()
    mf, mycc, info = solve(r)
    print(f"[{tag}] E(RHF) = {info['e_rhf']:.10f}  E_corr: CCSD = {info['e_ccsd_corr']:.8f}  CCSD(T) = {info['e_ccsd_t_corr']:.8f}  "
          f"FCI = {info['e_fci_corr']:.8f}  max|t1| = {info['t1_max']:.3f}  max|t2| = {info['t2_max']:.3f}  "
          f"RHF internally stable = {info['rhf_internal_stable']}", flush=True)

    seed = seed_of(r, guide)
    af = AfqmcMixed(mycc, guide=guide, trial="pt2ccsd", seed=seed, probe=True, **QMC)
    af.mixed_outlier = MIXED_OUTLIER
    e_pt2, err_pt2 = af.kernel()
    res = af.qmc_result
    h0 = af.job.ham_data.h0

    out = dict(r=float(r), guide=guide, seed=seed, basis=BASIS, ncore=NCORE, density_fit=True, nchol=int(af.job.ham_data.nchol), **QMC, **info,
               e_pt2=float(e_pt2), err_pt2=float(err_pt2), e_pt2_corr=float(e_pt2) - info["e_rhf"],
               pt2_error_mha=1e3 * (float(e_pt2) - info["e_rhf"] - info["e_fci_corr"]), pt2_err_mha=1e3 * float(err_pt2),
               e_guide=float(af.guide_e_tot), err_guide=float(af.guide_e_err),
               nodes_total=int(res.final_state.node_encounters), wall_s=time.time() - t0)
    for key, (mu, se) in af.probe_means.items():
        out[key], out[key + "_err"] = mu, se
    out["one_minus_cos_theta"] = 1.0 - out["probe_cos_theta"]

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
    lines = [f"{'R':>5s}{'guide':>6s}{'E_corr(FCI)':>13s}{'CCSD err':>10s}{'(T) err':>9s}{'pt2CCSD E_corr':>24s}{'error (mHa)':>18s}"
             f"{'nodes':>7s}{'rms fb':>9s}{'1-cos':>11s}{'max|t2|':>9s}"]
    for r in RS:
        for g in GUIDES:
            path = os.path.join(OUTDIR, f"R{r}_{g}.json")
            if not os.path.exists(path):
                continue
            o = json.load(open(path))
            lines.append(f"{o['r']:>5.1f}{g:>6s}{o['e_fci_corr']:>13.6f}{1e3 * (o['e_ccsd_corr'] - o['e_fci_corr']):>10.3f}"
                         f"{1e3 * (o['e_ccsd_t_corr'] - o['e_fci_corr']):>9.3f}{o['e_pt2_corr']:>13.6f} +- {o['err_pt2']:.6f}"
                         f"{o['pt2_error_mha']:>9.3f} +- {o['pt2_err_mha']:.3f}{o['nodes_total']:>7d}{o['probe_fb_rms']:>9.4f}"
                         f"{o['one_minus_cos_theta']:>11.3e}{o['t2_max']:>9.3f}")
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
