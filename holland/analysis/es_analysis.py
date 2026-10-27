"""
Electronic-structure analysis of the UKS/B3LYP (or UHF) determinants of molecule 5a and of the
N-C bond-forming transition state TS (Bhutto et al., JACS 145, 4626 (2023)): atomic charges and
spin densities, spin-traced natural orbitals (NOs) and their Fe 3d character, Wiberg bond orders
and two-centre bond orbitals of the Fe-C / N-C pairs.  This is the script behind the
"Electronic structure of 5a and TS" subsection of the paper SI.

    python es_analysis.py                          # all four systems, UKS determinants
    python es_analysis.py mol5a_triplet --methods uks,uhf
    python es_analysis.py --no-molden

Input:   ../chkfiles/<sys>_<method>.chk   (converged orbitals; sys = mol5a_triplet, mol5a_quintet,
                                             molts_triplet, molts_quintet; method = uks or uhf)
Output:  <sys>/<sys>_<method>_atoms.csv    per-atom charge and spin density (Mulliken, meta-Lowdin, IAO)
         <sys>/<sys>_<method>_no.csv       every NO: occupation n, n_alpha, n_beta, and its weight on
                                           Fe 3d, Fe, N_alpha, N_beta, C_ipso in both partitionings
         <sys>/<sys>_<method>_bonds.csv    Wiberg bond orders (IAO and meta-Lowdin) and distances of the
                                           reaction-centre pairs
         <sys>/<sys>_<method>_bondorb.csv  per-spin bonding / antibonding orbitals of Fe-C and N-C
                                           (IAO and meta-Lowdin): occupation, share on the first atom,
                                           group weights
         <sys>/<sys>_<method>_es.npz       everything above plus the NO and bond-orbital coefficients
                                           (read by make_view_cubes.py and make_si_es.py)
         <sys>/<sys>_<method>_summary.txt  the printed summary
         <sys>/<sys>_<method>_no.molden    the NOs (unless --no-molden)

Two atomic partitionings are used side by side, and every quantity is given in both:

  IAO   intrinsic atomic orbitals (Knizia, JCTC 9, 4834 (2013)), one set per spin, each built from
        the occupied orbitals of that spin so that it spans them exactly (checked).  They are built
        by trot.lnoafqmc.iao_fragment (trot_ankit/trot/lnoafqmc/fragments.py), the same routine
        that defines the LNO fragments, because PySCF's IAOs would use a tabulated minimal basis:
        trot instead runs spherically averaged scalar-relativistic (sfX2C1e) Hartree-Fock free
        atoms in the molecular basis and uses their occupied orbitals as the reference, which is
        needed because the molecular basis is relativistically recontracted.  Spin-sigma quantities (populations, P^sigma, bond
        orders, per-spin bond orbitals) are partitioned with the spin-sigma IAOs and then summed
        over spin.  A spin-traced NO is first split into its components inside the alpha and the
        beta occupied space, |NO^sigma> = D^sigma S |NO>, which carry n^sigma and lie inside the
        span of the spin-sigma IAOs; the weight of the NO on a group of atoms is then
            w_g(NO) = sum_sigma sum_{i in g} |<a_i^sigma|S|NO^sigma>|^2 / n,  n = n^alpha + n^beta,
        a complete partition (the weights over all atoms sum to one).  It is undefined for empty
        NOs (n = 0).
  mL    meta-Lowdin orthonormalized AOs (Sun and Chan, JCTC 10, 3784 (2014); PySCF default, which
        projects the ANO-RCC reference orbitals onto the basis to define the core and valence
        functions, then Lowdin-orthogonalizes the core+valence block of all atoms and the remaining
        functions against it).  The set is complete, so weights are plain projections
            w_g(NO) = sum_{mu in g} |<chi~_mu|S|NO>|^2
        and are defined for every NO.  "Fe 3d" are the five functions labelled 3d on Fe.

Natural orbitals: pyscf.mcscf.addons.make_natural_orbitals, i.e. the eigenvectors of the spin-traced
density D^alpha + D^beta in the full basis (generalized eigenproblem S D S v = n S v).  Inside every block of degenerate occupations the Fe 3d directions (eigenvectors of the
IAO 3d weight with weight > FE3D_THRESH; the meta-Lowdin 3d projector for empty blocks) are taken
first and the remainder is canonicalized with the spin-averaged Fock operator.  NOs with occupation
> FE3D_NMIN and IAO Fe 3d weight > FE3D_THRESH are the "Fe 3d NOs" listed in the SI and rendered (for
nearly empty NOs the IAO weight describes only the tiny occupied component of the orbital, so they
are left out).

Bond orbitals (per spin and per partitioning), the two-centre NBO construction (Foster and Weinhold
1980) with different hybrids for the two spins: for a pair A-B and spin sigma the leading singular
vectors of the block of P^sigma between the valence functions of A and of B are the natural hybrids
h_A, h_B that carry the A-B interaction; the 2x2 matrix of P^sigma in (h_A, h_B) has a higher-
(sigma) and a lower-occupation (sigma*) eigenvector, whose squared coefficients are the shares of
the two atoms.  When both hybrids are occupied in one spin (the alpha manifold of the high-spin
quintets, where the Fe sigma hybrid holds one of the five alpha d electrons) the two eigenvectors
are localized on Fe and on C (shares near 0.9/0.1) and both are occupied: that spin has no net
Fe-C bond, i.e. the alpha sigma* is occupied.
"""

import argparse
import os
import sys

import numpy as np
from pyscf import gto, lib, lo, scf
from pyscf.mcscf.addons import make_natural_orbitals
from pyscf.tools import molden

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.environ.get("TROT_PATH", "/home/sharmagroup/sharmagroup/trot_lab/trot_ankit"))
from trot.lnoafqmc import iao_fragment, iao_labels, resolve_minao  # noqa: E402

SYSTEMS = ["mol5a_triplet", "mol5a_quintet", "molts_triplet", "molts_quintet"]
ATOM = {"Fe": 0, "N_a": 73, "N_b": 74, "C_ipso": 75}      # atom indices (0-based) in all four chkfiles
PAIRS = {"Fe-C": (0, 75), "N-C": (73, 75), "Fe-N": (0, 73), "N-N": (73, 74)}  # bond orders
BOND_PAIRS = {"FeC": (0, 75), "NC": (73, 75)}              # bond orbitals
CORE = {"Fe": ("1s", "2s", "2p", "3s", "3p"), "N": ("1s",), "C": ("1s",), "Si": ("1s", "2s", "2p"), "H": ()}
VALENCE_ML = {"Fe": ("4s", "3d"), "N": ("2s", "2p"), "C": ("2s", "2p"), "Si": ("3s", "3p"), "H": ("1s",)}
FE3D_THRESH = 0.25
FE3D_NMIN = 0.01   # an NO must hold at least this many electrons to be listed as an Fe 3d NO
SCHEMES = ("iao", "ml")
SPIN = ("alpha", "beta")

ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
ap.add_argument("systems", nargs="*", default=SYSTEMS)
ap.add_argument("--methods", default="uks")
ap.add_argument("--no-molden", action="store_true")
args = ap.parse_args()


# ----------------------------------------------------------------------------- helpers
def load_mol(chk):
    mol = lib.chkfile.load_mol(chk)
    mol.verbose = 0
    mol.build()
    if np.asarray(mol._ecpbas).ndim != 2:  # a mol restored from a chkfile has an empty, 1-D _ecpbas
        mol._ecpbas = np.zeros((0, gto.BAS_SLOTS), dtype=np.int32)
    return mol


def per_spin_iaos(mf, s1e):
    """One orthonormal IAO set per spin from trot (free-atom sfX2C1e reference orbitals); the set of
    each spin is checked to span that spin's occupied orbitals exactly."""
    out, _, _ = iao_fragment(mf, nfrozen=0, frag_type="atom")
    for s in range(2):
        occ = mf.mo_coeff[s][:, mf.mo_occ[s] > 0]
        x = occ.T @ s1e @ out[s]
        missing = occ.shape[1] - np.trace(x @ x.T)
        assert abs(missing) < 1e-8, f"spin-{SPIN[s]} IAOs do not span the occupied space ({missing:.1e})"
    return out


def label_index(labels, pred):
    return [i for i, lab in enumerate(labels) if pred(int(lab.split()[0]), lab.split()[2])]


class Partition:
    """Orthonormal atom-centred functions C (nao x nfun) with labels '<atom> <symbol> <shell>'.
    For the IAO scheme C is a list [C_alpha, C_beta]; for meta-Lowdin the same matrix for both spins."""

    def __init__(self, name, coeff, labels, sym, s1e):
        self.name, self.labels, self.s1e = name, labels, s1e
        self.c = coeff if isinstance(coeff, list) else [coeff, coeff]
        self.cs = [c.T @ s1e for c in self.c]  # C^T S, applied to AO coefficient vectors
        shell = [lab.split()[2] for lab in labels]
        atom = [int(lab.split()[0]) for lab in labels]
        self.groups = {
            "Fe3d": [i for i in range(len(labels)) if atom[i] == ATOM["Fe"] and shell[i].startswith("3d")],
            "Fe": [i for i in range(len(labels)) if atom[i] == ATOM["Fe"]],
            "N_a": [i for i in range(len(labels)) if atom[i] == ATOM["N_a"]],
            "N_b": [i for i in range(len(labels)) if atom[i] == ATOM["N_b"]],
            "C_ipso": [i for i in range(len(labels)) if atom[i] == ATOM["C_ipso"]],
        }
        if name == "iao":
            self.valence = lambda ia: [i for i in range(len(labels)) if atom[i] == ia and not shell[i].startswith(CORE[sym[ia]])]
        else:
            self.valence = lambda ia: [i for i in range(len(labels)) if atom[i] == ia and shell[i][:2] in VALENCE_ML[sym[ia]]]
        self.atom = np.array(atom)

    def density(self, dm):
        """P^sigma = C_sigma^T S D^sigma S C_sigma."""
        return [self.cs[s] @ dm[s] @ self.cs[s].T for s in range(2)]

    def no_weights(self, c_no, x_spin, n):
        """Weight of every NO on each group.  IAO: from the spin components x_spin[s] = S D^s S c_no
        (undefined, nan, for n = 0); meta-Lowdin: plain projection of the NO."""
        out = {}
        for g, idx in self.groups.items():
            if self.name == "iao":
                w = sum(np.sum((self.c[s][:, idx].T @ x_spin[s]) ** 2, axis=0) for s in range(2))
                out[g] = np.where(n > 1e-8, w / np.where(n > 1e-8, n, 1.0), np.nan)
            else:
                out[g] = np.sum((self.cs[0][idx] @ c_no) ** 2, axis=0)
        return out

    def orbital_weights(self, orb, spin):
        """Group weights of one orbital (AO coefficients) that lies inside the spin-`spin` space."""
        return {g: float(np.sum((self.cs[spin][idx] @ orb) ** 2)) for g, idx in self.groups.items()}


# ----------------------------------------------------------------------------- analysis
def analyze(sysn, method):
    chk = os.path.join(ROOT, "chkfiles", f"{sysn}_{method}.chk")
    odir = os.path.join(HERE, sysn)
    os.makedirs(odir, exist_ok=True)
    out_path = lambda ext: os.path.join(odir, f"{sysn}_{method}_{ext}")
    lines = []

    def say(*a):
        line = " ".join(str(x) for x in a)
        print(line)
        lines.append(line)

    mol = load_mol(chk)
    mf = scf.UHF(mol)
    mf.__dict__.update(scf.chkfile.load(chk, "scf"))
    s1e = mf.get_ovlp()
    dm = np.asarray(mf.make_rdm1())
    sym = [mol.atom_symbol(i) for i in range(mol.natm)]
    Z = mol.atom_charges()
    xyz = mol.atom_coords(unit="angstrom")
    say(f"{sysn} {method}: nao {mol.nao}  nelec {mol.nelec}  <S^2> = {mf.spin_square()[0]:.4f}")

    parts = {
        "iao": Partition("iao", per_spin_iaos(mf, s1e), iao_labels(mol, resolve_minao(mol, verbose=False)), sym, s1e),
        "ml": Partition("ml", lo.orth_ao(mol, "meta_lowdin"), mol.ao_labels(), sym, s1e),
    }
    P = {k: p.density(dm) for k, p in parts.items()}  # P^sigma in each partitioning

    # ---- 1. per-atom charges and spin densities
    pops = {"mulliken": np.array(mf.mulliken_pop(verbose=0)[0])}  # pyscf Mulliken, per spin and AO
    atom_of = {"mulliken": np.array([int(l.split()[0]) for l in mol.ao_labels()])}
    for k, p in parts.items():
        pops[k] = np.array([np.diag(P[k][s]) for s in range(2)])
        atom_of[k] = p.atom
    for k in pops:
        assert abs(pops[k].sum() - mol.nelectron) < 1e-6, k
    q, rho = {}, {}
    for k in ("mulliken", "ml", "iao"):
        pa = np.zeros((2, mol.natm))
        for s in range(2):
            np.add.at(pa[s], atom_of[k], pops[k][s])
        q[k], rho[k] = Z - pa.sum(0), pa[0] - pa[1]
    with open(out_path("atoms.csv"), "w") as f:
        f.write("atom,symbol,x,y,z,q_mulliken,q_metalowdin,q_iao,spin_mulliken,spin_metalowdin,spin_iao\n")
        for ia in range(mol.natm):
            f.write(f"{ia},{sym[ia]},{xyz[ia, 0]:.6f},{xyz[ia, 1]:.6f},{xyz[ia, 2]:.6f},"
                    + ",".join(f"{v[ia]:.6f}" for v in (q["mulliken"], q["ml"], q["iao"], rho["mulliken"], rho["ml"], rho["iao"])) + "\n")
    say("  charges / spins (IAO, mL, Mulliken): " + "  ".join(
        f"{name} q {q['iao'][ia]:+.2f}/{q['ml'][ia]:+.2f}/{q['mulliken'][ia]:+.2f} rho {rho['iao'][ia]:+.2f}/{rho['ml'][ia]:+.2f}/{rho['mulliken'][ia]:+.2f}"
        for name, ia in ATOM.items()))

    # ---- 2. natural orbitals of D = D^alpha + D^beta, degenerate blocks resolved
    n, c_no = make_natural_orbitals(mf)  # pyscf: NOs of D^alpha + D^beta, decreasing occupation
    assert abs(n.sum() - mol.nelectron) < 1e-6 and abs(c_no.T @ s1e @ c_no - np.eye(mol.nao)).max() < 1e-8
    f_ao = [s1e @ (mf.mo_coeff[s] * mf.mo_energy[s]) @ mf.mo_coeff[s].T @ s1e for s in range(2)]
    f_avg = (f_ao[0] + f_ao[1]) / 2
    a3d = [parts["iao"].c[s][:, parts["iao"].groups["Fe3d"]] for s in range(2)]
    t3d = parts["ml"].c[0][:, parts["ml"].groups["Fe3d"]]
    start = 0
    for stop in list(np.where(np.abs(np.diff(n)) > 1e-6)[0] + 1) + [len(n)]:
        if stop - start > 1:
            blk = c_no[:, start:stop]
            if n[start] > 1e-6:  # IAO 3d weight of the block, see no_weights
                m = sum((a3d[s].T @ s1e @ dm[s] @ s1e @ blk).T @ (a3d[s].T @ s1e @ dm[s] @ s1e @ blk) for s in range(2)) / n[start]
            else:
                m = (t3d.T @ s1e @ blk).T @ (t3d.T @ s1e @ blk)
            w, r = np.linalg.eigh(m)
            w, r = w[::-1], r[:, ::-1]
            n3d = int(np.sum(w > FE3D_THRESH))
            c3d, rest = blk @ r[:, :n3d], blk @ r[:, n3d:]
            if rest.shape[1] > 1:
                _, v = np.linalg.eigh(rest.T @ f_avg @ rest)
                rest = rest @ v
            c_no[:, start:stop] = np.hstack([c3d, rest])
        start = stop
    x_spin = [s1e @ dm[s] @ s1e @ c_no for s in range(2)]          # S D^sigma S |NO>
    n_spin = np.array([np.einsum("pk,pk->k", c_no, x_spin[s]) for s in range(2)])
    assert np.abs(n_spin.sum(0) - n).max() < 1e-4  # rotations inside blocks degenerate to 1e-6
    n = n_spin.sum(0)
    eps = np.array([np.einsum("pk,pq,qk->k", c_no, f, c_no) for f in f_ao])
    W = {k: p.no_weights(c_no, x_spin, n) for k, p in parts.items()}
    fe3d = np.where((n > FE3D_NMIN) & (np.nan_to_num(W["iao"]["Fe3d"]) > FE3D_THRESH))[0]
    nu = float(np.sum(np.minimum(n, 2 - n)))
    say(f"  NOs: {np.sum(n > 2 - 1e-3)} with n > 1.999, {np.sum((n > 1e-3) & (n < 2 - 1e-3))} fractional; "
        f"effectively unpaired electrons (Head-Gordon) {nu:.2f}")
    say(f"  Fe 3d NOs (IAO weight > {FE3D_THRESH}): " + ", ".join(
        f"{k} (n = {n[k]:.3f}, w3d IAO {W['iao']['Fe3d'][k]:.2f} / mL {W['ml']['Fe3d'][k]:.2f})" for k in fe3d))
    with open(out_path("no.csv"), "w") as f:
        f.write("NO,n,n_alpha,n_beta,eps_alpha_Ha,eps_beta_Ha," + ",".join(f"{g}_{k}" for k in SCHEMES for g in parts["iao"].groups) + "\n")
        for k in range(len(n)):
            f.write(f"{k},{n[k]:.8f},{n_spin[0, k]:.6f},{n_spin[1, k]:.6f},{eps[0, k]:.6f},{eps[1, k]:.6f},"
                    + ",".join(f"{W[sc][g][k]:.5f}" for sc in SCHEMES for g in parts["iao"].groups) + "\n")
    if not args.no_molden:
        molden.from_mo(mol, out_path("no.molden"), c_no, occ=n)

    # ---- 3. Wiberg bond orders  B_AB = 2 sum_sigma sum_{i in A, j in B} (P^sigma_ij)^2
    bonds = {}
    for name, (ia, ib) in PAIRS.items():
        bonds[name] = {"d": float(np.linalg.norm(xyz[ia] - xyz[ib]))}
        for k, p in parts.items():
            ii, jj = np.where(p.atom == ia)[0], np.where(p.atom == ib)[0]
            bonds[name][k] = float(sum(2 * np.sum(P[k][s][np.ix_(ii, jj)] ** 2) for s in range(2)))
    with open(out_path("bonds.csv"), "w") as f:
        f.write("pair,distance_A,wiberg_iao,wiberg_ml\n")
        for name, b in bonds.items():
            f.write(f"{name},{b['d']:.4f},{b['iao']:.4f},{b['ml']:.4f}\n")
    say("  Wiberg bond orders (IAO / mL): " + "  ".join(f"{k} {b['iao']:.2f}/{b['ml']:.2f}" for k, b in bonds.items()))

    # ---- 4. per-spin bond orbitals of Fe-C and N-C from natural hybrids
    bond_orb = []
    for pname, (ia, ib) in BOND_PAIRS.items():
        for k, p in parts.items():
            iv_a, iv_b = p.valence(ia), p.valence(ib)
            for s in range(2):
                pm = P[k][s]
                u, sv, vt = np.linalg.svd(pm[np.ix_(iv_a, iv_b)])
                h_a, h_b = u[:, 0], vt[0]
                m2 = np.array([[h_a @ pm[np.ix_(iv_a, iv_a)] @ h_a, h_a @ pm[np.ix_(iv_a, iv_b)] @ h_b],
                               [h_b @ pm[np.ix_(iv_b, iv_a)] @ h_a, h_b @ pm[np.ix_(iv_b, iv_b)] @ h_b]])
                lam, cvec = np.linalg.eigh(m2)
                h_occ = (float(m2[0, 0]), float(m2[1, 1]))  # occupation of h_A and of h_B
                for j, kind in ((1, "bond"), (0, "anti")):
                    ca, cb = cvec[:, j]
                    orb = p.c[s][:, iv_a] @ h_a * ca + p.c[s][:, iv_b] @ h_b * cb  # AO coefficients
                    bond_orb.append(dict(pair=pname, scheme=k, spin=SPIN[s], kind=kind, occ=float(lam[j]),
                                         share_a=float(ca**2), sv=float(sv[0]), eps=float(orb @ f_ao[s] @ orb),
                                         h_occ_a=h_occ[0], h_occ_b=h_occ[1],
                                         coeff=orb, **p.orbital_weights(orb, s)))
    groups = list(parts["iao"].groups)
    with open(out_path("bondorb.csv"), "w") as f:
        f.write("pair,scheme,spin,kind,occupation,share_A,hyb_occ_A,hyb_occ_B,sv,eps_Ha," + ",".join(groups) + "\n")
        for b in bond_orb:
            f.write(f"{b['pair']},{b['scheme']},{b['spin']},{b['kind']},{b['occ']:.5f},{b['share_a']:.4f},{b['h_occ_a']:.4f},{b['h_occ_b']:.4f},{b['sv']:.4f},{b['eps']:.5f},"
                    + ",".join(f"{b[g]:.4f}" for g in groups) + "\n")
    for k in SCHEMES:
        say(f"  bond orbitals ({k}): " + "  ".join(
            f"{b['pair']} {b['kind']} {b['spin'][0]} n={b['occ']:.2f} wA={b['share_a']:.2f}" for b in bond_orb if b["scheme"] == k))

    np.savez(out_path("es.npz"), no_occ=n, no_occ_spin=n_spin, no_coeff=c_no, no_eps=eps, fe3d_nos=fe3d,
             groups=np.array(groups), **{f"W_{sc}_{g}": W[sc][g] for sc in SCHEMES for g in groups},
             q_iao=q["iao"], q_ml=q["ml"], q_mulliken=q["mulliken"], rho_iao=rho["iao"], rho_ml=rho["ml"], rho_mulliken=rho["mulliken"],
             bond_pairs=np.array(list(bonds)), bond_d=np.array([b["d"] for b in bonds.values()]),
             bond_iao=np.array([b["iao"] for b in bonds.values()]), bond_ml=np.array([b["ml"] for b in bonds.values()]),
             bondorb_name=np.array([f"{b['pair']}_{b['scheme']}_{b['spin']}_{b['kind']}" for b in bond_orb]),
             bondorb_occ=np.array([b["occ"] for b in bond_orb]), bondorb_share_a=np.array([b["share_a"] for b in bond_orb]),
             bondorb_hyb_occ=np.array([[b["h_occ_a"], b["h_occ_b"]] for b in bond_orb]),
             bondorb_coeff=np.array([b["coeff"] for b in bond_orb]).T,
             **{f"bondorb_{g}": np.array([b[g] for b in bond_orb]) for g in groups},
             nelec=np.array(mol.nelec), s2=mf.spin_square()[0], e_tot=mf.e_tot, n_unpaired=nu, atom_symbols=np.array(sym))
    with open(out_path("summary.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")


for sysn in args.systems:
    for method in args.methods.split(","):
        analyze(sysn, method)
