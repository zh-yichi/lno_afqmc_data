"""
Cube files of the Fe 3d natural orbitals and of the per-spin (IAO) Fe-C and N-C bond orbitals of
es_analysis.py, written in a *viewing frame*: the orbital is evaluated on a grid centred on Fe whose
z axis is the normal of the Fe-N_alpha-C_ipso plane (x along Fe -> N_alpha), and only the heavy atoms
are listed, so VESTA's default view (down the third axis, first axis to the right) shows the Fe/N/C
reaction centre face-on and unobstructed by hydrogens.  Step 2 of the pipeline (see README.md).

    python make_view_cubes.py [sys ...] [--spacing 0.25] [--margin 2.5] [--only no19]

Input:  ../chkfiles/<sys>_uks.chk, <sys>/<sys>_uks_es.npz
Output: <sys>/cubes_view/<sys>_uks_no<k>_occ<n>.cube               Fe 3d NOs (IAO weight > 0.25)
        <sys>/cubes_view/<sys>_uks_bond_<pair>_<spin>_<kind>_occ<n>.cube   IAO bond orbitals
Then render them with   python plot_vesta.py --cube-dir <sys>/cubes_view --style user_style.vesta
"""

import argparse
import os

import numpy as np
from pyscf import gto, lib

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SYSTEMS = ["mol5a_triplet", "mol5a_quintet", "molts_triplet", "molts_quintet"]
FE, NA, NB, CI = 0, 73, 74, 75
BOHR = 0.52917721092

ap = argparse.ArgumentParser()
ap.add_argument("systems", nargs="*", default=SYSTEMS)
ap.add_argument("--spacing", type=float, default=0.25, help="grid spacing / angstrom")
ap.add_argument("--margin", type=float, default=2.5, help="box margin beyond the heavy atoms / angstrom")
ap.add_argument("--halfwidth", type=float, default=None, help="fixed half-width of the box / angstrom (overrides margin)")
ap.add_argument("--all-atoms", action="store_true", help="list hydrogens too")
ap.add_argument("--tilt", type=float, default=0.0, help="tilt of the view about the Fe->N_alpha axis / degrees")
ap.add_argument("--radius", type=float, default=None, help="list only heavy atoms within this distance of Fe / angstrom")
ap.add_argument("--only", default="", help="write only orbitals whose name contains this substring")
ap.add_argument("--outdir", default="cubes_view", help="output directory name inside <sys>/")
ap.add_argument("--scene", default=None, help="VESTA .vesta file whose SCENE rotation defines the view ...")
ap.add_argument("--scene-ref", default="mol5a_quintet", help="... for this system (cube in the molecular frame)")
ap.add_argument("--scene-transpose", action="store_true", help="use the transposed SCENE matrix")
args = ap.parse_args()


def scene_matrix(fname):
    lines = open(fname).read().splitlines()
    i = lines.index("SCENE")
    m = np.array([[float(x) for x in lines[i + 1 + r].split()[:3]] for r in range(3)])
    return m.T if args.scene_transpose else m


def load_mol(chk):
    mol = lib.chkfile.load_mol(chk)
    mol.verbose = 0
    mol.build()
    if np.asarray(mol._ecpbas).ndim != 2:
        mol._ecpbas = np.zeros((0, gto.BAS_SLOTS), dtype=np.int32)
    return mol


def local_frame(xyz):
    """Orthonormal rows: Fe -> N_alpha, in-plane perpendicular, normal of the Fe/N_alpha/C_ipso plane."""
    ex = xyz[NA] - xyz[FE]
    ex = ex / np.linalg.norm(ex)
    v = xyz[CI] - xyz[FE]
    ez = np.cross(ex, v)
    ez = ez / np.linalg.norm(ez)
    return np.array([ex, np.cross(ez, ex), ez])


SCENE_COEF = None
if args.scene:
    _xyz_ref = load_mol(os.path.join(ROOT, "chkfiles", f"{args.scene_ref}_uks.chk")).atom_coords()
    # rows of the scene matrix = screen x, y, z expressed in the reference molecular frame;
    # express them in the local Fe/N/C frame so they can be rebuilt for every system
    SCENE_COEF = scene_matrix(args.scene) @ local_frame(_xyz_ref).T


def view_frame(xyz):
    """Rows: display x (Fe -> N_alpha), y (in the Fe/N/C plane), z (plane normal); origin at Fe.
    With --scene: the screen axes of that VESTA view, carried over through the local frame."""
    if SCENE_COEF is not None:
        R = SCENE_COEF @ local_frame(xyz)
        return R / np.linalg.norm(R, axis=1)[:, None]
    ex = xyz[NA] - xyz[FE]
    ex /= np.linalg.norm(ex)
    v = xyz[CI] - xyz[FE]
    ez = np.cross(ex, v)
    ez /= np.linalg.norm(ez)
    ey = np.cross(ez, ex)
    R = np.array([ex, ey, ez])
    if args.tilt:  # rotate the viewing frame about the display x axis (Fe -> N_alpha)
        t = np.deg2rad(args.tilt)
        R = np.array([[1, 0, 0], [0, np.cos(t), np.sin(t)], [0, -np.sin(t), np.cos(t)]]) @ R
    return R


def write_cube(fname, mol, coeffs, names, R, show, half, spacing, comment):
    """One cube per column of coeffs, all on the same Fe-centred grid in the rotated frame (bohr inside)."""
    xyz = mol.atom_coords()
    disp = (xyz - xyz[FE]) @ R.T
    h = half / BOHR
    n = int(np.ceil(2 * h / (spacing / BOHR))) + 1
    axis = np.linspace(-h, h, n)
    step = axis[1] - axis[0]
    gx, gy, gz = np.meshgrid(axis, axis, axis, indexing="ij")
    pts_disp = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)
    pts = pts_disp @ R + xyz[FE]  # back to the molecular frame
    vals = np.zeros((pts.shape[0], coeffs.shape[1]))
    blk = 20000
    for i in range(0, pts.shape[0], blk):
        ao = mol.eval_gto("GTOval_sph", pts[i : i + blk])
        vals[i : i + blk] = ao @ coeffs
    for j, name in enumerate(names):
        with open(fname(name), "w") as f:
            f.write(f"{comment} {name}\n")
            f.write("viewing frame: x = Fe->N_alpha, z = normal of the Fe/N_alpha/C_ipso plane; heavy atoms only\n")
            f.write(f"{len(show):5d} {-h:12.6f} {-h:12.6f} {-h:12.6f}\n")
            f.write(f"{n:5d} {step:12.6f} {0:12.6f} {0:12.6f}\n")
            f.write(f"{n:5d} {0:12.6f} {step:12.6f} {0:12.6f}\n")
            f.write(f"{n:5d} {0:12.6f} {0:12.6f} {step:12.6f}\n")
            for ia in show:
                z = mol.atom_charge(ia)
                f.write(f"{z:5d} {float(z):12.6f} {disp[ia, 0]:12.6f} {disp[ia, 1]:12.6f} {disp[ia, 2]:12.6f}\n")
            v = vals[:, j].reshape(n, n, n)
            for ix in range(n):
                for iy in range(n):
                    row = v[ix, iy]
                    for k in range(0, n, 6):
                        f.write("".join(f"{x:13.5e}" for x in row[k : k + 6]) + "\n")


for sysn in args.systems:
    adir = os.path.join(HERE, sysn)
    out = os.path.join(adir, args.outdir)
    os.makedirs(out, exist_ok=True)
    mol = load_mol(os.path.join(ROOT, "chkfiles", f"{sysn}_uks.chk"))
    es = np.load(os.path.join(adir, f"{sysn}_uks_es.npz"), allow_pickle=True)
    c_no, n, sel = es["no_coeff"], es["no_occ"], es["fe3d_nos"]
    xyz = mol.atom_coords()
    R = view_frame(xyz)
    show = [ia for ia in range(mol.natm) if args.all_atoms or mol.atom_symbol(ia) != "H"]
    if args.radius:
        show = [ia for ia in show if np.linalg.norm(xyz[ia] - xyz[FE]) * BOHR <= args.radius]
    disp = (xyz - xyz[FE]) @ R.T
    half = args.halfwidth or (np.abs(disp[show]).max() * BOHR + args.margin)  # angstrom
    tri = {k: float(np.linalg.norm(xyz[i] - xyz[j]) * BOHR) for k, (i, j) in (("Fe-C", (FE, CI)), ("N-C", (NA, CI)), ("Fe-N", (FE, NA)))}
    print(f"{sysn}: half-width {half:.1f} A, grid {int(np.ceil(2 * half / args.spacing)) + 1}^3, {len(show)} atoms listed; "
          f"triangle Fe-N {tri['Fe-N']:.2f} Fe-C {tri['Fe-C']:.2f} N-C {tri['N-C']:.2f} A")
    coeffs, names = [], []
    for k in sel:
        if args.only and args.only not in f"no{k:03d}":
            continue
        coeffs.append(c_no[:, k])
        names.append(f"{sysn}_uks_no{k:03d}_occ{n[k]:.3f}")
    for j, name in enumerate(es["bondorb_name"]):
        pair, scheme, spin, kind = name.split("_")
        if scheme != "iao" or (args.only and args.only not in name):
            continue
        coeffs.append(es["bondorb_coeff"][:, j])
        names.append(f"{sysn}_uks_bond_{pair}_{spin}_{kind}_occ{es['bondorb_occ'][j]:.3f}")
    write_cube(lambda nm: os.path.join(out, nm + ".cube"), mol, np.array(coeffs).T, names, R, show, half, args.spacing, f"{sysn} UKS/B3LYP orbital")
    print(f"  {len(names)} cube files in {out}")
