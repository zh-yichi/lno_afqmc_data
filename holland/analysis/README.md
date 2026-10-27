# Analysis of molecule 5a and its N–C bond-forming transition state (TS)

Everything behind Sec. S4 of the paper SI ("Spin-state energetics of molecule 5a") and Fig. 4 of
the main text. Two independent pipelines live here:

| step | script | what it does |
|---|---|---|
| A | `make_paper_si_ts.py` | LNO-AFQMC/pt2CCSD energies of ³5a, ⁵5a, ³TS, ⁵TS at every LNO threshold, ΔMP2 corrections, extrapolations, spin splittings; writes Fig. 4 of the main text and Fig. S7 of the SI and prints the SI table bodies |
| 1 | `es_analysis.py` | electronic-structure analysis of the UKS/B3LYP determinants: charges and spin densities, natural orbitals and Fe 3d weights, Wiberg–Mayer bond orders, per-spin bond orbitals |
| 2 | `make_view_cubes.py` | cube files of the Fe 3d NOs and of the IAO bond orbitals in a common viewing frame |
| 3 | `plot_vesta.py` | renders the cubes with VESTA (needs a display) |
| 4 | `make_si_es.py` | tables and figure panels of SI Sec. S4.3 from steps 1–3; refreshes the marked blocks of `paper/supplementary/si.tex` |

Each script starts with a docstring giving its inputs, outputs and command line.

## Inputs

`../chkfiles/<sys>_{uks,uhf}.chk` for `sys` = `mol5a_triplet`, `mol5a_quintet`, `molts_triplet`,
`molts_quintet`: converged UHF and UKS/B3LYP determinants (112 atoms, cc-pVDZ-DK with cc-pwCVTZ-DK on
Fe, sfX2C1e, density fitting). The LNO-AFQMC energies of step A are typed into `make_paper_si_ts.py`
from `../mol5a/mol5a_lnoafqmc_new.ipynb` and `../molts/molts_lnoafqmc_new.ipynb`.

The IAOs are built with `trot.lnoafqmc.iao_fragment` from
`/home/sharmagroup/sharmagroup/trot_lab/trot_ankit` (set `TROT_PATH` to point elsewhere), because
it runs scalar-relativistic free-atom Hartree–Fock calculations in the molecular basis to define the
reference orbitals; PySCF alone would use a tabulated non-relativistic minimal basis. Everything
else (densities, natural orbitals, Mulliken and meta-Löwdin populations, orthogonalization) is
PySCF.

## Running the electronic-structure pipeline

```bash
cd holland/analysis
python es_analysis.py                                   # ~30 s for the four UKS determinants
python make_view_cubes.py                               # ~15 s
for s in mol5a_triplet mol5a_quintet; do                # a few minutes each
    python plot_vesta.py --cube-dir $s/cubes_view --style style_5a.vesta --keep-scene --width 18 --force
done
for s in molts_triplet molts_quintet; do
    python plot_vesta.py --cube-dir $s/cubes_view --style style_ts.vesta --keep-scene --width 18 --force
done
python make_si_es.py                                    # updates paper/supplementary/si.tex
```

`style_5a.vesta` and `style_ts.vesta` are VESTA scenes saved from hand-tuned sessions (one for 5a,
one for TS, 2026-10-05; compass switched off with `COMPS 0`): they hold the rotation, the mesh isosurface at ±0.03, the atom radii
(Fe 1.0, N 0.5, C 0.5, Si 0.9) and the bond list. `plot_vesta.py --style` transplants the style into
every scene and `--keep-scene` also its rotation; the C–N bond cutoff is raised to 2.05 Å so the
N_α–C_ipso contact of the transition states is drawn. To change the view, open any cube of the
system in VESTA, adjust it, save the scene over the style file and re-run step 3. `--width 18`
(ångström across the picture) is needed to show the whole molecule.

`make_si_es.py` only rewrites the parts of `si.tex` that sit between `% >>> es:<name>` and
`% <<< es:<name>` comment markers (table bodies and figure panels); the prose around them is kept.
It also copies the cropped orbital pictures to `paper/supplementary/fig_5a_es/` and redraws the NO
occupation spectrum `paper/supplementary/no_occ_5a_ts.png`.

## Output of `es_analysis.py` (in `<sys>/`)

- `<sys>_uks_atoms.csv` – per-atom charge and spin density: Mulliken, meta-Löwdin, IAO
- `<sys>_uks_no.csv` – every NO: occupation, its α/β parts, Fock expectation values, and its weight
  on Fe 3d, Fe, N_α, N_β, C_ipso in the IAO and in the meta-Löwdin partitioning
- `<sys>_uks_bonds.csv` – Wiberg–Mayer bond orders (IAO, meta-Löwdin) of Fe–C, N–C, Fe–N, N–N
- `<sys>_uks_bondorb.csv` – per-spin σ/σ* orbitals of Fe–C and N–C in both partitionings
- `<sys>_uks_es.npz` – all of the above plus NO and bond-orbital coefficients
- `<sys>_uks_summary.txt`, `<sys>_uks_no.molden`
- `cubes_view/` – cube files, VESTA scenes and PNG renderings (steps 2–3)

## Method notes

- Two partitionings are reported throughout. *IAO*: one intrinsic-atomic-orbital set per spin,
  built from that spin's occupied orbitals, which it spans exactly; spin-resolved quantities are
  partitioned with the IAOs of their own spin and summed over spin. *mL*: meta-Löwdin
  orthonormalized AOs (PySCF default, ANO-RCC reference for the core/valence split), a complete
  basis in which "Fe 3d" are the five functions labelled 3d on Fe.
- Natural orbitals are those of the spin-traced density in the full basis
  (`pyscf.mcscf.addons.make_natural_orbitals`). For the IAO weight of an NO, the NO is split into
  its components inside the α and β occupied spaces (`D^σ S |NO>`), each of which lies in the span
  of that spin's IAOs; the atomic weights then sum to the occupation. No IAO set built on a union
  of the two occupied spaces is used anywhere (a minimal basis cannot span it).
- Bond orbitals are the two-centre NBO construction done per spin. In the α manifold of the
  high-spin quintets both Fe–C hybrids are occupied, so the σ/σ* pair of that spin is localized on
  the two atoms; this is the orbital-level signature of the quintet discussed in the paper.
