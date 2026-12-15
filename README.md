# Data for "Local Correlation in Auxiliary-Field Quantum Monte Carlo with Perturbative Coupled-Cluster Trial Wavefunctions"

This repository holds the manuscript, the supporting information (SI), and the data and scripts behind
every table and figure of the LNO-AFQMC/pt2CCSD paper.

## Layout

| Folder | System | Paper items | Contents |
|---|---|---|---|
| `revise_paper/` | | | Current manuscript (`main.tex`) and SI (`supplementary/si.tex`) with their figures |
| `paper/` | | | Earlier version of the manuscript; most figure scripts still write here (see below) |
| `cn_size/` | N non-interacting CN radicals, STO-6G | Fig. S1 | Canonical AFQMC/pt2CCSD runs with the HF and the CISD guide (`results_product/`) |
| `cn_line/` | Chains of 6, 8 and 10 CN radicals, 6-31G | Fig. S2 | Canonical references and LNO runs at each threshold (`downlowd/cn{6,8,10}/`), run scripts |
| `water/` | (H2O)17 cluster, cc-pVDZ | Tab. I, Tab. S1, Fig. S3 | LNO logs at five thresholds and the canonical CCSD and AFQMC outputs (`results/`) |
| `fehydro/` | Fe(H2O)6 2+, singlet and quintet | Fig. 2, Tabs. S2-S4, Figs. S4-S5 | Energy tables (`fehydro_tdz_new.ipynb`), figure script, reference run scripts with the geometry |
| `isol24_dataset/` | 11 reactions of the ISOL24 set, cc-pVDZ | Tab. II, Tabs. S5-S7, Fig. S6 | Geometries, canonical and LNO results for the 22 molecules, run and analysis scripts |
| `holland/` | Iron complex **5a** and its transition state **TS** (Bhutto et al., JACS 145, 4626 (2023)) | Fig. 3, Tab. III, Tabs. S8-S15, Figs. S7-S12 | Energy tables, thermal corrections, electronic-structure analysis |
| `scripts/` | | | `collect_lno_fragments.py`, a utility that merges fragment outputs of split LNO jobs |

Table and figure numbers refer to the manuscript in `revise_paper/`.

### `cn_size/` and `cn_line/`

- `cn_size/results_product/N<n>_<guide>.{json,log,npz}`: one run per number of radicals and guiding
  wavefunction (`uhf` or `ucisd`). The JSON files hold the UHF, CCSD, FCI and AFQMC/pt2CCSD energies.
- `cn_line/downlowd/cn<n>/reference.out`: canonical calculation of the chain.
  `cn_line/downlowd/cn<n>/lno_<guide>_<threshold>/`: LNO run at one threshold, with `summary.json`
  and the fragment outputs.
- `cn_line/run_cn_line.py`, `lno_pt2.py` and the `submit_*.sh` files are the scripts that produced the runs.

### `water/`

- `results/thresh_<threshold>.log`: LNO-AFQMC/pt2CCSD run at one threshold (17 fragments). The geometry
  is printed in the PySCF input section of each log.
- `results/ref_cc.out`, `results/ref_qmc.out`: canonical MP2/CCSD and AFQMC/pt2CCSD references.

### `fehydro/`

- `fehydro_tdz_new.ipynb`: the LNO-MP2, LNO-CCSD and LNO-AFQMC/pt2CCSD energies at each threshold and the
  canonical references of both spin states, as reported in the paper. The energies are recorded as tables;
  the raw outputs of these runs are not in the repository.
- `combine_tdz_new.py`: figures and SI table rows from the same numbers.
- `script/{quintet,singlet}/`: run scripts of the canonical reference, including the geometry.
- The PNG files in this folder are older figures that the paper does not use.

### `isol24_dataset/`

This folder is a git submodule: its files live in a separate repository. Clone with
`git clone --recurse-submodules`, or run `git submodule update --init` in an existing clone, to fetch them.

- `geometry/`: structures of the full ISOL24 set; `geometry/small/` holds the 22 molecules used here.
  `ref/` has the original coordinates and the reference paper.
- `afqmc/small/<molecule>/result.json`: canonical HF, MP2, CCSD and AFQMC/pt2CCSD energies.
- `lno_afqmc/lno_small/<molecule>/thresh_<threshold>/summary.json`: LNO results at each threshold.
- `afqmc/run_isol24_small.py`, `lno_afqmc/run_lno_small.py`: run scripts. `analysis/`: scripts for the
  tables and figures.

### `holland/`

- `mol5a/mol5a_lnoafqmc_new.ipynb`, `molts/molts_lnoafqmc_new.ipynb`: mean-field energies, canonical MP2
  references and the LNO energies of the triplet and quintet states at each threshold, with the
  extrapolations. As for `fehydro/`, the energies are recorded as tables and the raw LNO-AFQMC outputs
  are not in the repository.
- `mol5a/thermo/`, `molts/thermo/`: outputs of the geometry optimizations and frequency calculations
  behind the thermal corrections (Tab. S15). `script/` has the scripts that produced them.
- `kinetics_spin_analysis.ipynb`: free energy differences and barriers of Tab. III, and a kinetic analysis
  of the two spin surfaces.
- `analysis/`: electronic-structure analysis of the B3LYP determinants (charges, natural orbitals, bond
  orders, orbital pictures) and the scripts for the **5a** tables and figures. It has its own `README.md`.

## Regenerating the tables and figures

Each script reads the data in its own folder, writes its figures and prints the corresponding table rows.

| Command | Output |
|---|---|
| `python cn_size/make_paper_fig.py` | Fig. S1 |
| `python cn_line/make_paper_fig.py` | Fig. S2 |
| `python water/make_paper_fig.py` | Fig. S3 and the rows of Tab. S1 (Tab. I) |
| `python fehydro/combine_tdz_new.py` | Fig. 2, Figs. S4-S5 and the rows of Tabs. S2-S4 |
| `python isol24_dataset/analysis/make_paper_si_tables.py` | Rows of Tabs. S5-S7 and the RMSDs of Tab. II |
| `python isol24_dataset/analysis/make_paper_si_fig.py` | Fig. S6 |
| `python holland/analysis/make_paper_si_ts.py` | Fig. 3, Fig. S7 and the rows of Tabs. S8-S11 |
| `python holland/analysis/make_si_es.py` | Tabs. S12-S14 and Figs. S8-S12 (see `holland/analysis/README.md`) |

The two CN scripts write into `revise_paper/supplementary/`. The other scripts write into `paper/` and
`paper/supplementary/`; copy the figures to `revise_paper/` to update the current manuscript. The SI
tables are maintained by hand from the printed rows.

## Conventions

- Energies are in Hartree unless a unit is given; correlation energies are relative to the HF energy of
  the same calculation.
- The LNO threshold in file and folder names is the virtual threshold; the occupied threshold is ten
  times larger.
- Stochastic errors are one standard deviation.

## Not included

- Large binary files are kept out of git (`.gitignore`): PySCF checkpoint files (`holland/chkfiles/`),
  cube and molden orbital files, and archives. The scripts in `holland/analysis/` need the checkpoint
  files of the four **5a**/**TS** states to run from scratch; their outputs (tables, `.npz`, `.csv` and
  orbital pictures) are included.
- The raw outputs of the Fe(H2O)6 2+ and **5a**/**TS** LNO-AFQMC runs (see above).

## Software

The calculations use [PySCF](https://github.com/pyscf/pyscf) (mean field, MP2, CCSD),
[PySCF-Forge](https://github.com/pyscf/pyscf-forge) (LNO), the JAX-based AFQMC code `trot`
(AFQMC/pt2CCSD and LNO-AFQMC/pt2CCSD), GPU4PySCF and geomeTRIC (geometry optimizations and frequencies)
and VESTA (orbital pictures). The analysis scripts need only NumPy and Matplotlib, except those in
`holland/analysis/`, which also need PySCF, Pillow and, for the orbital analysis, `trot`.
