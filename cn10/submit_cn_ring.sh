#!/bin/bash
#SBATCH -A jcap_g
#SBATCH -C gpu&hbm80g
#SBATCH -q premium
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH -c 128
#SBATCH --gpus-per-node=4
#SBATCH --mem=0
#SBATCH -t 24:00:00
#SBATCH -J cn10
#SBATCH -o %x-%j.out
#SBATCH -e %x-%j.err

# Stable high spin UHF, UCCSD and AFQMC/pt2CCSD with the UHF and the UCISD guide of the (CN)10
# ring (run_cn_ring.py). The job runs the SCF itself (monomer guess, second order SCF, stability
# analysis) and writes mf.chk; no checkfile has to be uploaded. The two guides run one after the
# other in one process, each with its walkers sharded over the 4 GPUs of the node. A resubmitted
# job reads the mf.chk and restarts UCCSD from the ccdiis.h5 that the previous job left, and
# each guide writes afqmc_<guide>.json when it finishes. Submit from the directory holding
# run_cn_ring.py.
#
#   sbatch submit_cn_ring.sh                                both guides
#   GUIDES=ucisd sbatch submit_cn_ring.sh                   one guide
#   N_BLOCKS=200 sbatch -q debug -t 30 submit_cn_ring.sh    a short test

# --- environment ---
unset PYTHONPATH
source /global/common/software/jcap/zhyichi/miniconda3/bin/activate pyscf
export PYTHONPATH=/global/homes/z/zhyichi/software/pyscf:/global/homes/z/zhyichi/software/trot:$PYTHONPATH
export PYSCF_EXT_PATH=/global/homes/z/zhyichi/software/pyscf-forge

# --- CPU threading: one thread per physical core (64 on a GPU node) ---
export OMP_NUM_THREADS=64
export OMP_PLACES=cores
export OMP_PROC_BIND=spread
export MKL_NUM_THREADS=64

# --- PySCF scratch files: compute nodes have no local disk, /tmp is RAM ---
export PYSCF_TMPDIR=/tmp/pyscf_tmp/$SLURM_JOB_ID
mkdir -p "$PYSCF_TMPDIR"

# --- the calculation (defaults of run_cn_ring.py unless set at submission) ---
export N_MOL=${N_MOL:-10}
export BASIS=${BASIS:-6-31g}
export GUIDES=${GUIDES:-"uhf ucisd"}

echo "Job $SLURM_JOB_ID on $(hostname) at $(date)"
nvidia-smi -L
free -g
python -c "import jax; print(jax.devices())"

cd "$SLURM_SUBMIT_DIR"
[ -f run_cn_ring.py ] || { echo "missing run_cn_ring.py in $SLURM_SUBMIT_DIR"; exit 1; }
[ -f mf.chk ] && echo "mf.chk found: the SCF is skipped" || echo "no mf.chk: the job runs the SCF first"

python -u run_cn_ring.py
echo "finished $(date)"
