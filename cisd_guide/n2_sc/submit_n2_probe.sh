#!/bin/bash
#SBATCH -A jcap_g
#SBATCH -C gpu&hbm80g
#SBATCH -q regular
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH -c 128
#SBATCH --gpus-per-node=4
#SBATCH --mem=0
#SBATCH -t 24:00:00
#SBATCH -J n2probe
#SBATCH -o %x-%j.out
#SBATCH -e %x-%j.err

# HF and CISD guided AFQMC/pt2CCSD of N non-interacting N2 (2.4 bohr, STO-6G, frozen core),
# N = 1, 3, 5, 10, 15, 20, 25, with the probe of the force bias, the phase and the importance
# function (n2_product_probe.py; needs a trot with AfqmcMixed(probe=True)).
#
# The calculations (N, guide) run one after the other, the small ones first, each in its
# own process with its walkers sharded over the 4 GPUs. A finished calculation leaves results_n/N<N>_<guide>.json and is skipped by a later job,
# so a resubmission after a time-out continues with the ones that are left. Submit from
# the directory holding n2_product_probe.py.
#
#   sbatch submit_n2_probe.sh                        all of them
#   NS="1 3" N_BLOCKS=200 sbatch submit_n2_probe.sh  a short test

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

# --- the calculations (defaults of n2_product_probe.py unless set at submission) ---
export NS=${NS:-"1 3 5 10 15 20 25"}
export GUIDES=${GUIDES:-"rhf cisd"}
export OUTDIR=${OUTDIR:-results_n}

echo "Job $SLURM_JOB_ID on $(hostname) at $(date)"
nvidia-smi -L
free -g
python -c "import jax; print(jax.devices())"

cd "$SLURM_SUBMIT_DIR"
mkdir -p "$OUTDIR"

python -u n2_product_probe.py worker

python n2_product_probe.py collect | tee "$OUTDIR/summary.txt"
echo "finished $(date)"
