#!/bin/bash
#SBATCH --job-name=cnprod
#SBATCH --partition=gpuH200x8
#SBATCH --mem=200G
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --constraint="scratch"
#SBATCH --gpus-per-node=1
#SBATCH --gpu-bind=closest   # select a cpu close to gpu on pci bus topology
#SBATCH --account=bdka-delta-gpu    # my account
#SBATCH --no-requeue
#SBATCH -t 48:00:00
#SBATCH -e %x-%j.err
#SBATCH -o %x-%j.out

# UHF and UCISD guided AFQMC/pt2CCSD of N non-interacting CN in the high spin state 2S = N
# (1.17 A, STO-6G, frozen core), N = 1, 3, 5, 8, 12, 16, 20, built as a product of one CN, with
# the probe of the force bias, the phase and the importance function (cn_product.py; needs a
# trot with AfqmcMixed(probe=True); all the settings are the constants at the top of that file).
#
# The calculations (N, guide) run one after the other, the small ones first, each in its own
# process. A finished calculation leaves results_product/N<N>_<guide>.json and is skipped by a
# later job, so a resubmission after a time-out continues with the ones that are left. Submit
# from the directory holding cn_product.py.
#
#   sbatch submit_cn_product.sh

module purge

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK

export TMPDIR=/u/yzhang65/myscratch/tmp
source /projects/bdka/yzhang65/software/miniconda3/etc/profile.d/conda.sh
conda activate pyscf

export PYTHONPATH=/u/yzhang65/myprojects/software/pyscf:/u/yzhang65/myprojects/software/trot:$PYTHONPATH
export PYSCF_EXT_PATH=/u/yzhang65/myprojects/software/pyscf-forge
export PYSCF_TMPDIR=/projects/bdka/yzhang65/scratch/pyscf
unset LD_LIBRARY_PATH
export JAX_ENABLE_X64=True
export XLA_PYTHON_CLIENT_PREALLOCATE=false

echo "Job $SLURM_JOB_ID on $(hostname) at $(date)"
nvidia-smi -L
python -c "import jax; print(jax.devices())"

cd "$SLURM_SUBMIT_DIR"
[ -f cn_product.py ] || { echo "missing cn_product.py in $SLURM_SUBMIT_DIR"; exit 1; }

# the calculations not done yet, then the table -> results_product/summary.txt
python -u cn_product.py worker
echo "finished $(date)"
