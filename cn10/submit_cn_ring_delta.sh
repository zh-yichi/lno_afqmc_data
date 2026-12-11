#!/bin/bash
#SBATCH --job-name=cn10ring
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

# Stable high spin UHF, UCCSD and AFQMC/pt2CCSD with the UHF and the UCISD guide of the (CN)10
# ring in 6-31G (run_cn_ring.py; the system, the guides, the length of the run and the outlier
# handling are the constants at the top of that file). The job runs the SCF itself and writes
# mf.chk; a resubmitted job reads the mf.chk and restarts UCCSD from the ccdiis.h5 that the
# previous job left. The two guides run one after the other in one process, and each writes
# afqmc_<guide>.json when it finishes. Submit from the directory holding run_cn_ring.py.
#
#   sbatch submit_cn_ring_delta.sh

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
unset N_WALKERS   # the only setting run_cn_ring.py reads from the environment: its default, 300

echo "Job $SLURM_JOB_ID on $(hostname) at $(date)"
nvidia-smi -L
python -c "import jax; print(jax.devices())"

cd "$SLURM_SUBMIT_DIR"
[ -f run_cn_ring.py ] || { echo "missing run_cn_ring.py in $SLURM_SUBMIT_DIR"; exit 1; }
[ -f mf.chk ] && echo "mf.chk found: the SCF is skipped" || echo "no mf.chk: the job runs the SCF first"

python -u run_cn_ring.py > cn_ring.out 2>&1
echo "finished $(date)"
