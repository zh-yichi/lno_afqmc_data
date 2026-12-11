#!/bin/bash
#SBATCH -A jcap_g
#SBATCH -C gpu
#SBATCH -q regular
##SBATCH -q premium
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH -c 128
#SBATCH --gpus-per-node=4
#SBATCH --mem=0
#SBATCH -t 48:00:00
#SBATCH -J holland_tz
#SBATCH -o %x-%j.out
#SBATCH -e %x-%j.err

# CPU-only DF-UHF job on a Perlmutter GPU node, charged to the GPU allocation.
#
#   sbatch submit_nersc.sh <name>        # runs <name>_uhf.py, e.g. mol5a_triplet
#
# submitted from the directory that holds <name>_uhf.py.  The job runs in that directory,
# so it must be on $PSCRATCH with ~250 GB free for the DF integrals (<name>_cderi_tz.h5).
#
# Why these options (docs.nersc.gov/jobs/policy, /systems/perlmutter/running-jobs):
#   - A GPU node is charged per node-hour whether or not the GPUs are used, and a job on
#     GPU nodes must request GPUs.  In the regular QOS the node is exclusive, so the whole
#     node is taken: 64 physical cores (128 hardware threads), 256 GB, 4 GPUs (left idle).
#   - -C gpu, not gpu&hbm80g: the 80 GB nodes only have more GPU memory, and they are
#     256 of the 1792 GPU nodes, so asking for them only lengthens the queue wait.
#   - regular (QOS factor 1) rather than premium (factor 2, then 4); 48 h is the limit.
#   - The shared QOS costs the same per core: 2 GPUs = 32 cores, 128 GB at half the charge.

NAME=${1:-mol5a_triplet}
RUN_DIR=$SLURM_SUBMIT_DIR

# --- environment (self-contained; conda activation sets
#     PYSCF_EXT_PATH and LD_LIBRARY_PATH for you) ---
unset PYTHONPATH
source /global/homes/z/zhyichi/tools/miniconda3/bin/activate pyscf

# --- CPU threading: one thread per physical core (64 on a GPU node) ---
export OMP_NUM_THREADS=64
export OMP_PLACES=cores
export OMP_PROC_BIND=spread
export MKL_NUM_THREADS=64

export PYTHONPATH=/global/homes/z/zhyichi/software/pyscf:$PYTHONPATH
export PYSCF_EXT_PATH=/global/homes/z/zhyichi/software/pyscf-forge

# --- PySCF scratch files: compute nodes have no local disk, /tmp is RAM ---
cd $RUN_DIR || exit 1
export PYSCF_TMPDIR=$RUN_DIR/tmp_$SLURM_JOB_ID
mkdir -p $PYSCF_TMPDIR

# --- record what ran ---
echo "Job $SLURM_JOB_ID on $(hostname) at $(date)"
echo "running ${NAME}_uhf.py in $(pwd -P)"
free -g

srun -n 1 -c 128 --cpu-bind=cores python -u ${NAME}_uhf.py >> ${NAME}_uhf.out

rm -rf $PYSCF_TMPDIR
