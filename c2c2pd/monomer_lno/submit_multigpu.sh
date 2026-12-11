#!/bin/bash
#SBATCH -A jcap_g
#SBATCH -C gpu&hbm80g
##SBATCH -C gpu
##SBATCH -q regular
#SBATCH -q premium
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH -c 128
#SBATCH --gpus-per-node=4
#SBATCH --mem=0
#SBATCH -t 48:00:00
#SBATCH -J c2lno
#SBATCH -o %x-%j.out
#SBATCH -e %x-%j.err

# LNO-AFQMC/pt2CCSD (UCISD guide) of Cr(CO)6 at every LNO threshold: one pipelined process
# per threshold (lno_ucisd_multigpu.py), its walkers over the 4 GPUs, the CPU stage (LNO,
# fragment MP2 / CCSD) on the 64 cores behind the GPU stage. Submit from the directory
# holding umf.chk and lno_ucisd_multigpu.py; a threshold with a summary.json is skipped,
# so a resubmission after a time-out resumes with the unfinished one.

# Resources: whole node = 64 physical cores (128 hardware threads),
# 256 GB host DDR4 (--mem=0 = all of it), 4x A100 80GB (hbm80g nodes).

# --- environment (self-contained; conda activation sets
#     PYSCF_EXT_PATH and LD_LIBRARY_PATH for you) ---
unset PYTHONPATH
source /global/common/software/jcap/zhyichi/miniconda3/bin/activate pyscf

# --- CPU threading: one thread per physical core (64 on a GPU node) ---
export OMP_NUM_THREADS=64
export OMP_PLACES=cores
export OMP_PROC_BIND=spread
export MKL_NUM_THREADS=64

export PYTHONPATH=/global/homes/z/zhyichi/software/pyscf:/global/homes/z/zhyichi/software/trot:$PYTHONPATH
export PYSCF_EXT_PATH=/global/homes/z/zhyichi/software/pyscf-forge

# --- PySCF scratch files: compute nodes have no local disk, /tmp is RAM ---
export PYSCF_TMPDIR=/tmp/pyscf_tmp/$SLURM_JOB_ID
mkdir -p $PYSCF_TMPDIR

# --- record what ran ---
echo "Job $SLURM_JOB_ID on $(hostname) at $(date)"
nvidia-smi -L
free -g
python -c "import jax; print(jax.devices())"

# --- the thresholds, loosest first ---
cd $SLURM_SUBMIT_DIR
THRESHOLDS=${THRESHOLDS:-"3e-5 1.8e-5 1e-5 6e-6 3e-6 1e-6"}
for t in $THRESHOLDS; do
    if [ -f thresh_$t/summary.json ]; then
        echo "thresh $t: done already, skipped"
        continue
    fi
    echo "thresh $t: started $(date)"
    python -u lno_hfpt2.py $t > thresh_$t.log 2>&1
    tail -1 thresh_$t.log | tee -a lno_multigpu.out
done
echo "finished $(date)"

rm -rf $PYSCF_TMPDIR
