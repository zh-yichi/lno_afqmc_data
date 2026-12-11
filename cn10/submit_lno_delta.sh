#!/bin/bash
#SBATCH --job-name=cn10lno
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

# LNO-AFQMC/pt2CCSD (UCISD and UHF guide) of the (CN)10 ring in 6-31G at every LNO threshold:
# one process per threshold and guide (lno_pt2.py; the system, the length of the run and the
# outlier handling are the constants at the top of that file). The mean field is read from the
# mf.chk that run_cn_ring.py (submit_cn_ring_delta.sh) writes in this same directory; it has to
# be there before this job starts.
# A threshold with a summary.json is skipped, so a resubmission after a time-out resumes with
# the unfinished one. Submit from the directory holding lno_pt2.py.
#
#   sbatch submit_lno_delta.sh

# --- the settings of this job (fixed here, not taken from the submitting shell) ---
THRESHOLDS="1e-5 3e-6 1e-6 3e-7 1e-7"      # loosest first
GUIDES="ucisd uhf"                         # both guides at one threshold before the next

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
# what lno_pt2.py reads from the environment: all at its defaults
unset N_WALKERS MIN_BLOCKS TARGET_ERROR

echo "Job $SLURM_JOB_ID on $(hostname) at $(date)"
nvidia-smi -L
python -c "import jax; print(jax.devices())"

cd "$SLURM_SUBMIT_DIR"
[ -f lno_pt2.py ] || { echo "missing lno_pt2.py in $SLURM_SUBMIT_DIR"; exit 1; }
if [ ! -f mf.chk ]; then
    echo "mf.chk not found in $PWD: submit submit_cn_ring_delta.sh here first and wait for its SCF"
    exit 1
fi

for t in $THRESHOLDS; do
    for g in $GUIDES; do
        run=lno_${g}_$t
        if [ -f $run/summary.json ]; then
            echo "thresh $t, $g guide: done already, skipped"
            continue
        fi
        echo "thresh $t, $g guide: started $(date)"
        python -u lno_pt2.py $t $g > $run.log 2>&1
        status=$?
        if [ $status -ne 0 ]; then
            echo "thresh $t, $g guide: FAILED (exit $status), see $run.log" | tee -a lno_summary.out
            continue
        fi
        tail -1 $run.log | tee -a lno_summary.out
    done
done
echo "finished $(date)"
