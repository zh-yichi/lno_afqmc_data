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
#SBATCH -t 24:00:00
#SBATCH -J cn10lno
#SBATCH -o %x-%j.out
#SBATCH -e %x-%j.err

# LNO-AFQMC/pt2CCSD (UCISD and UHF guide) of the (CN)10 ring at every LNO threshold: one
# pipelined process per threshold and guide (lno_pt2.py), its walkers over the 4 GPUs, the CPU
# stage (LNO, fragment MP2 / CCSD) on the 64 cores behind the GPU stage. Submit from the
# directory holding lno_pt2.py; the mean field is read from ../ref/mf.chk (the chkfile written
# by run_cn_ring.py). A threshold with a summary.json is skipped, so a resubmission after a
# time-out resumes with the unfinished one.
#
#   sbatch submit_lno.sh
#   THRESHOLDS="1e-5 3e-6" GUIDES=ucisd sbatch submit_lno.sh
#   MF_CHK=/path/to/mf.chk sbatch submit_lno.sh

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

cd $SLURM_SUBMIT_DIR
# --- the system (defaults of lno_pt2.py unless set at submission) ---
export N_MOL=${N_MOL:-10}
export BASIS=${BASIS:-6-31g}
export MF_CHK=${MF_CHK:-../ref/mf.chk}
if [ ! -f $MF_CHK ]; then
    echo "$MF_CHK not found (from $PWD): run run_cn_ring.py in ../ref first, or set MF_CHK"
    rm -rf $PYSCF_TMPDIR
    exit 1
fi

# --- the thresholds, loosest first; both guides at one threshold before the next ---
THRESHOLDS=${THRESHOLDS:-"1e-5 3e-6 1e-6 3e-7 1e-7"}
GUIDES=${GUIDES:-"ucisd uhf"}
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
            echo "thresh $t, $g guide: FAILED (exit $status), see $run.log" | tee -a lno_multigpu.out
            continue
        fi
        tail -1 $run.log | tee -a lno_multigpu.out
    done
done
echo "finished $(date)"

rm -rf $PYSCF_TMPDIR
