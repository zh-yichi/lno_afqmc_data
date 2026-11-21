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
#SBATCH -J crco6
#SBATCH -o %x-%j.out
#SBATCH -e %x-%j.err

# AFQMC/pt2CCSD of Cr(CO)6 with the UHF and the UCISD guide (run_reference.py), restarted
# from umf.chk and ccdiis.h5, without clamping or rejecting single walkers. The two guides
# run one after the other in one process, each with its walkers sharded over the 4 GPUs of
# the node (trot.sharding.make_data_mesh in run_reference.py). Submit from the directory
# holding run_reference.py, umf.chk and ccdiis.h5.
#
#   sbatch submit_crco6.sh                 both guides
#   GUIDES=ucisd sbatch submit_crco6.sh    one guide (it writes afqmc_<guide>.json)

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

export GUIDES=${GUIDES:-"uhf ucisd"}

echo "Job $SLURM_JOB_ID on $(hostname) at $(date)"
nvidia-smi -L
free -g
python -c "import jax; print(jax.devices())"

cd "$SLURM_SUBMIT_DIR"
for f in umf.chk ccdiis.h5; do
    [ -f "$f" ] || { echo "missing $f in $SLURM_SUBMIT_DIR"; exit 1; }
done

python -u run_reference.py
echo "finished $(date)"
