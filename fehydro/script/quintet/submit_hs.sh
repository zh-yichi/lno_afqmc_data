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
#SBATCH -J fehydro_hs
#SBATCH -o %x-%j.out
#SBATCH -e %x-%j.err

# UCCSD and AFQMC/pt2CCSD with the UHF and the UCISD guide of the high-spin (quintet) [Fe(H2O)6]2+
# (run_hs_reference.py), started from the mean field in mf.chk. The two guides run one after
# the other in one process, each with its walkers sharded over the 4 GPUs of the node. UCCSD
# restarts from ccdiis.h5 if a previous job left one, and each guide writes afqmc_<guide>.json
# when it finishes. Submit from the quintet/ directory, which holds run_hs_reference.py and the
# quintet mf.chk.
#
#   sbatch submit_hs.sh                                the quintet, both guides
#   GUIDES=ucisd sbatch submit_hs.sh                   one guide
#   N_BLOCKS=200 sbatch -q debug -t 30 submit_hs.sh    a short test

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

# --- the calculation (defaults of the run script unless set at submission) ---
export GUIDES=${GUIDES:-"uhf ucisd"}

echo "Job $SLURM_JOB_ID on $(hostname) at $(date)"
nvidia-smi -L
free -g
python -c "import jax; print(jax.devices())"

cd "$SLURM_SUBMIT_DIR"
for f in run_hs_reference.py mf.chk; do
    [ -f "$f" ] || { echo "missing $f in $SLURM_SUBMIT_DIR"; exit 1; }
done

python -u run_hs_reference.py
echo "finished $(date)"
