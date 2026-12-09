#!/bin/bash

#SBATCH --job-name=BANDI60_OpenMOC
#SBATCH --account=ec12
#SBATCH --partition=normal

#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G

#SBATCH --time=0-8:00:00

#SBATCH --output=log/openmoc_fox_%j.out
#SBATCH --error=log/openmoc_fox_%j.err


set -euo pipefail


# ============================================================
# BANDI-60 OpenMOC calculation on FOX
# ============================================================

cd "$HOME/Master_Thesis/BANDI60/OpenMOC_model"

# OpenMOC environment
export PATH="$HOME/envs/openmoc-env/bin:$PATH"

# Non-interactive plotting on compute node
export MPLBACKEND=Agg

# OpenMP
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"


echo "============================================================"
echo "BANDI-60 OpenMOC calculation"
echo "============================================================"
echo "Date:              $(date)"
echo "Hostname:          $(hostname)"
echo "Working directory: $(pwd)"
echo "Python:            $(which python)"
echo "OpenMOC:           $(python -c 'import openmoc; print(openmoc.__file__)')"
echo "SLURM job ID:      $SLURM_JOB_ID"
echo "CPUs allocated:    $SLURM_CPUS_PER_TASK"
echo "OMP threads:       $OMP_NUM_THREADS"
echo "============================================================"


python -u core_run.py \
    -a 4 \
    -p 4 \
    -s 0.5 \
    -l 0.5 \
    -t "$SLURM_CPUS_PER_TASK" \
    -i 2500 \
    -c 1e-5


echo
echo "============================================================"
echo "OpenMOC calculation finished"
echo "Date: $(date)"
echo "============================================================"
