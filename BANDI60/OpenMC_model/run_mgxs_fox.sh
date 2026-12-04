#!/bin/bash

#SBATCH --job-name=BANDI60_MGXS
#SBATCH --account=ec12
#SBATCH --partition=normal

#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G

#SBATCH --time=0-2:00:00

#SBATCH --output=log/mgxs_fox_%j.out
#SBATCH --error=log/mgxs_fox_%j.err


set -euo pipefail


# ============================================================
# BANDI-60 OpenMC MGXS calculation on FOX
# ============================================================

cd "$HOME/Master_Thesis/BANDI60/OpenMC_model"


# OpenMC environment
export PATH="$HOME/envs/openmc-env/bin:$PATH"

# Nuclear data
export OPENMC_CROSS_SECTIONS="$HOME/nuclear_data/endfb-vii.1-hdf5/cross_sections.xml"

# OpenMP threads = CPUs allocated by Slurm
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"


echo "============================================================"
echo "BANDI-60 OpenMC MGXS calculation"
echo "============================================================"
echo "Date:              $(date)"
echo "Hostname:          $(hostname)"
echo "Working directory: $(pwd)"
echo "Python:            $(which python)"
echo "OpenMC:            $(which openmc)"
echo "OpenMC version:    $(openmc --version | head -n 1)"
echo "Cross sections:    $OPENMC_CROSS_SECTIONS"
echo "SLURM job ID:      $SLURM_JOB_ID"
echo "CPUs allocated:    $SLURM_CPUS_PER_TASK"
echo "OMP threads:       $OMP_NUM_THREADS"
echo "============================================================"


python calculate_material_mgxs.py


echo
echo "============================================================"
echo "MGXS calculation finished"
echo "Date: $(date)"
echo "============================================================"
