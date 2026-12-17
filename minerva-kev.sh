#!/bin/bash
#SBATCH --partition=long
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=4
#SBATCH --output=kev_%j.out

set -e
: "${KEV_DIR:?Set KEV_DIR to the folder of the Kev checkout}"
export KEV_DEVICE_PROBE_TIMEOUT=3600
export PYTHONPATH="$KEV_DIR"
echo "job $SLURM_JOB_ID $* start $(date)"
"$KEV_DIR/.venv/bin/python" "$@"
echo "end $(date)"
