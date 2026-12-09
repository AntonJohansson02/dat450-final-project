#!/bin/bash
#SBATCH --partition=long
#SBATCH --gres=gpu:L4:1
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=4
#SBATCH --output=generate_%j.out

set -e
.venv/bin/python generate.py "$@" --stop-after-minutes 100
