#!/bin/bash
# Envío al cluster Kutral:  sbatch kutral_entrega2.sbatch
# Ajusta la partición si tu cuenta usa una específica (sinfo para verlas).
#SBATCH --job-name=p3_entrega2
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=results/logs/slurm_%j.out

eval "$(micromamba shell hook --shell bash)"
micromamba activate proyecto3
export N_JOBS=${SLURM_CPUS_PER_TASK:-4}
export DESCARGAR=0   # en los nodos de cálculo no hay internet; descargar antes en el nodo de acceso
bash run_entrega2.sh
