#!/usr/bin/env bash
# Ejecuta los once notebooks en orden, guarda sus salidas y exporta una copia en HTML.
# Uso:  bash run_entrega2.sh                       (desde la raíz del repo, ambiente proyecto3 activo)
#       REPS=2 N_PERM=20 bash run_entrega2.sh      (prueba rápida)
set -euo pipefail
cd "$(dirname "$0")"
# DESDE=09 bash run_entrega2.sh   corre solo desde el notebook 09 en adelante
DESDE=${DESDE:-01}
mkdir -p results/html
for nb in 01_cohorte_qc 02_particion_exploracion 03_modelos 04_centro_umbral 05_modelo_final 06_errores 07_exploracion_extra 08_niveles_ccnd1 09_uni2h_features 10_uni2h_tcga 11_cptac_externa; do
    [[ "${nb:0:2}" < "$DESDE" ]] && continue
    echo "=== ${nb} ==="
    jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 "notebooks/${nb}.ipynb"
    jupyter nbconvert --to html --output-dir results/html "notebooks/${nb}.ipynb"
done
echo "Listo. Notebooks ejecutados, HTML en results/html, cifras en informes/entrega2/"
