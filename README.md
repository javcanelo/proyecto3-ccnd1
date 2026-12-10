# Predicción de la amplificación de *CCND1* desde embeddings TITAN en TCGA-HNSC

Proyecto 3 · Bioinformática II · Magíster en Informática Médica, Universidad de Chile · Javiera Canelo · 2026

**Pregunta.** ¿Hasta qué punto los embeddings de láminas H&E obtenidos con el modelo fundacional TITAN permiten predecir la amplificación de *CCND1* (11q13) en carcinoma escamoso de cabeza y cuello, más allá de la información que aporta el subsitio anatómico?

**Resultado principal.** AUROC en prueba 0,63 (IC 95 % 0,50 a 0,74), sin caída al validar por centro. La probabilidad predicha sigue sobre todo la carga global de alteraciones de número de copias, por lo que TITAN parece codificar un fenotipo de inestabilidad genómica más que la amplificación específica. La predicción es exploratoria y no demuestra utilidad clínica.

## Diseño

| | |
|---|---|
| Unidad de análisis | Paciente (código TCGA `TCGA-XX-XXXX`) |
| Objetivo | `CCND1_amp` = 1 si GISTIC2 thresholded = +2; 0 si −2, −1, 0 o +1 |
| Inclusión | Paciente TCGA-HNSC con GISTIC2 y al menos una lámina diagnóstica (`DX`) de tumor primario (`01`) en el archivo TITAN |
| Exclusión | Sin lámina en el archivo TITAN (78), sin lámina DX de tumor primario (0), sin subsitio (0). Nunca se clasifica como negativo a un paciente sin resultado válido |
| Muestra final | 444 pacientes, 106 amplificados (23,9 %), 466 láminas |
| Agregación | Promedio de los embeddings de las láminas de cada paciente |
| Partición | 75 % entrenamiento / 25 % prueba por paciente, estratificada por etiqueta y subsitio, semilla 2026 |
| Modelo | Estandarización + regresión logística L2 (`class_weight="balanced"`), `C` elegido por validación cruzada interna |
| Comparadores | Clase mayoritaria, modelo de subsitio, control positivo (laringe frente a cavidad oral) |

## Datos

Los datos **no se incluyen en el repositorio** (licencias y tamaño). Se descargan en `data/`.

| Archivo en `data/` | Fuente | Versión / identificador |
|---|---|---|
| `TCGA_TITAN_features.pkl` | Hugging Face [`MahmoodLab/TITAN`](https://huggingface.co/MahmoodLab/TITAN) (acceso controlado, licencia CC-BY-NC-ND 4.0) | Embeddings de lámina, 11.658 láminas TCGA × 768 dimensiones |
| `HNSC_gistic2_thresholded.tsv.gz` | UCSC Xena, hub TCGA | `TCGA.HNSC.sampleMap/Gistic2_CopyNumber_Gistic2_all_thresholded.by_genes`, versión 2017-09-08 |
| `HNSC_clinicalMatrix.tsv` | UCSC Xena, hub TCGA | `TCGA.HNSC.sampleMap/HNSC_clinicalMatrix` |
| `HNSC_gistic2_continuo.tsv.gz` (opcional, notebook 6) | UCSC Xena, hub TCGA | `TCGA.HNSC.sampleMap/Gistic2_CopyNumber_Gistic2_all_data_by_genes` |
| `HNSC_HiSeqV2.tsv.gz` (opcional, notebooks 6, 7 y 8) | UCSC Xena, hub TCGA | `TCGA.HNSC.sampleMap/HiSeqV2` |
| `HNSC_RPPA.tsv.gz` (opcional, notebook 8) | UCSC Xena, hub TCGA | `TCGA.HNSC.sampleMap/RPPA` |
| `uni2h/TCGA/…HNSC….tar.gz` y `uni2h/CPTAC/…HNSC….tar.gz` (notebooks 9 a 11) | Hugging Face [`MahmoodLab/UNI2-h-features`](https://huggingface.co/datasets/MahmoodLab/UNI2-h-features) (acceso controlado, licencia CC-BY-NC-ND 4.0) | Features de parche UNI2-h, 1536 dimensiones, 256 × 256 px a 20x |
| `cptac/HS_CPTAC_HNSCC_*.cct` y `cptac/HS_CPTAC_HNSCC_CLI.tsi` (notebook 11) | [LinkedOmics, CPTAC-HNSCC](https://www.linkedomics.org/data_download/CPTAC-HNSCC/) | Número de copias GISTIC2 (umbral y log2), ARN, proteoma TMT y clínica |

Descarga de los archivos de Xena:

```bash
mkdir -p data && cd data
X=https://tcga.xenahubs.net/download/TCGA.HNSC.sampleMap
wget -O HNSC_gistic2_thresholded.tsv.gz "$X/Gistic2_CopyNumber_Gistic2_all_thresholded.by_genes.gz"
wget -O HNSC_clinicalMatrix.tsv          "$X/HNSC_clinicalMatrix"
wget -O HNSC_gistic2_continuo.tsv.gz     "$X/Gistic2_CopyNumber_Gistic2_all_data_by_genes.gz"
wget -O HNSC_HiSeqV2.tsv.gz              "$X/HiSeqV2.gz"
wget -O HNSC_RPPA.tsv.gz                 "$X/RPPA.gz"
```

El archivo TITAN requiere solicitar acceso en Hugging Face y un token de lectura:

```bash
huggingface-cli login
huggingface-cli download MahmoodLab/TITAN TCGA_TITAN_features.pkl --local-dir data
```

Features UNI2-h (pedir acceso con el correo institucional; descarga solo los archivos de cabeza y cuello, unas decenas de GB):

```bash
python - <<'EOF2'
import re
from huggingface_hub import list_repo_files, hf_hub_download
r = "MahmoodLab/UNI2-h-features"
fs = [f for f in list_repo_files(r, repo_type="dataset") if re.search(r"^(TCGA|CPTAC)/.*HN", f)]
print(fs)
for f in fs:
    hf_hub_download(r, f, repo_type="dataset", local_dir="data/uni2h")
EOF2
```

Datos moleculares de CPTAC-HNSCC:

```bash
mkdir -p data/cptac && cd data/cptac
L=https://www.linkedomics.org/data_download/CPTAC-HNSCC
for f in HS_CPTAC_HNSCC_SCNA_call_gene_level.cct HS_CPTAC_HNSCC_SCNA_log2_gene_level.cct \
         HS_CPTAC_HNSCC_RNAseq_RSEM_UQ_log2_Tumor.cct HS_CPTAC_HNSCC_Proteomics_TMT_Gene_level_Tumor.cct HS_CPTAC_HNSCC_CLI.tsi; do
    wget -O "$f" "$L/$f"
done
```

> ⚠️ `data/` y `results/` están en `.gitignore`. **No subir el `.pkl` de TITAN a GitHub.**

## Ambiente

```bash
micromamba create -y -f environment.yml
micromamba activate proyecto3
```

Python 3.11 con numpy, pandas, scipy, scikit-learn, matplotlib, jupyterlab, ipykernel y nbconvert (versiones resueltas por conda-forge).

## Ejecución

Los notebooks son autocontenidos y se ejecutan **en orden** (cada uno lee lo que generó el anterior).

| Notebook | Contenido |
|---|---|
| `01_cohorte_qc.ipynb` | Construcción de la referencia, exclusiones, control de calidad de embeddings y etiqueta, huella de centro |
| `02_particion_exploracion.ipynb` | Partición por paciente, PCA y señal univariada (solo entrenamiento) |
| `03_modelos.ipynb` | Validación cruzada anidada 5 × 10 en entrenamiento, líneas base, control positivo, permutación |
| `04_centro_umbral.ipynb` | Validación agrupada por centro, umbral de Youden y matriz de confusión |
| `05_modelo_final.ipynb` | Selección del modelo, ajuste final y **evaluación única en prueba** con IC por bootstrap |
| `06_errores.ipynb` | Análisis de errores: gradiente de número de copias, expresión, carga de alteraciones, variables clínicas, casos extremos |
| `07_exploracion_extra.ipynb` | Exploración adicional: inestabilidad frente a *CCND1*, HPV, centro por centro, curva de aprendizaje, PCA |
| `08_niveles_ccnd1.ipynb` | *CCND1* a nivel de gen, ARN y proteína: concordancia entre niveles y qué nivel predice TITAN |
| `09_uni2h_features.ipynb` | Features UNI2-h de TCGA-HNSC y CPTAC-HNSCC, promedio por lámina y por paciente |
| `10_uni2h_tcga.ipynb` | Todo el análisis de TCGA con UNI2-h, misma cohorte y partición; comparación pareada con TITAN en prueba |
| `11_cptac_externa.ipynb` | Validación externa en CPTAC-HNSCC (entrenado en TCGA): amplificación, ARN, proteína y carga; concordancia gen, ARN y proteína |

Local:

```bash
bash run_entrega2.sh                    # ejecuta los 11 notebooks y guarda HTML en results/html/
REPS=2 N_PERM=20 N_BOOT=200 bash run_entrega2.sh   # prueba rápida
```

En el cluster Kutral:

```bash
sbatch kutral_entrega2.sbatch
```

### Parámetros

| Parámetro | Valor | Dónde |
|---|---|---|
| Semilla | 2026 | todos los notebooks |
| Partición | 75/25, estratificada por etiqueta y subsitio | notebook 2 |
| Validación cruzada | 5 pliegues × `REPS` = 10 repeticiones | notebooks 3, 4, 5, 7 |
| Grilla de `C` | 10⁻⁴ a 1 (notebook 3); 10⁻⁶ a 1, 13 valores (notebooks 4 y 5) | |
| Permutaciones | `N_PERM` = 200 | notebook 3 |
| Bootstrap | `N_BOOT` = 1.000, estratificado por clase | notebook 5 |
| Umbral | Índice de Youden sobre predicciones fuera de pliegue de entrenamiento | notebook 5 |

## Estructura

```
data/          datos crudos (no versionados)
metadata/      cohorte_preliminar.tsv, cohorte_final.tsv, exclusiones.tsv, particion.tsv, diccionario_datos.md
notebooks/     01 a 11
results/       tablas, figuras, JSON y HTML generados (no versionados)
informes/      entrega1, entrega2 y final (el texto lee las cifras exportadas por los notebooks)
```

El diccionario de variables está en [`metadata/diccionario_datos.md`](metadata/diccionario_datos.md) y la evaluación por paciente en prueba en `results/tablas/predicciones_prueba.tsv`.

## Referencia principal

Ding, T., *et al.* (2025). A multimodal whole-slide foundation model for pathology. *Nature Medicine*. https://doi.org/10.1038/s41591-025-03982-3
