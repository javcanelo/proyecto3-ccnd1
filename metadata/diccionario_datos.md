# Diccionario de datos · Proyecto 3 (CCND1 en TCGA-HNSC)

Unidad de análisis: **paciente** (código TCGA de 12 caracteres, `TCGA-XX-XXXX`).

## Fuentes

| Fuente | Archivo local (`data/`, fuera de Git) | Origen y versión |
|---|---|---|
| Embeddings TITAN | `TCGA_TITAN_features.pkl` | Hugging Face `MahmoodLab/TITAN` (Ding et al., 2025). 11.658 láminas TCGA × 768 dimensiones, un vector por lámina. Licencia CC-BY-NC-ND 4.0. No se sube a GitHub. |
| Número de copias | `HNSC_gistic2_thresholded.tsv.gz` | UCSC Xena, `TCGA.HNSC.sampleMap/Gistic2_CopyNumber_Gistic2_all_thresholded.by_genes`, versión 2017-09-08, pipeline FIREHOSE 2016-01-28. 522 muestras de tumor primario. |
| Clínica | `HNSC_clinicalMatrix.tsv` | UCSC Xena, `TCGA.HNSC.sampleMap/HNSC_clinicalMatrix`. |
| Centros | (tabla en el notebook 04) | GDC, *TCGA Code Tables · Tissue Source Site Codes*. |

## `metadata/cohorte_final.tsv` (444 pacientes)

| Columna | Tipo | Descripción |
|---|---|---|
| `patient` | texto | Código TCGA del paciente. |
| `CCND1` | entero −2 a +2 | Valor GISTIC2 *thresholded* de *CCND1*: −2 deleción profunda, −1 pérdida, 0 neutro, +1 ganancia de bajo nivel, +2 amplificación. |
| `CTTN`, `FGF19`, `ANO1` | entero −2 a +2 | Igual para otros genes del amplicón 11q13, usados para verificar la coherencia de la etiqueta. |
| `CCND1_amp` | 0/1 | **Variable objetivo.** 1 si `CCND1` = +2 (amplificado), 0 si −2, −1, 0 o +1. |
| `subsitio` | categoría | Cavidad oral, Laringe, Orofaringe o Hipofaringe, agrupado desde `anatomic_neoplasm_subdivision` de la clínica. |
| `tss` | texto | Centro de origen (*tissue source site*), caracteres 6 y 7 del código TCGA. |
| `n_laminas` | entero | Número de láminas `DX` de tumor primario (`01`) promediadas para ese paciente. |

## `metadata/exclusiones.tsv` (522 pacientes con GISTIC2)

| Columna | Descripción |
|---|---|
| `patient` | Código TCGA del paciente. |
| `motivo` | `Incluido`, `Sin lámina en el archivo TITAN`, `Sin lámina DX de tumor primario` o `Sin subsitio anatómico`. Los pacientes sin resultado válido se excluyen y **nunca** se clasifican como negativos. |

## `metadata/particion.tsv` (444 pacientes)

| Columna | Descripción |
|---|---|
| `patient` | Código TCGA del paciente. |
| `particion` | `entrenamiento` (75 %) o `prueba` (25 %), estratificada por `CCND1_amp` y `subsitio`, semilla 2026. Todas las láminas de un paciente quedan en la misma partición. |
| `pliegue` | 0 a 4 para los pliegues internos de entrenamiento; −1 en prueba. |

## Reglas

* **Láminas incluidas**: solo diagnósticas (`DX`) de tumor primario (código de muestra `01`).
* **Agregación**: promedio de los embeddings de todas las láminas del paciente.
* **Control de calidad**: sin valores faltantes ni infinitos; las láminas con norma a más de 4 desviaciones robustas de la mediana se marcan (`results/tablas/qc_laminas_atipicas.tsv`) pero se conservan.
