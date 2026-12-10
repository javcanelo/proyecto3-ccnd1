"""05. Resultados preliminares por validación cruzada, solo en entrenamiento.

Validación cruzada estratificada repetida (5 pliegues x REPS repeticiones) en el
conjunto de entrenamiento. Para los modelos con embeddings, C se elige en una
validación cruzada interna de 5 pliegues dentro de cada pliegue externo
(validación anidada). El conjunto de prueba no se toca.

Variables de entorno opcionales  REPS (10), N_PERM (200), N_JOBS (-1)
Salidas  results/tablas/cv_folds.tsv, results/tablas/cv_resumen.tsv,
         results/cv_oof.npz, results/modelos_resumen.json,
         results/figuras/fig5_modelos.png
"""
import os
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, precision_recall_curve,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import (GridSearchCV, RepeatedStratifiedKFold,
                                     StratifiedKFold, permutation_test_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from comun import (FIG, PALETA, RES, SEMILLA, TAB,
                   cohorte_final, embeddings_paciente, guardar_json,
                   particion, preparar)

warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", message=".*vert.*")
REPS = int(os.environ.get("REPS", 10))
N_PERM = int(os.environ.get("N_PERM", 200))
N_JOBS = int(os.environ.get("N_JOBS", -1))
GRID_C = np.logspace(-4, 0, 9)

preparar()
coh = cohorte_final().merge(particion(), on="patient")
X = embeddings_paciente()
m = (coh["particion"] == "entrenamiento").values
coh, X = coh[m].reset_index(drop=True), X[m]
y = coh["CCND1_amp"].values
S = pd.get_dummies(coh["subsitio"]).astype(float).values


def lr(C=1.0):
    return LogisticRegression(C=C, class_weight="balanced", max_iter=5000)


def con_grid(pasos):
    return GridSearchCV(make_pipeline(*pasos), {"logisticregression__C": GRID_C}, scoring="roc_auc",
                        cv=StratifiedKFold(5, shuffle=True, random_state=SEMILLA), n_jobs=N_JOBS)


def evaluar(nombre, Xm, ym, modelo):
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=REPS, random_state=SEMILLA)
    oof = np.full((REPS, len(ym)), np.nan)
    filas = []
    for i, (tr, te) in enumerate(cv.split(Xm, ym)):
        r = i // 5
        modelo.fit(Xm[tr], ym[tr])
        p = modelo.predict_proba(Xm[te])[:, 1]
        oof[r, te] = p
        C = modelo.best_params_["logisticregression__C"] if hasattr(modelo, "best_params_") else np.nan
        filas.append({"modelo": nombre, "repeticion": r, "pliegue": i % 5, "n_test": len(te),
                      "pos_test": int(ym[te].sum()), "AUROC": roc_auc_score(ym[te], p),
                      "AUPRC": average_precision_score(ym[te], p), "C": C})
    print(f"  {nombre}: AUROC {np.mean([f['AUROC'] for f in filas]):.3f}")
    return pd.DataFrame(filas), oof, ym


modelos = {
    "Clase mayoritaria": (X, y, DummyClassifier(strategy="prior")),
    "Subsitio": (S, y, make_pipeline(lr())),
    "TITAN": (X, y, con_grid([StandardScaler(), lr()])),
    "TITAN + subsitio": (np.hstack([X, S]), y, con_grid([StandardScaler(), lr()])),
    "TITAN, PCA 32": (X, y, con_grid([StandardScaler(), PCA(32, random_state=SEMILLA), lr()])),
}
oral = (coh["subsitio"] == "Cavidad oral").values
modelos["TITAN, solo cavidad oral"] = (X[oral], y[oral], con_grid([StandardScaler(), lr()]))
sin1 = ~((coh["CCND1"] == 1) & (y == 0)).values
modelos["TITAN, sin ganancia +1"] = (X[sin1], y[sin1], con_grid([StandardScaler(), lr()]))
ol = coh["subsitio"].isin(["Cavidad oral", "Laringe"]).values
y_ol = (coh.loc[ol, "subsitio"] == "Laringe").astype(int).values
modelos["Control positivo"] = (X[ol], y_ol, con_grid([StandardScaler(), lr()]))

print(f"Validación cruzada 5 x {REPS} en entrenamiento (n = {len(y)})")
folds, oofs = [], {}
for nombre, (Xm, ym, mod) in modelos.items():
    f, o, yy = evaluar(nombre, Xm, ym, mod)
    folds.append(f)
    oofs[nombre] = (o, yy)
folds = pd.concat(folds, ignore_index=True)
folds.to_csv(TAB / "cv_folds.tsv", sep="\t", index=False, float_format="%.4f")

filas = []
for nombre, (o, yy) in oofs.items():
    f = folds[folds["modelo"] == nombre]
    pool_auc = [roc_auc_score(yy, o[r]) for r in range(REPS)]
    pred = o >= 0.5
    filas.append({
        "modelo": nombre, "n": len(yy), "positivos": int(yy.sum()), "prevalencia": yy.mean(),
        "AUROC_media": f["AUROC"].mean(), "AUROC_de": f["AUROC"].std(),
        "AUROC_p2.5": f["AUROC"].quantile(0.025), "AUROC_p97.5": f["AUROC"].quantile(0.975),
        "AUROC_agregado": np.mean(pool_auc),
        "AUPRC_media": f["AUPRC"].mean(), "AUPRC_de": f["AUPRC"].std(),
        "sensibilidad_0.5": np.mean([(pred[r] & (yy == 1)).sum() / yy.sum() for r in range(REPS)]),
        "especificidad_0.5": np.mean([(~pred[r] & (yy == 0)).sum() / (yy == 0).sum() for r in range(REPS)]),
        "C_mediana": f["C"].median(),
    })
res = pd.DataFrame(filas)
res.to_csv(TAB / "cv_resumen.tsv", sep="\t", index=False, float_format="%.4f")
np.savez_compressed(RES / "cv_oof.npz", **{k.replace(" ", "_"): v[0] for k, v in oofs.items()})

# comparación pareada (mismos pliegues): TITAN + subsitio frente a subsitio
a = folds[folds["modelo"] == "TITAN + subsitio"]["AUROC"].values
b = folds[folds["modelo"] == "Subsitio"]["AUROC"].values
c = folds[folds["modelo"] == "TITAN"]["AUROC"].values
d = a - b

# prueba de permutación para TITAN con C fijo (mediana de las elegidas)
C_fijo = float(folds.loc[folds["modelo"] == "TITAN", "C"].median())
score, perm, p_perm = permutation_test_score(
    make_pipeline(StandardScaler(), lr(C_fijo)), X, y, scoring="roc_auc",
    cv=StratifiedKFold(5, shuffle=True, random_state=SEMILLA), n_permutations=N_PERM,
    random_state=SEMILLA, n_jobs=N_JOBS)

R = {"reps": REPS, "n_perm": N_PERM, "n_entrenamiento": len(y),
     "delta_auroc_titan_sub_vs_sub": float(d.mean()),
     "delta_p2.5": float(np.quantile(d, 0.025)), "delta_p97.5": float(np.quantile(d, 0.975)),
     "frac_pliegues_titan_sub_mejor": float((d > 0).mean()),
     "frac_pliegues_titan_mejor_que_sub": float((c > b).mean()),
     "perm_C": C_fijo, "perm_auroc": float(score), "perm_nulo_media": float(perm.mean()),
     "perm_nulo_p95": float(np.quantile(perm, 0.95)), "perm_p": float(p_perm),
     "modelos": res.set_index("modelo").to_dict(orient="index")}
guardar_json(R, "modelos_resumen.json")

# ---------- Figura 5
col = {"Subsitio": PALETA["naranjo"], "TITAN": PALETA["azul"], "TITAN + subsitio": PALETA["rojo"],
       "Control positivo": PALETA["noche"]}
fig, axs = plt.subplots(1, 3, figsize=(12, 3.4), gridspec_kw={"width_ratios": [1, 1, 1.6]})
for nombre, cc in col.items():
    o, yy = oofs[nombre]
    fpr, tpr, _ = roc_curve(yy, o[0])
    axs[0].plot(fpr, tpr, color=cc, lw=1.3, label=f"{nombre} ({roc_auc_score(yy, o[0]):.2f})")
    if nombre != "Control positivo":
        pr, rc, _ = precision_recall_curve(yy, o[0])
        axs[1].plot(rc, pr, color=cc, lw=1.3, label=f"{nombre} ({average_precision_score(yy, o[0]):.2f})")
axs[0].plot([0, 1], [0, 1], color="#AAAAAA", ls=":", lw=0.8)
axs[0].set_xlabel("1 − especificidad"); axs[0].set_ylabel("Sensibilidad")
axs[0].set_title("a) ROC (predicciones fuera de pliegue)", loc="left"); axs[0].legend(fontsize=6.5, loc="lower right")
axs[1].axhline(y.mean(), color="#AAAAAA", ls=":", lw=0.8, label=f"Prevalencia ({y.mean():.2f})")
axs[1].set_xlabel("Sensibilidad (recall)"); axs[1].set_ylabel("Valor predictivo positivo")
axs[1].set_title("b) Precisión y sensibilidad", loc="left"); axs[1].legend(fontsize=6.5)
orden = [k for k in modelos if k != "Clase mayoritaria"]
datos = [folds.loc[folds["modelo"] == k, "AUROC"].values for k in orden]
bp = axs[2].boxplot(datos, vert=False, patch_artist=True, widths=0.55, medianprops=dict(color=PALETA["noche"]))
for patch, k in zip(bp["boxes"], orden):
    patch.set_facecolor(col.get(k, "#BFD7EA")); patch.set_alpha(0.8)
axs[2].axvline(0.5, color="#AAAAAA", ls=":", lw=0.8)
axs[2].set_yticks(range(1, len(orden) + 1)); axs[2].set_yticklabels(orden, fontsize=7.5)
axs[2].invert_yaxis(); axs[2].set_xlabel(f"AUROC por pliegue (5 × {REPS})")
axs[2].set_title("c) Distribución del AUROC en validación cruzada", loc="left")
fig.tight_layout(); fig.savefig(FIG / "fig5_modelos.png"); plt.close(fig)

print(res.round(3).to_string(index=False))
print({k: v for k, v in R.items() if k != "modelos"})
