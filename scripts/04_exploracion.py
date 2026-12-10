"""04. Exploración no supervisada y univariada, solo con el conjunto de entrenamiento.

Salidas  results/figuras/fig3_pca.png, results/figuras/fig4_univariado.png,
         results/tablas/pca_asociaciones.tsv, results/exploracion_resumen.json
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import kruskal, mannwhitneyu
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from comun import (COLOR_CLASE, COLOR_SUBSITIO, FIG, NOMBRE_CLASE, PALETA,
                   SEMILLA, TAB, cohorte_final, embeddings_paciente,
                   guardar_json, particion, preparar)

preparar()
rng = np.random.default_rng(SEMILLA)
coh = cohorte_final().merge(particion(), on="patient")
X = embeddings_paciente()
m = (coh["particion"] == "entrenamiento").values
coh, X = coh[m].reset_index(drop=True), X[m]
y = coh["CCND1_amp"].values

Z = StandardScaler().fit_transform(X)
pca = PCA(n_components=50, random_state=SEMILLA).fit(Z)
P = pca.transform(Z)
var = pca.explained_variance_ratio_

tss_g = coh["tss"].where(coh["tss"].map(coh["tss"].value_counts()) >= 10, "Otros")
filas = []
for k in range(10):
    pc = P[:, k]
    filas.append({
        "PC": k + 1, "varianza_%": 100 * var[k],
        "AUROC_CCND1": float(mannwhitneyu(pc[y == 1], pc[y == 0]).statistic / ((y == 1).sum() * (y == 0).sum())),
        "p_CCND1": mannwhitneyu(pc[y == 1], pc[y == 0]).pvalue,
        "p_subsitio": kruskal(*[pc[coh["subsitio"] == s] for s in coh["subsitio"].unique()]).pvalue,
        "p_centro": kruskal(*[pc[tss_g == s] for s in tss_g.unique()]).pvalue,
    })
tab = pd.DataFrame(filas)
tab.to_csv(TAB / "pca_asociaciones.tsv", sep="\t", index=False, float_format="%.4g")

# ---------- Figura 3
fig, axs = plt.subplots(1, 4, figsize=(12, 3))
ax = axs[0]
ax.plot(np.arange(1, 51), 100 * np.cumsum(var), color=PALETA["azul"], marker="o", ms=2)
ax.set_xlabel("Componentes"); ax.set_ylabel("Varianza acumulada (%)"); ax.set_title("a) Varianza explicada", loc="left")


def disp(ax, grupos, colores, titulo, orden=None):
    grupos = np.asarray(grupos, dtype=str)
    for g in (orden or sorted(pd.unique(grupos), key=str)):
        s = grupos == g
        ax.scatter(P[s, 0], P[s, 1], s=8, alpha=0.75, color=colores[g], label=f"{g} ({s.sum()})", lw=0)
    ax.set_xlabel(f"PC1 ({100*var[0]:.1f} %)"); ax.set_ylabel(f"PC2 ({100*var[1]:.1f} %)")
    ax.set_title(titulo, loc="left"); ax.legend(fontsize=6, markerscale=1.5)


etq = pd.Series(y).map(NOMBRE_CLASE).values
disp(axs[1], etq, {NOMBRE_CLASE[k]: c for k, c in COLOR_CLASE.items()}, "b) Estado de CCND1",
     [NOMBRE_CLASE[0], NOMBRE_CLASE[1]])
disp(axs[2], coh["subsitio"].values, COLOR_SUBSITIO, "c) Subsitio", list(COLOR_SUBSITIO))
top = [t for t in tss_g.value_counts().index if t != "Otros"][:5]
tg = tss_g.where(tss_g.isin(top), "Otros").values
cols = [PALETA["azul"], PALETA["rojo"], PALETA["naranjo"], PALETA["noche"], "#7FB069"]
disp(axs[3], tg, {**dict(zip(top, cols)), "Otros": "#C8C8D0"}, "d) Centro (TSS)", ["Otros"] + top)
fig.tight_layout(); fig.savefig(FIG / "fig3_pca.png"); plt.close(fig)

# ---------- Señal univariada por dimensión, observada versus permutada


def auc_dims(Xd, yy):
    U = mannwhitneyu(Xd[yy == 1], Xd[yy == 0], axis=0)
    return U.statistic / ((yy == 1).sum() * (yy == 0).sum()), U.pvalue


def bh(p):
    n = len(p); o = np.argsort(p)
    q = np.empty(n); q[o] = np.minimum.accumulate((p[o] * n / np.arange(1, n + 1))[::-1])[::-1]
    return np.minimum(q, 1)


auc_c, p_c = auc_dims(X, y)
nul_c = np.concatenate([auc_dims(X, rng.permutation(y))[0] for _ in range(20)])
ol = coh["subsitio"].isin(["Cavidad oral", "Laringe"]).values
y_ol = (coh.loc[ol, "subsitio"] == "Laringe").astype(int).values
auc_s, p_s = auc_dims(X[ol], y_ol)
nul_s = np.concatenate([auc_dims(X[ol], rng.permutation(y_ol))[0] for _ in range(20)])

R = {
    "n_entrenamiento": int(m.sum()),
    "var_pc1": float(var[0]), "var_pc2": float(var[1]),
    "pcs_80": int(np.searchsorted(np.cumsum(var), 0.8) + 1) if np.cumsum(var)[-1] >= 0.8 else None,
    "var_50pcs": float(np.cumsum(var)[-1]),
    "pcs_asoc_ccnd1_p05": int((tab["p_CCND1"] < 0.05).sum()),
    "pcs_asoc_subsitio_p05": int((tab["p_subsitio"] < 0.05).sum()),
    "pcs_asoc_centro_p05": int((tab["p_centro"] < 0.05).sum()),
    "dims_q05_ccnd1": int((bh(p_c) < 0.05).sum()),
    "dims_q05_subsitio": int((bh(p_s) < 0.05).sum()),
    "auc_dim_max_ccnd1": float(np.max(np.abs(auc_c - 0.5)) + 0.5),
    "auc_dim_max_subsitio": float(np.max(np.abs(auc_s - 0.5)) + 0.5),
    "auc_dim_max_nulo_ccnd1": float(np.quantile(np.abs(nul_c - 0.5), 0.999) + 0.5),
}
guardar_json(R, "exploracion_resumen.json")

fig, axs = plt.subplots(1, 2, figsize=(8, 2.8), sharey=True)
for ax, obs, nul, tit in [(axs[0], auc_c, nul_c, f"a) CCND1 amplificado ({R['dims_q05_ccnd1']} dim. con q < 0,05)"),
                          (axs[1], auc_s, nul_s, f"b) Laringe vs cavidad oral ({R['dims_q05_subsitio']} dim. con q < 0,05)")]:
    b = np.linspace(min(obs.min(), nul.min()), max(obs.max(), nul.max()), 40)
    ax.hist(nul, bins=b, density=True, color="#C8C8D0", label="Etiquetas permutadas")
    ax.hist(obs, bins=b, density=True, color=PALETA["azul"], alpha=0.75, label="Observado")
    ax.axvline(0.5, color=PALETA["noche"], lw=0.6, ls=":")
    ax.set_xlabel("AUROC univariado por dimensión"); ax.set_title(tit, loc="left")
axs[0].set_ylabel("Densidad"); axs[0].legend(fontsize=7)
fig.tight_layout(); fig.savefig(FIG / "fig4_univariado.png"); plt.close(fig)

print(tab.round(4).to_string(index=False))
print(R)
