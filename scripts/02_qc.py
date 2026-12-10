"""02. Control de calidad, exclusiones y embeddings por paciente.

Entradas  data/TCGA_TITAN_features.pkl, data/HNSC_gistic2_thresholded.tsv.gz,
          data/HNSC_clinicalMatrix.tsv, metadata/cohorte_preliminar.tsv
Salidas   metadata/exclusiones.tsv, metadata/cohorte_final.tsv,
          data/emb_paciente.npz (no va a Git), results/tablas/qc_*.tsv,
          results/qc_resumen.json, results/figuras/fig1_flujo.png,
          results/figuras/fig2_qc.png
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch
from scipy.stats import chi2_contingency, mannwhitneyu

from comun import (CACHE_EMB, COLOR_CLASE, FIG, GISTIC, META, NOMBRE_CLASE,
                   PALETA, SEMILLA, SUBSITIOS_VALIDOS, TAB, guardar_json,
                   leer_pkl, preparar, tss)

preparar()
rng = np.random.default_rng(SEMILLA)
R = {}

# ---------------------------------------------------------------- 1. Flujo
emb, meta = leer_pkl()
R["laminas_pkl"] = len(meta)
R["nan_pkl"] = int(np.isnan(emb).sum())
R["inf_pkl"] = int(np.isinf(emb).sum())

g = pd.read_csv(GISTIC, sep="\t", index_col=0)
muestras = pd.Series(g.columns)
R["muestras_gistic"] = len(muestras)
R["tipos_muestra_gistic"] = muestras.str[13:15].value_counts().to_dict()
pac_gistic = sorted(set(muestras.str[:12]))
R["pac_gistic"] = len(pac_gistic)

prel = pd.read_csv(META / "cohorte_preliminar.tsv", sep="\t")
lam_hnsc = meta[meta["patient"].isin(pac_gistic)]
lam_dx01 = lam_hnsc[(lam_hnsc["sample_type"] == "01") & (lam_hnsc["slide_type"] == "DX")]
R["laminas_hnsc"] = len(lam_hnsc)
R["laminas_hnsc_no_dx01"] = int(len(lam_hnsc) - len(lam_dx01))

con_lamina = set(lam_hnsc["patient"])
con_dx01 = set(lam_dx01["patient"])
sub = prel.set_index("patient")["subsitio"]

filas = []
for p in pac_gistic:
    if p not in con_lamina:
        m = "Sin lámina en el archivo TITAN"
    elif p not in con_dx01:
        m = "Sin lámina DX de tumor primario"
    elif sub.get(p) not in SUBSITIOS_VALIDOS:
        m = "Sin subsitio anatómico"
    else:
        m = "Incluido"
    filas.append((p, m))
exc = pd.DataFrame(filas, columns=["patient", "motivo"])
exc.to_csv(META / "exclusiones.tsv", sep="\t", index=False)
R["exclusiones"] = exc["motivo"].value_counts().to_dict()

coh = prel[prel["patient"].isin(exc.loc[exc["motivo"] == "Incluido", "patient"])].copy()
coh["tss"] = tss(coh["patient"])
coh = coh.sort_values("patient").reset_index(drop=True)
lam_coh = lam_dx01[lam_dx01["patient"].isin(coh["patient"])]
coh["n_laminas"] = coh["patient"].map(lam_coh.groupby("patient").size())
coh.to_csv(META / "cohorte_final.tsv", sep="\t", index=False)
R["n_final"] = len(coh)
R["n_pos"] = int(coh["CCND1_amp"].sum())
R["prevalencia"] = float(coh["CCND1_amp"].mean())
R["laminas_cohorte"] = len(lam_coh)
R["laminas_por_paciente"] = coh["n_laminas"].value_counts().sort_index().to_dict()

# ------------------------------------------- 2. Embeddings por paciente (promedio)
E = emb[lam_coh["fila"].values]
X = np.vstack([E[(lam_coh["patient"] == p).values].mean(0) for p in coh["patient"]])
np.savez_compressed(CACHE_EMB, pacientes=coh["patient"].values, X=X)

# ------------------------------------------------- 3. QC de los embeddings
normas = np.linalg.norm(E, axis=1)
med = np.median(normas)
mad = 1.4826 * np.median(np.abs(normas - med))
z = (normas - med) / mad
lam_coh = lam_coh.assign(norma=normas, z_norma=z)
atip = lam_coh[np.abs(z) > 4]
atip[["slide", "patient", "norma", "z_norma"]].to_csv(TAB / "qc_laminas_atipicas.tsv", sep="\t", index=False)
R["norma_mediana"] = float(med)
R["laminas_atipicas"] = len(atip)

# duplicados exactos en todo el archivo
v = np.ascontiguousarray(emb).view(np.dtype((np.void, emb.dtype.itemsize * emb.shape[1]))).ravel()
_, inv, cnt = np.unique(v, return_inverse=True, return_counts=True)
dup = meta[cnt[inv] > 1].assign(grupo=inv[cnt[inv] > 1]).sort_values("grupo")
dup.to_csv(TAB / "qc_duplicados.tsv", sep="\t", index=False)
R["grupos_duplicados"] = int((cnt > 1).sum())
R["duplicados_en_cohorte"] = int(dup["patient"].isin(coh["patient"]).sum())

# consistencia entre láminas de un mismo paciente
En = E / np.linalg.norm(E, axis=1, keepdims=True)
S = En @ En.T
pid = lam_coh["patient"].to_numpy(dtype=str)
mismo = pid[:, None] == pid[None, :]
iu = np.triu_indices(len(pid), 1)
cos_mismo = S[iu][mismo[iu]]
cos_otro = S[iu][~mismo[iu]]
cos_otro_m = rng.choice(cos_otro, size=min(5000, len(cos_otro)), replace=False)
multi = pd.Series(pid).duplicated(keep=False).values
S2 = S.copy()
np.fill_diagonal(S2, -np.inf)
vecino_mismo = mismo[np.arange(len(pid)), S2.argmax(1)][multi]
R["cos_mismo_paciente_mediana"] = float(np.median(cos_mismo)) if len(cos_mismo) else None
R["cos_otro_paciente_mediana"] = float(np.median(cos_otro))
R["vecino_mas_cercano_mismo_paciente"] = float(vecino_mismo.mean()) if multi.any() else None
if len(cos_mismo):
    R["p_mismo_vs_otro"] = float(mannwhitneyu(cos_mismo, cos_otro).pvalue)

# efecto de centro: similitud entre pacientes del mismo centro versus distinto centro
Xn = X / np.linalg.norm(X, axis=1, keepdims=True)
Sp = Xn @ Xn.T
t = coh["tss"].to_numpy(dtype=str)
iu2 = np.triu_indices(len(t), 1)
mt = (t[:, None] == t[None, :])[iu2]
R["cos_mismo_centro_mediana"] = float(np.median(Sp[iu2][mt]))
R["cos_distinto_centro_mediana"] = float(np.median(Sp[iu2][~mt]))
R["p_centro"] = float(mannwhitneyu(Sp[iu2][mt], Sp[iu2][~mt]).pvalue)

# ------------------------------------------------- 4. QC de la etiqueta
R["ccnd1_valores"] = {int(k): int(v) for k, v in coh["CCND1"].value_counts().sort_index().items()}
R["negativos_ganancia_baja"] = int(((coh["CCND1"] == 1) & (coh["CCND1_amp"] == 0)).sum())
pos = coh[coh["CCND1_amp"] == 1]
R["coamplificacion"] = {gen: float((pos[gen] == 2).mean()) for gen in ["CTTN", "FGF19", "ANO1"]}
pd.crosstab(coh["CCND1"], coh["subsitio"], margins=True).to_csv(TAB / "qc_ccnd1_por_subsitio.tsv", sep="\t")

# ------------------------------------------------- 5. Centro (TSS)
tab_tss = pd.crosstab(coh["tss"], coh["CCND1_amp"]).rename(columns=NOMBRE_CLASE)
tab_tss["Total"] = tab_tss.sum(axis=1)
tab_tss["% amplificado"] = (100 * tab_tss["Amplificado"] / tab_tss["Total"]).round(1)
tab_tss = tab_tss.sort_values("Total", ascending=False)
tab_tss.to_csv(TAB / "qc_centros.tsv", sep="\t")
R["n_centros"] = int(coh["tss"].nunique())
R["centros_con_10_o_mas"] = int((tab_tss["Total"] >= 10).sum())
R["pacientes_en_centros_10_o_mas"] = int(tab_tss.loc[tab_tss["Total"] >= 10, "Total"].sum())
grande = coh["tss"].where(coh["tss"].map(coh["tss"].value_counts()) >= 10, "Otros")
R["p_centro_vs_ccnd1"] = float(chi2_contingency(pd.crosstab(grande, coh["CCND1_amp"]))[1])
R["p_centro_vs_subsitio"] = float(chi2_contingency(pd.crosstab(grande, coh["subsitio"]))[1])

guardar_json(R, "qc_resumen.json")

# ------------------------------------------------- 6. Figura 1, diagrama de flujo
ex = R["exclusiones"]
fig, ax = plt.subplots(figsize=(6.6, 4.4))
ax.set_xlim(0, 10.6); ax.set_ylim(0, 10); ax.axis("off")


def caja(x, y, txt, color, w=4.4, h=1.25):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.05,rounding_size=0.15",
                                fc=color, ec=PALETA["noche"], lw=0.8))
    ax.text(x, y, txt, ha="center", va="center", fontsize=8)


def flecha(x0, y0, x1, y1):
    ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color=PALETA["noche"], lw=0.8))


n1 = R["pac_gistic"]
n2 = n1 - ex.get("Sin lámina en el archivo TITAN", 0)
n3 = n2 - ex.get("Sin lámina DX de tumor primario", 0)
n4 = R["n_final"]
ys = [9, 6.6, 4.2, 1.6]
caja(3, ys[0], f"Pacientes TCGA-HNSC con GISTIC2\nn = {n1}", "#DCE9F5")
caja(3, ys[1], f"Con al menos una lámina en TITAN\nn = {n2}", PALETA["lavanda"])
caja(3, ys[2], f"Con lámina DX de tumor primario (01)\nn = {n3}", PALETA["lavanda"])
caja(3, ys[3], f"Cohorte final, n = {n4}\n{R['n_pos']} amplificados ({100*R['prevalencia']:.1f} %)\n"
               f"{R['laminas_cohorte']} láminas promediadas por paciente", "#FBDADD", h=1.6)
for a, b in zip(ys[:-1], ys[1:]):
    flecha(3, a - 0.65, 3, b + (0.85 if b == ys[3] else 0.65))
mot = ["Sin lámina en el archivo TITAN", "Sin lámina DX de tumor primario", "Sin subsitio anatómico"]
for y, m in zip([(ys[0] + ys[1]) / 2, (ys[1] + ys[2]) / 2, (ys[2] + ys[3]) / 2], mot):
    flecha(3, y, 5.6, y)
    caja(8.1, y, f"Excluidos (n = {ex.get(m, 0)})\n{m}", "#FDEBD3", w=4.6, h=0.95)
fig.savefig(FIG / "fig1_flujo.png")
plt.close(fig)

# ------------------------------------------------- 7. Figura 2, panel de QC
fig, axs = plt.subplots(1, 3, figsize=(10, 3.1), gridspec_kw={"width_ratios": [1, 1, 1.5]})
ax = axs[0]
ax.hist(normas, bins=30, color=PALETA["azul"], alpha=0.85)
for s in (-4, 4):
    ax.axvline(med + s * mad, color=PALETA["rojo"], ls="--", lw=0.8)
ax.set_xlabel("Norma L2 del embedding"); ax.set_ylabel("Láminas")
ax.set_title(f"b) Norma por lámina ({R['laminas_atipicas']} atípicas)", loc="left")

ax = axs[1]
bins = np.linspace(min(cos_otro_m.min(), cos_mismo.min() if len(cos_mismo) else 1), 1, 35)
ax.hist(cos_otro_m, bins=bins, density=True, color=PALETA["azul"], alpha=0.7, label="Distinto paciente")
if len(cos_mismo):
    ax.hist(cos_mismo, bins=bins, density=True, color=PALETA["naranjo"], alpha=0.85, label="Mismo paciente")
ax.set_xlabel("Similitud coseno entre láminas"); ax.set_ylabel("Densidad")
ax.set_title("c) Consistencia intrapaciente", loc="left"); ax.legend(fontsize=7)

ax = axs[2]
top = tab_tss.head(12)
otros = tab_tss.iloc[12:][["No amplificado", "Amplificado"]].sum()
barras = pd.concat([top[["No amplificado", "Amplificado"]], otros.to_frame("Otros").T])
x = np.arange(len(barras))
ax.bar(x, barras["No amplificado"], color=COLOR_CLASE[0], label="No amplificado")
ax.bar(x, barras["Amplificado"], bottom=barras["No amplificado"], color=COLOR_CLASE[1], label="Amplificado")
ax.set_xticks(x); ax.set_xticklabels(barras.index, rotation=90, fontsize=7)
ax.set_xlabel("Centro de origen (TSS)"); ax.set_ylabel("Pacientes")
ax.set_title(f"d) Pacientes por centro (p = {R['p_centro_vs_ccnd1']:.2f})".replace(".", ","), loc="left"); ax.legend(fontsize=7)
fig.tight_layout()
fig.savefig(FIG / "fig2_qc.png")
plt.close(fig)

print(pd.Series({k: v for k, v in R.items() if not isinstance(v, dict)}).to_string())
print("Exclusiones:", R["exclusiones"])
