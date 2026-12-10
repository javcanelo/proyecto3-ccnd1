"""06. Exporta cifras, tablas y figuras al informe LaTeX de la Entrega 2.

Salidas  informes/entrega2/cifras.tex, informes/entrega2/tab_*.tex,
         informes/entrega2/figuras/*.png
"""
import shutil

import pandas as pd

from comun import FIG, RAIZ, TAB, leer_json

OUT = RAIZ / "informes" / "entrega2"
(OUT / "figuras").mkdir(parents=True, exist_ok=True)
for f in FIG.glob("*.png"):
    shutil.copy(f, OUT / "figuras" / f.name)

q = leer_json("qc_resumen.json")
p = leer_json("particion_resumen.json")
e = leer_json("exploracion_resumen.json")
mo = leer_json("modelos_resumen.json")
M = mo["modelos"]


def n(x, d=2):
    return f"{x:.{d}f}".replace(".", "{,}")


def pct(x, d=1):
    return n(100 * x, d) + "\\,\\%"


def pv(x):
    return "< 0{,}001" if x < 0.001 else "= " + n(x, 3)


ex = q["exclusiones"]
c = {
    "nGistic": q["pac_gistic"], "nLaminasPkl": f"{q['laminas_pkl']:,}".replace(",", "."),
    "nSinLamina": ex.get("Sin lámina en el archivo TITAN", 0),
    "nSinDX": ex.get("Sin lámina DX de tumor primario", 0),
    "nSinSubsitio": ex.get("Sin subsitio anatómico", 0),
    "nFinal": q["n_final"], "nPos": q["n_pos"], "prevalencia": pct(q["prevalencia"]),
    "nLaminasCoh": q["laminas_cohorte"], "nAtipicas": q["laminas_atipicas"],
    "nGruposDup": q["grupos_duplicados"], "nDupCoh": q["duplicados_en_cohorte"],
    "cosMismo": n(q["cos_mismo_paciente_mediana"] or 0), "cosOtro": n(q["cos_otro_paciente_mediana"]),
    "vecinoMismo": pct(q["vecino_mas_cercano_mismo_paciente"] or 0, 0),
    "cosMismoCentro": n(q["cos_mismo_centro_mediana"], 3), "cosDistCentro": n(q["cos_distinto_centro_mediana"], 3),
    "pCentroCos": pv(q["p_centro"]),
    "nGananciaBaja": q["negativos_ganancia_baja"],
    "coampCTTN": pct(q["coamplificacion"]["CTTN"], 0), "coampFGF": pct(q["coamplificacion"]["FGF19"], 0),
    "coampANO": pct(q["coamplificacion"]["ANO1"], 0),
    "nCentros": q["n_centros"], "nCentrosDiez": q["centros_con_10_o_mas"],
    "nPacCentrosDiez": q["pacientes_en_centros_10_o_mas"],
    "pCentroCCND": pv(q["p_centro_vs_ccnd1"]), "pCentroSub": pv(q["p_centro_vs_subsitio"]),
    "semilla": p["semilla"], "nEnt": p["n_entrenamiento"], "nPru": p["n_prueba"],
    "posEnt": p["pos_entrenamiento"], "posPru": p["pos_prueba"],
    "prevEnt": pct(p["prev_entrenamiento"]), "prevPru": pct(p["prev_prueba"]),
    "centrosComp": p["centros_compartidos"], "centrosSoloPru": p["centros_solo_prueba"],
    "pruCentroVisto": pct(p["prueba_con_centro_visto"], 0),
    "varPCuno": pct(e["var_pc1"]), "varPCdos": pct(e["var_pc2"]), "varCincuenta": pct(e["var_50pcs"], 0),
    "pcsCCND": e["pcs_asoc_ccnd1_p05"], "pcsSub": e["pcs_asoc_subsitio_p05"], "pcsCentro": e["pcs_asoc_centro_p05"],
    "dimsCCND": e["dims_q05_ccnd1"], "dimsSub": e["dims_q05_subsitio"],
    "reps": mo["reps"], "nPerm": mo["n_perm"],
    "deltaAUC": n(mo["delta_auroc_titan_sub_vs_sub"]), "deltaInf": n(mo["delta_p2.5"]),
    "deltaSup": n(mo["delta_p97.5"]), "fracMejor": pct(mo["frac_pliegues_titan_sub_mejor"], 0),
    "permAUC": n(mo["perm_auroc"]), "permNulo": n(mo["perm_nulo_media"]), "permP": pv(mo["perm_p"]),
}
claves = {"Subsitio": "Sub", "TITAN": "Titan", "TITAN + subsitio": "TitanSub", "TITAN, PCA 32": "PCA",
          "TITAN, solo cavidad oral": "Oral", "TITAN, sin ganancia +1": "SinUno",
          "Control positivo": "Control", "Clase mayoritaria": "Mayor"}
for k, s in claves.items():
    c[f"auc{s}"] = n(M[k]["AUROC_media"])
    c[f"aucDE{s}"] = n(M[k]["AUROC_de"])
    c[f"auprc{s}"] = n(M[k]["AUPRC_media"])

with open(OUT / "cifras.tex", "w", encoding="utf-8") as f:
    f.write("% Generado por scripts/06_cifras_latex.py. No editar a mano.\n")
    for k, v in c.items():
        f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")

# tabla de partición
t = pd.read_csv(TAB / "particion_resumen.tsv", sep="\t", header=[0, 1], index_col=0)
orden = ["Cavidad oral", "Laringe", "Orofaringe", "Hipofaringe", "Total"]
with open(OUT / "tab_particion.tex", "w", encoding="utf-8") as f:
    for s in orden:
        if s not in t.index:
            continue
        r = t.loc[s]
        ne, pe = int(r[("entrenamiento", "n")]), int(r[("entrenamiento", "positivos")])
        nt, pt = int(r[("prueba", "n")]), int(r[("prueba", "positivos")])
        celdas = [s, ne, pe, nt, pt]
        if s == "Total":
            f.write("\\midrule\n")
            celdas = [f"\\textbf{{{x}}}" for x in celdas]
        f.write(" & ".join(map(str, celdas)) + " \\\\\n")

# tabla de validación cruzada
with open(OUT / "tab_cv.tex", "w", encoding="utf-8") as f:
    grupos = [["Clase mayoritaria", "Subsitio", "TITAN", "TITAN + subsitio", "TITAN, PCA 32"],
              ["TITAN, solo cavidad oral", "TITAN, sin ganancia +1"], ["Control positivo"]]
    for gi, g in enumerate(grupos):
        if gi:
            f.write("\\midrule\n")
        for k in g:
            r = M[k]
            f.write(f"{k} & {int(r['n'])} ({int(r['positivos'])}) & {n(r['AUROC_media'])} ({n(r['AUROC_de'])}) & "
                    f"{n(r['AUROC_agregado'])} & {n(r['AUPRC_media'])} ({n(r['AUPRC_de'])}) & {n(r['prevalencia'])} \\\\\n")
print("Cifras y tablas escritas en", OUT)
