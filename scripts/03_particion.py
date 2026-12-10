"""03. Partición por paciente en entrenamiento y prueba, y pliegues internos.

La partición se hace una sola vez, a nivel de paciente, estratificada por
etiqueta y subsitio. El conjunto de prueba no se usa hasta la entrega final.

Salidas  metadata/particion.tsv (patient, particion, pliegue),
         results/tablas/particion_resumen.tsv, results/particion_resumen.json
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

from comun import META, SEMILLA, TAB, cohorte_final, guardar_json, preparar

preparar()
coh = cohorte_final()
estrato = coh["CCND1_amp"].astype(str) + "_" + coh["subsitio"]

ent, pru = train_test_split(coh.index, test_size=0.25, stratify=estrato, random_state=SEMILLA)
coh["particion"] = "entrenamiento"
coh.loc[pru, "particion"] = "prueba"

# pliegues internos de 5, solo en entrenamiento (estratificados por etiqueta)
coh["pliegue"] = -1
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEMILLA)
idx = np.asarray(ent)
for k, (_, v) in enumerate(skf.split(idx, coh.loc[idx, "CCND1_amp"])):
    coh.loc[idx[v], "pliegue"] = k

# verificaciones
a = set(coh.loc[coh["particion"] == "entrenamiento", "patient"])
b = set(coh.loc[coh["particion"] == "prueba", "patient"])
assert not a & b, "Hay pacientes en ambas particiones"
assert coh["patient"].is_unique

coh[["patient", "particion", "pliegue"]].to_csv(META / "particion.tsv", sep="\t", index=False)

res = (coh.groupby(["particion", "subsitio"])["CCND1_amp"].agg(n="size", positivos="sum")
       .unstack(0).swaplevel(axis=1).sort_index(axis=1))
res.loc["Total"] = res.sum()
res.to_csv(TAB / "particion_resumen.tsv", sep="\t")

t_ent = set(coh.loc[coh["particion"] == "entrenamiento", "tss"])
pr = coh[coh["particion"] == "prueba"]
R = {
    "semilla": SEMILLA,
    "n_entrenamiento": len(a), "n_prueba": len(b),
    "pos_entrenamiento": int(coh.loc[coh["particion"] == "entrenamiento", "CCND1_amp"].sum()),
    "pos_prueba": int(pr["CCND1_amp"].sum()),
    "prev_entrenamiento": float(coh.loc[coh["particion"] == "entrenamiento", "CCND1_amp"].mean()),
    "prev_prueba": float(pr["CCND1_amp"].mean()),
    "pacientes_en_ambas": len(a & b),
    "centros_compartidos": len(t_ent & set(pr["tss"])),
    "centros_solo_prueba": len(set(pr["tss"]) - t_ent),
    "prueba_con_centro_visto": float(pr["tss"].isin(t_ent).mean()),
    "pliegues_n": coh.loc[coh["pliegue"] >= 0, "pliegue"].value_counts().sort_index().to_dict(),
    "pliegues_pos": coh.loc[coh["pliegue"] >= 0].groupby("pliegue")["CCND1_amp"].sum().to_dict(),
}
guardar_json(R, "particion_resumen.json")
print(res.to_string())
print(R)
