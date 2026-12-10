"""Constantes y funciones compartidas por los scripts 02 a 06."""
import json
import pickle
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
DATA = RAIZ / "data"
META = RAIZ / "metadata"
RES = RAIZ / "results"
FIG = RES / "figuras"
TAB = RES / "tablas"
SEMILLA = 2026

PKL = DATA / "TCGA_TITAN_features.pkl"
GISTIC = DATA / "HNSC_gistic2_thresholded.tsv.gz"
CLINICA = DATA / "HNSC_clinicalMatrix.tsv"
CACHE_EMB = DATA / "emb_paciente.npz"

PALETA = {"noche": "#0B132B", "azul": "#3F88C5", "rojo": "#E84855",
          "naranjo": "#F9A03F", "lavanda": "#F7F7FF"}
COLOR_CLASE = {0: PALETA["azul"], 1: PALETA["rojo"]}
NOMBRE_CLASE = {0: "No amplificado", 1: "Amplificado"}
COLOR_SUBSITIO = {"Cavidad oral": PALETA["azul"], "Laringe": PALETA["naranjo"],
                  "Orofaringe": PALETA["rojo"], "Hipofaringe": PALETA["noche"]}
SUBSITIOS_VALIDOS = list(COLOR_SUBSITIO)


def preparar():
    for d in (FIG, TAB, META):
        d.mkdir(parents=True, exist_ok=True)
    mpl.rcParams.update({
        "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
        "axes.edgecolor": PALETA["noche"], "axes.labelcolor": PALETA["noche"],
        "xtick.color": PALETA["noche"], "ytick.color": PALETA["noche"],
        "text.color": PALETA["noche"], "axes.spines.top": False,
        "axes.spines.right": False, "savefig.dpi": 300,
        "savefig.bbox": "tight", "legend.frameon": False,
    })


def leer_pkl():
    """Devuelve (matriz de embeddings, tabla de metadatos por lámina)."""
    with open(PKL, "rb") as f:
        d = pickle.load(f)
    emb = np.asarray(d["embeddings"], dtype=np.float32)
    slides = pd.Series([str(x).split("/")[-1] for x in d["filenames"]])
    meta = pd.DataFrame({
        "fila": np.arange(len(slides)),
        "slide": slides,
        "patient": slides.str[:12],
        "sample_type": slides.str[13:15],
        "slide_type": slides.str.extract(r"-(DX|TS|BS|MS)\d*", expand=False),
    })
    return emb, meta


def tss(pacientes):
    """Tissue source site: los dos caracteres después de 'TCGA-'."""
    return pd.Series(pacientes).str[5:7].values


def cohorte_final():
    return pd.read_csv(META / "cohorte_final.tsv", sep="\t")


def particion():
    return pd.read_csv(META / "particion.tsv", sep="\t")


def embeddings_paciente():
    """Embeddings promedio por paciente, en el orden de cohorte_final.tsv."""
    z = np.load(CACHE_EMB, allow_pickle=True)
    coh = cohorte_final()
    pos = {p: i for i, p in enumerate(z["pacientes"])}
    return z["X"][[pos[p] for p in coh["patient"]]]


def guardar_json(obj, nombre):
    with open(RES / nombre, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=float)


def leer_json(nombre):
    with open(RES / nombre, encoding="utf-8") as f:
        return json.load(f)
