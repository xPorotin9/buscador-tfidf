"""Compara los 4 métodos en los dos corpus y guarda las métricas.

Salidas:
  resultados/metricas.json   promedios por corpus y método (+ detalle por consulta)
  resultados/comparacion.png gráfico de barras agrupadas

Uso:  python scripts/evaluar.py
"""
import json
import sys
import time
from datetime import date
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from buscador.datos import CORPUS, cargar_consultas, cargar_docs
from buscador.evaluacion import evaluar_metodo
from buscador.metodos import METODOS, construir

K = 10
DIR_RES = RAIZ / "resultados"


def graficar(metricas, ruta):
    """Una fila de gráficos por corpus; en cada uno, barras por métrica y método."""
    colores = {"ingenuo": "#9aa3ad", "tfidf_ramos": "#5b7fa6",
               "tfidf_coseno": "#2f6f62", "bm25": "#c4622d"}
    fig, ejes = plt.subplots(len(metricas), 1, figsize=(10, 4.2 * len(metricas)))
    for ax, (corpus, datos) in zip(ejes, metricas.items()):
        nombres_m = list(next(iter(datos["metodos"].values())).keys())
        ancho = 0.8 / len(datos["metodos"])
        for j, (metodo, valores) in enumerate(datos["metodos"].items()):
            xs = [i + j * ancho - 0.4 + ancho / 2 for i in range(len(nombres_m))]
            barras = ax.bar(xs, [valores[m] for m in nombres_m], ancho,
                            label=metodo, color=colores[metodo])
            ax.bar_label(barras, fmt="%.2f", fontsize=7, padding=2)
        ax.set_xticks(range(len(nombres_m)), nombres_m)
        ax.set_ylim(0, 1.22)
        ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_title(f"{datos['nombre']}: {datos['n_consultas']} consultas, "
                     f"{datos['n_documentos']} documentos", loc="left", fontsize=11)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, ncol=4, fontsize=9, loc="upper right")
    plt.tight_layout()
    plt.savefig(ruta, dpi=140)
    plt.close(fig)


def main():
    DIR_RES.mkdir(exist_ok=True)
    salida, detalle = {}, {}
    for corpus in CORPUS:
        docs = cargar_docs(corpus)
        consultas = cargar_consultas(corpus)
        print(f"\n{CORPUS[corpus]['nombre']}: {len(docs)} docs, {len(consultas)} consultas")
        salida[corpus] = {"nombre": CORPUS[corpus]["nombre"], "n_documentos": len(docs),
                          "n_consultas": len(consultas), "k": K, "metodos": {}}
        detalle[corpus] = {}
        for nombre in METODOS:
            t0 = time.time()
            metodo = construir(nombre, docs)
            promedio, filas = evaluar_metodo(metodo, consultas, k=K)
            salida[corpus]["metodos"][nombre] = promedio
            detalle[corpus][nombre] = filas
            print(f"  {nombre:<13} " + "  ".join(f"{m}={v:.3f}" for m, v in promedio.items())
                  + f"  ({time.time() - t0:.1f}s)")

    resultado = {
        "generado": date.today().isoformat(),
        "relevancia": {
            "reuters": "un documento es relevante si tiene la categoría objetivo de la consulta",
            "cranfield": "relevancias marcadas por expertos (cranqrel)",
        },
        "corpus": salida,
        "detalle_por_consulta": detalle,
    }
    (DIR_RES / "metricas.json").write_text(json.dumps(resultado, indent=2, ensure_ascii=False),
                                           encoding="utf-8")
    graficar(salida, DIR_RES / "comparacion.png")
    print("\nGuardado en resultados/metricas.json y resultados/comparacion.png")


if __name__ == "__main__":
    main()
