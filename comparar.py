# ============================================================
# Comparacion SINTETICO vs REAL  y  CLASICO (NB) vs NEURONAL (LSTM)
# Entrena los dos modelos sobre los dos corpus, evalua con metricas
# y guarda las matrices de confusion como imagenes (Requisito 4)
# ============================================================

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")               # backend sin ventana (para guardar imagenes)
import matplotlib.pyplot as plt

from datos_resenas import generar_corpus
from datos_reales import cargar_corpus
from modelos import (preparar_datos, entrenar_naive_bayes, predecir_nb,
                     entrenar_lstm, predecir_lstm, evaluar, CLASES)

# Config final fija para resultados reproducibles
SEMILLA = 42
CARPETA_FIG = "figuras"
os.makedirs(CARPETA_FIG, exist_ok=True)


def graficar_matriz(matriz, titulo, archivo):
    # Dibuja y guarda una matriz de confusion
    fig, ax = plt.subplots(figsize=(4.5, 4))
    im = ax.imshow(matriz, cmap="Blues")
    ax.set_xticks(range(len(CLASES)), CLASES, rotation=45, ha="right")
    ax.set_yticks(range(len(CLASES)), CLASES)
    ax.set_xlabel("Prediccion")
    ax.set_ylabel("Real")
    ax.set_title(titulo)
    # Escribimos el numero dentro de cada celda
    for i in range(len(CLASES)):
        for j in range(len(CLASES)):
            ax.text(j, i, matriz[i, j], ha="center", va="center",
                    color="white" if matriz[i, j] > matriz.max() / 2 else "black")
    fig.tight_layout()
    fig.savefig(os.path.join(CARPETA_FIG, archivo), dpi=120)
    plt.close(fig)


def evaluar_corpus(nombre, df, epochs_lstm):
    # Entrena y evalua NB y LSTM sobre un corpus, devuelve las filas de metricas
    print("\n" + "=" * 60)
    print("CORPUS:", nombre, "-", len(df), "resenas")
    print("=" * 60)

    train, test = preparar_datos(df)

    # --- Modelo clasico: Naive Bayes ---
    modelo_nb, vec = entrenar_naive_bayes(train)
    pred_nb = predecir_nb(modelo_nb, vec, test["texto_limpio"])
    m_nb, matriz_nb, rep_nb = evaluar(test["sentimiento"], pred_nb, "Naive Bayes")
    graficar_matriz(matriz_nb, f"NB - {nombre}", f"matriz_nb_{nombre.lower()}.png")

    # --- Modelo neuronal: LSTM ---
    modelo_lstm, tok, maxlen = entrenar_lstm(train, epochs=epochs_lstm)
    pred_lstm = predecir_lstm(modelo_lstm, tok, maxlen, test["texto_limpio"])
    m_lstm, matriz_lstm, rep_lstm = evaluar(test["sentimiento"], pred_lstm, "LSTM")
    graficar_matriz(matriz_lstm, f"LSTM - {nombre}", f"matriz_lstm_{nombre.lower()}.png")

    # Imprimimos el detalle
    for m in (m_nb, m_lstm):
        print(f"  {m['modelo']:12s} | exactitud={m['exactitud']:.3f} "
              f"precision={m['precision']:.3f} recall={m['recall']:.3f} f1={m['f1']:.3f}")

    m_nb["corpus"] = nombre
    m_lstm["corpus"] = nombre
    return [m_nb, m_lstm]


def main():
    filas = []
    # Corpus sintetico (plantillas) y corpus real (Amazon en espanol)
    filas += evaluar_corpus("Sintetico", generar_corpus(600), epochs_lstm=25)
    filas += evaluar_corpus("Real", cargar_corpus(), epochs_lstm=10)

    # Tabla comparativa final
    tabla = pd.DataFrame(filas)[["corpus", "modelo", "exactitud", "precision", "recall", "f1"]]
    print("\n" + "=" * 60)
    print("TABLA COMPARATIVA FINAL")
    print("=" * 60)
    print(tabla.round(3).to_string(index=False))
    tabla.round(4).to_csv("figuras/metricas.csv", index=False)
    print("\nImagenes y metricas guardadas en la carpeta figuras/")


if __name__ == "__main__":
    main()
