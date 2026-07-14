# ============================================================
# INTERFAZ DE USO EN VIVO (Requisito 5) - Gradio
# Caso: Voz del cliente (e-commerce)
# Muestra, para cada resena:
#   - SENTIMIENTO por los 3 enfoques (ML / Neuronal / Transformer) con aguja
#   - CATEGORIA / aspecto (logistica, precio, calidad, atencion)
#   - TEMA (LDA)
# Y una pestana de METRICAS en vivo de los 3 modelos, con medidores de aguja.
# ============================================================

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Wedge
import gradio as gr

from datos_reales import cargar_corpus
from modelos import (preparar_datos, entrenar_naive_bayes, predecir_nb,
                     entrenar_lstm, predecir_lstm, entrenar_lda, tema_dominante,
                     detectar_aspectos, evaluar, CLASES)
from preprocesamiento import preprocesar_texto
from transformers import pipeline

# ------------------------------------------------------------
# 1) Al arrancar: datos reales + entrenar los 3 modelos + metricas
# ------------------------------------------------------------
print("Preparando el sistema (entrena los 3 modelos)...")

DF = cargar_corpus(n=4000)
TRAIN, TEST = preparar_datos(DF)

# Enfoque 1 - ML clasico: TF-IDF + Naive Bayes
MODELO_NB, VEC = entrenar_naive_bayes(TRAIN)

# Enfoque 2 - Neuronal: LSTM
MODELO_LSTM, TOK, MAXLEN = entrenar_lstm(TRAIN, epochs=10)

# Enfoque 3 - Transformer preentrenado: BETO
BETO = pipeline("sentiment-analysis", model="finiteautomata/beto-sentiment-analysis", truncation=True)
MAPA_BETO = {"POS": "positivo", "NEG": "negativo", "NEU": "neutro"}

# Modelado de temas (LDA) - proceso SEPARADO del sentimiento
LDA, VEC_LDA, TEMAS = entrenar_lda(DF, n_temas=4)

# --- Metricas en vivo: evaluamos los 3 modelos sobre el mismo subconjunto ---
EVAL = TEST.sample(n=250, random_state=42)
def _pred_beto(textos):
    return [MAPA_BETO[o["label"]] for o in BETO(list(textos), batch_size=16)]

MET_NB, _, _   = evaluar(EVAL["sentimiento"], predecir_nb(MODELO_NB, VEC, EVAL["texto_limpio"]), "ML - Naive Bayes")
MET_LSTM, _, _ = evaluar(EVAL["sentimiento"], predecir_lstm(MODELO_LSTM, TOK, MAXLEN, EVAL["texto_limpio"]), "Neuronal - LSTM")
MET_BETO, _, _ = evaluar(EVAL["sentimiento"], _pred_beto(EVAL["texto"]), "Transformer - BETO")

METRICAS = {"ML · Naive Bayes": MET_NB, "Neuronal · LSTM": MET_LSTM, "Transformer · BETO": MET_BETO}
print("Sistema listo.")

EMOJI = {"positivo": "🟢 POSITIVO", "neutro": "🟡 NEUTRO", "negativo": "🔴 NEGATIVO"}
# Nombre legible de cada categoria/aspecto
NOMBRE_ASPECTO = {"precio": "Precio", "calidad": "Calidad", "envio": "Logística / Envío",
                  "atencion": "Atención al cliente", "general": "General"}
# Puntaje de sentimiento en escala -1..+1 para la aguja
SENT_A_VALOR = {"negativo": -1.0, "neutro": 0.0, "positivo": 1.0}


# ------------------------------------------------------------
# 2) Medidor de AGUJA (gauge) con matplotlib
# ------------------------------------------------------------
def gauge(valor, titulo, vmin=0.0, vmax=1.0, etiquetas=None, colores=None):
    # Dibuja un semicirculo con zonas de color y una aguja apuntando al valor
    fig, ax = plt.subplots(figsize=(3.2, 2.1), subplot_kw={"aspect": "equal"})
    if colores is None:
        colores = ["#c0392b", "#e67e22", "#f1c40f", "#2ecc71", "#27ae60"]
    n = len(colores)
    for i, col in enumerate(colores):
        ax.add_patch(Wedge((0, 0), 1.0, 180 - (i + 1) * 180 / n, 180 - i * 180 / n,
                           width=0.35, facecolor=col))
    # Aguja: convierte el valor a un angulo (180 grados = vmin, 0 grados = vmax)
    frac = (valor - vmin) / (vmax - vmin)
    frac = min(max(frac, 0.0), 1.0)
    ang = np.radians(180 - frac * 180)
    ax.plot([0, 0.72 * np.cos(ang)], [0, 0.72 * np.sin(ang)], color="#222", lw=3)
    ax.add_patch(plt.Circle((0, 0), 0.05, color="#222"))
    # Textos: valor y extremos
    ax.text(0, -0.22, f"{valor:.2f}", ha="center", fontsize=15, fontweight="bold")
    if etiquetas:
        ax.text(-1.02, -0.05, etiquetas[0], ha="right", fontsize=8, color="#555")
        ax.text(1.02, -0.05, etiquetas[-1], ha="left", fontsize=8, color="#555")
    ax.set_title(titulo, fontsize=11, fontweight="bold")
    ax.set_xlim(-1.2, 1.2); ax.set_ylim(-0.35, 1.15); ax.axis("off")
    fig.tight_layout()
    return fig


# ------------------------------------------------------------
# 3) Analizar una opinion: sentimiento (3 modelos) + categoria + tema
# ------------------------------------------------------------
def analizar_una(texto):
    if not texto or not texto.strip():
        vacio = gauge(0, "Sin texto", -1, 1, ["neg", "pos"])
        return "Escribe una reseña.", vacio, vacio, vacio

    limpio = preprocesar_texto(texto)

    # Sentimiento por los 3 enfoques
    s_nb = predecir_nb(MODELO_NB, VEC, [limpio])[0]
    s_lstm = predecir_lstm(MODELO_LSTM, TOK, MAXLEN, [limpio])[0]
    s_beto = _pred_beto([texto])[0]

    # Categoria (aspecto) y tema (LDA) - procesos separados del sentimiento
    aspectos = [NOMBRE_ASPECTO[a] for a in detectar_aspectos(texto)]
    tema_id, _ = tema_dominante(LDA, VEC_LDA, texto)
    tema_palabras = ", ".join(TEMAS[tema_id][:5])

    resumen = f"""
### Resultado

**Sentimiento por enfoque**
- 🤖 ML · Naive Bayes: {EMOJI[s_nb]}
- 🧠 Neuronal · LSTM: {EMOJI[s_lstm]}
- 🚀 Transformer · BETO: {EMOJI[s_beto]}

**Categoría / aspecto:** {", ".join(aspectos)}
**Tema (LDA):** {tema_palabras}
"""
    # Agujas de sentimiento (-1 negativo, 0 neutro, +1 positivo)
    ext = ["neg", "pos"]
    g_nb = gauge(SENT_A_VALOR[s_nb], "ML · Naive Bayes", -1, 1, ext)
    g_lstm = gauge(SENT_A_VALOR[s_lstm], "Neuronal · LSTM", -1, 1, ext)
    g_beto = gauge(SENT_A_VALOR[s_beto], "Transformer · BETO", -1, 1, ext)
    return resumen, g_nb, g_lstm, g_beto


# ------------------------------------------------------------
# 4) Metricas en vivo de los 3 modelos (agujas de F1-macro)
# ------------------------------------------------------------
def ver_metricas():
    figs = []
    for nombre, met in METRICAS.items():
        figs.append(gauge(met["f1"], nombre + "\nF1-macro", 0, 1, ["0", "1"]))
    # Tabla resumen
    tabla = pd.DataFrame([
        {"Enfoque": n, "Exactitud": round(m["exactitud"], 3),
         "Precisión": round(m["precision"], 3), "Recall": round(m["recall"], 3),
         "F1-macro": round(m["f1"], 3)}
        for n, m in METRICAS.items()])
    return figs[0], figs[1], figs[2], tabla


# ------------------------------------------------------------
# 5) Modo lote / panel (CSV): % por sentimiento + categorias + temas
# ------------------------------------------------------------
def analizar_lote(archivo):
    if archivo is None:
        return "Sube un CSV con una columna de texto.", None
    df = pd.read_csv(archivo.name)
    col = "texto" if "texto" in df.columns else df.columns[0]
    textos = df[col].astype(str).tolist()
    df["sentimiento"] = predecir_nb(MODELO_NB, VEC, [preprocesar_texto(t) for t in textos])
    df["categoria"] = [NOMBRE_ASPECTO[detectar_aspectos(t)[0]] for t in textos]

    conteo = df["sentimiento"].value_counts(normalize=True).mul(100).round(1)
    res = "### Panel\n\n**% por sentimiento:**\n\n"
    for s in ["positivo", "neutro", "negativo"]:
        res += f"- {EMOJI[s]}: {conteo.get(s, 0.0)} %\n"
    res += "\n**Reseñas por categoría:**\n\n"
    for cat, n in df["categoria"].value_counts().items():
        res += f"- {cat}: {n}\n"
    return res, df[[col, "sentimiento", "categoria"]].head(20)


# ------------------------------------------------------------
# 6) Interfaz
# ------------------------------------------------------------
with gr.Blocks(title="Voz del cliente - PLN") as demo:
    gr.Markdown("# 🛒 Voz del cliente — Análisis de reseñas en español")
    gr.Markdown("Compara **3 enfoques**: ML (Naive Bayes) · Neuronal (LSTM) · "
                "Transformer (BETO). Detecta **sentimiento**, **categoría** y **tema**.")

    with gr.Tab("🔎 Analizar una opinión"):
        entrada = gr.Textbox(label="Pega una reseña", lines=3,
                             placeholder="Ej: el envío llegó tarde pero el producto es excelente")
        boton = gr.Button("Analizar", variant="primary")
        salida = gr.Markdown()
        with gr.Row():
            p1 = gr.Plot(label="ML"); p2 = gr.Plot(label="Neuronal"); p3 = gr.Plot(label="Transformer")
        boton.click(analizar_una, entrada, [salida, p1, p2, p3])
        gr.Examples(["el envio llego rapidisimo y el producto es excelente",
                     "carisimo y encima la atencion fue pesima",
                     "el producto no es malo, de hecho funciona bien",
                     "que bueno que se rompio el primer dia"], entrada)

    with gr.Tab("📊 Métricas de los modelos"):
        gr.Markdown("Desempeño de los 3 enfoques sobre datos reales (F1-macro por aguja).")
        boton_m = gr.Button("Ver métricas", variant="primary")
        with gr.Row():
            m1 = gr.Plot(label="ML"); m2 = gr.Plot(label="Neuronal"); m3 = gr.Plot(label="Transformer")
        tabla_m = gr.Dataframe(label="Métricas completas")
        boton_m.click(ver_metricas, None, [m1, m2, m3, tabla_m])

    with gr.Tab("📁 Lote / panel (CSV)"):
        archivo = gr.File(label="Sube un CSV (columna 'texto')", file_types=[".csv"])
        boton_l = gr.Button("Analizar lote", variant="primary")
        salida_l = gr.Markdown()
        tabla_l = gr.Dataframe(label="Muestra")
        boton_l.click(analizar_lote, archivo, [salida_l, tabla_l])


if __name__ == "__main__":
    demo.launch(share=True)
