# ============================================================
# INTERFAZ DE USO (Requisito 5) - Gradio
# Caso de uso: Voz del cliente (e-commerce)
# Dos modos:
#   1) "Una opinion": pegar una resena -> sentimiento + aspectos + tema
#   2) "Lote / panel": subir un CSV -> % por sentimiento + temas + ejemplos
# La interfaz entrena los modelos al arrancar (sobre datos reales de Amazon)
# ============================================================

import pandas as pd
import gradio as gr

from datos_reales import cargar_corpus
from modelos import (preparar_datos, entrenar_naive_bayes, predecir_nb,
                     entrenar_lda, tema_dominante, sentimiento_lexico,
                     detectar_aspectos)
from preprocesamiento import preprocesar_texto

# ------------------------------------------------------------
# 1) Al arrancar: cargamos datos reales y entrenamos los modelos
# ------------------------------------------------------------
print("Preparando el sistema (esto puede tardar unos segundos)...")

# Cargamos un subconjunto de resenas reales para que arranque rapido
DF = cargar_corpus(n=4000)
TRAIN, TEST = preparar_datos(DF)

# Modelo clasico: Naive Bayes sobre TF-IDF
MODELO_NB, VEC = entrenar_naive_bayes(TRAIN)

# Modelo de temas: LDA con 4 temas
LDA, VEC_LDA, TEMAS = entrenar_lda(DF, n_temas=4)

# Etiqueta legible para cada tema (a partir de sus palabras clave)
TEMAS_TEXTO = [f"Tema {i}: " + ", ".join(t[:5]) for i, t in enumerate(TEMAS)]

print("Sistema listo.")

# Emoji para cada sentimiento (solo para que la interfaz sea mas visual)
EMOJI = {"positivo": "🟢 POSITIVO", "neutro": "🟡 NEUTRO", "negativo": "🔴 NEGATIVO"}


# ------------------------------------------------------------
# 2) Modo "Una opinion": analiza un texto pegado por el usuario
# ------------------------------------------------------------
def analizar_una(texto):
    # Si el usuario no escribio nada, avisamos
    if not texto or not texto.strip():
        return "Escribe una resena para analizar."

    # Limpiamos el texto con el pipeline reutilizable
    limpio = preprocesar_texto(texto)

    # Prediccion de sentimiento con Naive Bayes
    sent = predecir_nb(MODELO_NB, VEC, [limpio])[0]

    # Puntaje del enfoque lexico (segunda opinion, transparente)
    score, sent_lex = sentimiento_lexico(texto)

    # Aspectos mencionados (precio, calidad, envio, atencion)
    aspectos = detectar_aspectos(texto)

    # Tema dominante segun LDA
    tema_id, _ = tema_dominante(LDA, VEC_LDA, texto)

    # Armamos el resultado en formato Markdown
    salida = f"""
### Resultado del analisis

- **Sentimiento (Naive Bayes):** {EMOJI[sent]}
- **Sentimiento (lexico):** {EMOJI[sent_lex]}  (puntaje {score:+.1f})
- **Aspectos detectados:** {", ".join(aspectos)}
- **Tema dominante:** {TEMAS_TEXTO[tema_id]}
"""
    return salida


# ------------------------------------------------------------
# 3) Modo "Lote / panel": analiza un CSV con muchas resenas
# ------------------------------------------------------------
def analizar_lote(archivo):
    # Si no subieron archivo, avisamos
    if archivo is None:
        return "Sube un archivo CSV con una columna de texto.", None

    # Leemos el CSV
    df = pd.read_csv(archivo.name)

    # Buscamos la columna de texto: 'texto' si existe, si no la primera columna
    col = "texto" if "texto" in df.columns else df.columns[0]
    textos = df[col].astype(str).tolist()

    # Limpiamos y predecimos el sentimiento de cada resena
    limpios = [preprocesar_texto(t) for t in textos]
    pred = predecir_nb(MODELO_NB, VEC, limpios)
    df["sentimiento"] = pred

    # Calculamos el porcentaje por sentimiento
    conteo = df["sentimiento"].value_counts(normalize=True).mul(100).round(1)
    resumen = "### Panel de resultados\n\n**% por sentimiento:**\n\n"
    for s in ["positivo", "neutro", "negativo"]:
        resumen += f"- {EMOJI[s]}: {conteo.get(s, 0.0)} %\n"

    # Mostramos los temas principales del corpus (LDA)
    resumen += "\n**Temas principales (LDA):**\n\n"
    for t in TEMAS_TEXTO:
        resumen += f"- {t}\n"

    # Ejemplos representativos de cada sentimiento
    resumen += "\n**Ejemplos representativos:**\n\n"
    for s in ["positivo", "neutro", "negativo"]:
        ejemplos = df[df["sentimiento"] == s][col].head(1).tolist()
        if ejemplos:
            resumen += f"- {EMOJI[s]}: _{ejemplos[0][:120]}_\n"

    # Devolvemos el resumen y la tabla con la columna de sentimiento agregada
    return resumen, df[[col, "sentimiento"]].head(20)


# ------------------------------------------------------------
# 4) Construccion de la interfaz con Gradio
# ------------------------------------------------------------
with gr.Blocks(title="Voz del cliente - PLN") as demo:
    gr.Markdown("# 🛒 Voz del cliente — Analisis de resenas en espanol")
    gr.Markdown("Sistema de PLN: sentimiento + aspectos + temas. "
                "Modelos entrenados con resenas reales de Amazon en espanol.")

    # Pestana 1: una opinion
    with gr.Tab("Una opinion"):
        entrada = gr.Textbox(label="Pega una resena", lines=3,
                             placeholder="Ej: el envio llego tarde pero el producto es excelente")
        boton1 = gr.Button("Analizar", variant="primary")
        salida1 = gr.Markdown()
        boton1.click(analizar_una, inputs=entrada, outputs=salida1)
        gr.Examples(
            ["el envio llego rapidisimo y el producto es excelente",
             "carisimo y encima la atencion fue pesima",
             "el producto no es malo, de hecho funciona bien",
             "que bueno que se rompio el primer dia"],
            inputs=entrada)

    # Pestana 2: lote / panel
    with gr.Tab("Lote / panel (CSV)"):
        archivo = gr.File(label="Sube un CSV (columna 'texto')", file_types=[".csv"])
        boton2 = gr.Button("Analizar lote", variant="primary")
        salida2 = gr.Markdown()
        tabla2 = gr.Dataframe(label="Muestra de resultados")
        boton2.click(analizar_lote, inputs=archivo, outputs=[salida2, tabla2])


if __name__ == "__main__":
    # share=True genera un enlace publico para compartir en la demo
    # Si el enlace publico falla, cambiar a share=False para usarlo local
    demo.launch(share=True)
