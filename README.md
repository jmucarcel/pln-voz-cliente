# 🛒 Voz del cliente — Sistema de PLN para reseñas de e-commerce (español)

Proyecto Final del Módulo de PLN · Maestría en Inteligencia Artificial · UCB

Un sistema de Procesamiento de Lenguaje Natural **de punta a punta** que recibe
reseñas de productos en español y las analiza automáticamente: **sentimiento**
(positivo / neutro / negativo), **aspectos** (precio, calidad, envío, atención) y
**temas** (LDA). Compara un modelo **clásico** (Naive Bayes) contra uno **neuronal**
(LSTM), y lo hace sobre **dos corpus**: uno **sintético** y uno **real**.

> Caso de uso elegido: **#1 Voz del cliente (e-commerce)**.

---

## 🎯 ¿Qué hace?

1. **Limpia y prepara** el texto (pipeline reutilizable del TP1).
2. Lo **representa** numéricamente (TF-IDF y embeddings).
3. **Descubre temas** con LDA.
4. **Mide el sentimiento** con tres enfoques (léxico, Naive Bayes, LSTM).
5. **Compara** clásico vs. neuronal con métricas y matriz de confusión.
6. Lo expone en una **interfaz Gradio** (una opinión / lote por CSV).

---

## 📊 Resultados (comparación)

Dos corpus (**sintético** vs. **real de Amazon**) × dos modelos (**Naive Bayes** vs. **LSTM**):

| Corpus | Modelo | Exactitud | Precisión | Recall | F1-macro |
|--------|--------|:---------:|:---------:|:------:|:--------:|
| Sintético | Naive Bayes | 0.873 | 0.867 | 0.862 | 0.862 |
| Sintético | **LSTM** | **0.960** | 0.961 | 0.954 | **0.957** |
| Real | **Naive Bayes** | **0.675** | 0.534 | 0.563 | 0.503 |
| Real | LSTM | 0.592 | 0.543 | 0.541 | **0.542** |

**Lecturas clave:**
- **Sintético vs. real:** las métricas caen fuerte al pasar a datos reales
  (de 0.96 a ~0.6). Los datos sintéticos **inflan** los resultados; el mundo real
  (ironía, negación, reseñas ambiguas de 3★) es mucho más difícil.
- **Clásico vs. neuronal (real):** Naive Bayes gana en **exactitud** (0.675) pero el
  LSTM gana en **F1-macro** (0.542) — está más balanceado entre las tres clases.
  Por eso reportamos F1-macro, no solo exactitud.

Las matrices de confusión se generan en `figuras/`.

---

## 🗂️ Estructura del repositorio

```
preprocesamiento.py   Pipeline reutilizable: normalizar → tokenizar → stopwords → stemming
datos_resenas.py      Corpus SINTÉTICO (plantillas por aspecto)
datos_reales.py       Corpus REAL (descarga Amazon Reviews Multi ES desde Hugging Face)
modelos.py            Naive Bayes, LSTM, LDA, léxico, aspectos y métricas
comparar.py           Corre la comparación completa y guarda matrices de confusión
app.py                Interfaz Gradio (una opinión / lote por CSV)
proyecto_final.ipynb  Notebook narrado para la defensa
speech.md             Guion de la defensa (8–10 min)
requirements.txt      Dependencias
```

---

## ▶️ Cómo ejecutar

```bash
# 1. Instalar dependencias
pip install -r requirements.txt

# 2. Correr la comparación (genera métricas y matrices en figuras/)
python comparar.py

# 3. Levantar la interfaz gráfica
python app.py
```

`app.py` entrena los modelos al arrancar (con reseñas reales de Amazon) y genera un
enlace de Gradio para la demo. El corpus real se descarga y cachea automáticamente
en `data/` la primera vez.

---

## 🧠 El pipeline (mismos pasos vistos en clase)

1. **Normalización** — minúsculas, quita URLs/menciones, tildes (unidecode), puntuación.
2. **Tokenización** — división en palabras.
3. **Stop words** — se quitan las vacías, **conservando las negaciones**
   (`no, ni, nunca, nada, sin`), porque cambian el sentimiento.
4. **Stemming** — Snowball para español.
5. **Representación** — TF-IDF (clásico) y embeddings (neuronal).

---

## ⚠️ Limitaciones

- **Ironía / sarcasmo:** ningún enfoque los detecta bien (limitación conocida).
- **Clase "neutro" (3★):** es la más ambigua y la más confundida.
- **Datos:** el corpus real es un subconjunto (5000 reseñas) para entrenar rápido.
- **Modelo neuronal:** se usó LSTM (visto en clase); un Transformer afinado (BETO)
  queda como mejora futura.

---

## ✅ Requisitos obligatorios cubiertos

| # | Requisito | Dónde |
|---|-----------|-------|
| 1 | Pipeline de preprocesamiento reutilizable | `preprocesamiento.py` |
| 2 | Modelado de temas (LDA) | `modelos.py`, notebook |
| 3 | Análisis de sentimientos | léxico + NB + LSTM |
| 4 | Comparación clásico vs. neuronal con métricas | `comparar.py`, `figuras/` |
| 5 | Interfaz de uso funcional | `app.py` (Gradio) |
| 6 | Presentación con demo en vivo | `speech.md` + `app.py` |
| 7 | Informe breve + repositorio | este README + GitHub |

---

## 📚 Fuente de datos reales

Amazon Reviews Multi (subconjunto en español) —
[`SetFit/amazon_reviews_multi_es`](https://huggingface.co/datasets/SetFit/amazon_reviews_multi_es)
en Hugging Face.
