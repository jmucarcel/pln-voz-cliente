# Proyecto Final del Módulo — Transcripción exacta

> Fuente: `Proyecto_Final_PLN.pdf`
> Universidad Católica Boliviana "San Pablo" · Maestría en Inteligencia Artificial · Módulo de PLN

---

**PROYECTO FINAL DEL MÓDULO**

Un sistema de Procesamiento de Lenguaje Natural de punta a punta, con interfaz de uso y presentación final integradora

Entrega y defensa: 13/07/2026

## 1. Objetivo del proyecto

Implementar una solución de PLN funcional, de principio a fin, sobre un problema real de texto en español, demostrando dominio de las técnicas del módulo (preprocesamiento, representación vectorial, modelado de temas, análisis de sentimientos y modelos neuronales/transformers) y la capacidad de comparar enfoques, evaluarlos con métricas y comunicarlos a través de una interfaz y una presentación.

## 2. En qué consiste

Un sistema que recibe textos en español (reseñas, tuits, reclamos, comentarios…) y los analiza automáticamente. Sobre el dominio elegido, el sistema debe, como mínimo:

- Limpiar y preparar el texto (pipeline de preprocesamiento del TP1).
- Representarlo numéricamente (bolsa de palabras / TF-IDF y embeddings).
- Descubrir de qué se habla (modelado de temas con LDA).
- Medir el sentimiento (positivo / negativo / neutro), idealmente también por aspecto.
- Clasificar con al menos DOS enfoques y compararlos: uno clásico (Naive Bayes) y uno neuronal (LSTM/GRU o un Transformer afinado, p. ej. BETO).
- Evaluar con métricas (exactitud, precisión, recall, F1 y matriz de confusión) e interpretar los resultados.
- Exponer todo a través de una INTERFAZ de uso (ver sección 5).

## 3. Requisitos obligatorios (lo que NO puede faltar)

| # | Requisito |
|---|-----------|
| 1 | Pipeline de preprocesamiento reutilizable |
| 2 | Modelado de temas (LDA) sobre el corpus |
| 3 | Análisis de sentimientos |
| 4 | Comparación clásico vs. neuronal con métricas |
| 5 | Interfaz de uso funcional |
| 6 | Una única presentación final con demo en vivo |
| 7 | Informe breve + repositorio de código |

## 4. Casos de uso para elegir (al menos uno)

Cada participante elige UNO de los siguientes casos (o propone uno propio equivalente). Todos admiten el mismo pipeline; cambia el dominio y los datos.

| # | Caso de uso | Qué resuelve | Datos sugeridos | Qué muestra la interfaz |
|---|-------------|--------------|-----------------|-------------------------|
| 1 | Voz del cliente (e-commerce) | Sentimiento y aspectos (precio, calidad, envío) de reseñas de productos | Reseñas propias / Amazon en español; datasets públicos | Pega una reseña → sentimiento + aspectos + tema |
| 2 | Termómetro de marca en redes | Opinión y temas sobre una marca, evento o figura pública | Tuits en español (corpus TASS, descargas públicas) | Panel: % positivo/negativo + nube de temas |
| 3 | Triaje de tickets de soporte | Clasifica categoría + urgencia + sentimiento y sugiere prioridad | Tickets/correos de soporte (públicos o sintéticos) | Pega un ticket → categoría + prioridad |
| 4 | Quejas ciudadanas (GAD/municipio) | Enruta reclamos por servicio (baches, basura, agua, alumbrado) y urgencia | Reclamos ciudadanos (portal abierto o sintéticos) | Pega una queja → área responsable + urgencia |
| 5 | Reseñas de turismo (hoteles/restaurantes) | Sentimiento por aspecto (comida, servicio, limpieza, precio) | TripAdvisor en español | Pega una reseña → estrellas estimadas + aspectos |
| 6 | Críticas de cine y series | Sentimiento, recomendación y aspectos (guion, actuación) | FilmAffinity / portales de cine en español | Pega una crítica → ¿recomendado? + aspectos |
| 7 | Moderación de comentarios | Detecta comentarios tóxicos / discurso de odio | Datasets de toxicidad en español (p. ej. HatEval) | Pega un comentario → ¿tóxico? + nivel |
| 8 | Detección de reseñas falsas | Distingue opiniones genuinas de spam o falsas | Datasets de reseñas engañosas | Pega una reseña → ¿confiable o sospechosa? |
| 9 | Clasificador de noticias | Categoriza por tema y detecta tono sensacionalista | Corpus de noticias en español | Pega una noticia → categoría + tono |
| 10 | Encuestas abiertas (feedback) | Temas (LDA) y sentimiento de respuestas de texto libre | Respuestas de encuesta a estudiantes/empleados (CSV propio) | Sube un CSV → temas principales + sentimiento por tema |
| 11 | Detección de desinformación | Marca titulares confiables vs. sospechosos | Corpus de fake news en español | Pega un titular → ¿confiable o sospechoso? |
| 12 | Opiniones de apps móviles | Sentimiento y temas de reseñas de aplicaciones | Reseñas de Google Play en español | Pega una reseña → sentimiento + tema + versión |

## 5. La interfaz de uso (obligatoria)

El sistema debe poder USARSE por alguien que no programó: una interfaz simple que reciba texto (o un archivo) y muestre los resultados del análisis de forma visual. No se evalúa el diseño gráfico, sino que FUNCIONE y deje ver el sistema en acción.

Herramientas recomendadas (elige una): Gradio (la más rápida; corre en Colab y genera un enlace para compartir), Streamlit (ideal para un panel/dashboard) o un cuaderno interactivo con widgets (ipywidgets).

La interfaz debe permitir, como mínimo, una de estas dos modalidades:

- Modo "una opinión": el usuario pega un texto y la interfaz devuelve el sentimiento, el tema y/o la categoría predichos (y, si aplica, los aspectos).
- Modo "lote / panel": el usuario sube un archivo (CSV) con muchos textos y la interfaz muestra un resumen: % por sentimiento, temas principales (LDA) y ejemplos representativos.

## 6. La presentación final

Todo el trabajo se defiende en UNA sola presentación (≈ 8–10 min por persona + preguntas) que cumple dos funciones: explicar el pipeline y demostrar el sistema en vivo. Estructura sugerida:

1. El problema y el caso de uso elegido (¿qué se resuelve y para quién?).
2. Los datos: origen, tamaño, cómo se etiquetaron/prepararon.
3. El pipeline, paso a paso: preprocesamiento → representación → temas (LDA) → sentimiento → clasificación.
4. La comparación de modelos: clásico vs. neuronal, con la tabla de métricas y la matriz de confusión.
5. DEMOSTRACIÓN EN VIVO de la interfaz (lo más importante): probar el sistema con ejemplos reales, incluido algún caso difícil.
6. Desafíos encontrados y decisiones tomadas (ironía, negación, desbalance, datos escasos…).
7. Conclusiones, limitaciones y posibles mejoras.
