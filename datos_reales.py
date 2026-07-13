# ============================================================
# Corpus REAL de resenas de e-commerce en espanol
# Fuente: Amazon Reviews Multi (subconjunto en espanol)
#   dataset SetFit/amazon_reviews_multi_es (Hugging Face)
# Resenas reales de Amazon Espana con estrellas de 1 a 5
# Se descarga y se cachea localmente en data/
# ============================================================

import os                           # para manejar rutas y carpetas
import json                         # para leer el archivo jsonl
import urllib.request               # para descargar el dataset
import pandas as pd                 # para devolver el corpus como DataFrame

from modelos import detectar_aspectos   # reutilizamos la deteccion de aspectos

# URL del archivo de resenas reales (subconjunto de prueba, 5000 resenas)
URL = ("https://huggingface.co/datasets/SetFit/amazon_reviews_multi_es/"
       "resolve/main/test.jsonl")

# Carpeta y archivo donde se guarda la copia local (para no descargar cada vez)
CARPETA_DATOS = "data"
ARCHIVO_LOCAL = os.path.join(CARPETA_DATOS, "amazon_es.jsonl")


def _descargar_si_falta():
    # Descarga el dataset solo si todavia no esta en disco
    os.makedirs(CARPETA_DATOS, exist_ok=True)         # crea la carpeta data/ si no existe
    if not os.path.exists(ARCHIVO_LOCAL):
        print("Descargando resenas reales desde Hugging Face...")
        urllib.request.urlretrieve(URL, ARCHIVO_LOCAL)
        print("Descarga completa:", ARCHIVO_LOCAL)
    else:
        print("Usando copia local:", ARCHIVO_LOCAL)


def _estrellas_a_sentimiento(label):
    # Convierte la estrella (0=1estrella ... 4=5estrellas) a 3 clases
    # 0-1 estrellas -> negativo ; 2 estrellas -> neutro ; 3-4 estrellas -> positivo
    if label <= 1:
        return "negativo"
    if label == 2:
        return "neutro"
    return "positivo"


def cargar_corpus(n=None):
    # Devuelve las resenas reales como DataFrame con el mismo formato que el sintetico
    _descargar_si_falta()

    filas = []                                   # aca guardamos cada resena
    with open(ARCHIVO_LOCAL, encoding="utf-8") as f:
        for linea in f:
            d = json.loads(linea)                # cada linea es un objeto JSON
            texto = d["text"].strip()
            if not texto:                        # saltamos resenas vacias
                continue
            sentimiento = _estrellas_a_sentimiento(d["label"])
            aspecto = detectar_aspectos(texto)[0]   # aspecto principal detectado
            filas.append({"texto": texto, "sentimiento": sentimiento, "aspecto": aspecto})

    df = pd.DataFrame(filas)
    if n is not None:                            # opcionalmente recortamos el tamano
        df = df.sample(n=n, random_state=42).reset_index(drop=True)
    return df


if __name__ == "__main__":
    df = cargar_corpus()
    print("Total de resenas reales:", len(df))
    print("Distribucion por sentimiento:")
    print(df["sentimiento"].value_counts())
    print("Ejemplos:")
    print(df.head(5).to_string(index=False))
