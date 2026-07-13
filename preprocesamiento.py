# ============================================================
# Pipeline de preprocesamiento REUTILIZABLE (Requisito 1)
# Materia: PLN - Maestria en IA - UCB
# Mismo pipeline visto en clase: normalizar -> tokenizar ->
# stop words -> stemming / lematizacion
# ============================================================

import re                                   # expresiones regulares para limpiar el texto
from unidecode import unidecode             # quita tildes y caracteres especiales

# --- Stop words en espanol (hechas a mano, como en clase) ---
# Se listan las palabras vacias que no aportan significado
STOP_ES = ("el la los las un una unos unas de del al a en y o u que se su sus por "
           "para con sin sobre entre como mas muy ya lo le les es son fue era esta "
           "este estos estas esa ese eso esos esas tiene tienen tuvo ha he han "
           "me te nos les mi tu si no ni").split()

# IMPORTANTE: conservamos las negaciones porque cambian el sentimiento
# Por eso quitamos 'no' y 'ni' de la lista de stop words
NEGACIONES = {"no", "ni", "nunca", "nada", "sin", "tampoco", "jamas"}
STOP_ES = [w for w in STOP_ES if w not in NEGACIONES]


def normalizar_texto(texto):
    # Recibe un texto crudo y devuelve el texto limpio
    texto = texto.lower()                             # 1. todo a minusculas
    texto = re.sub(r'https?\S+', ' url ', texto)      # 2a. reemplaza URLs por la palabra url
    texto = re.sub(r'@\w+', ' user ', texto)          # 2b. reemplaza menciones por la palabra user
    texto = unidecode(texto)                          # 3. quita las tildes (nino -> nino)
    texto = re.sub(r'[^a-z0-9\s]', ' ', texto)        # 4. quita puntuacion y simbolos
    texto = re.sub(r'\s+', ' ', texto).strip()        # 5. colapsa espacios repetidos
    return texto


def tokenizar(texto):
    # Divide el texto ya normalizado en una lista de palabras
    return texto.split()


def quitar_stopwords(tokens):
    # Filtra las palabras vacias, conservando las negaciones
    return [w for w in tokens if w not in STOP_ES]


# El stemmer se importa aqui para no cargar nltk si no se usa
_stemmer = None


def _obtener_stemmer():
    # Crea el stemmer una sola vez (patron singleton) para ir mas rapido
    global _stemmer
    if _stemmer is None:
        from nltk.stem.snowball import SnowballStemmer   # stemmer de Snowball para espanol
        _stemmer = SnowballStemmer('spanish')
    return _stemmer


def aplicar_stemming(tokens):
    # Reduce cada palabra a su raiz (corriendo -> corr)
    stemmer = _obtener_stemmer()
    return [stemmer.stem(w) for w in tokens]


def preprocesar(texto, usar_stemming=True):
    # Pipeline completo de principio a fin, listo para reutilizar
    texto = normalizar_texto(texto)          # limpia el texto
    tokens = tokenizar(texto)                # lo divide en palabras
    tokens = quitar_stopwords(tokens)        # elimina las palabras vacias
    if usar_stemming:                        # opcionalmente reduce a la raiz
        tokens = aplicar_stemming(tokens)
    return tokens


def preprocesar_texto(texto, usar_stemming=True):
    # Igual que preprocesar pero devuelve un string (util para los vectorizadores)
    return " ".join(preprocesar(texto, usar_stemming))


# --- Prueba rapida del pipeline ---
if __name__ == "__main__":
    ejemplo = "El envio NO llego a tiempo, pero el producto es excelente @tienda http://x.com"
    print("Texto original :", ejemplo)
    print("Normalizado    :", normalizar_texto(ejemplo))
    print("Tokens limpios :", preprocesar(ejemplo, usar_stemming=False))
    print("Con stemming   :", preprocesar(ejemplo, usar_stemming=True))
