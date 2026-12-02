# tanto para canciones más similares a text_1 y la matriz de similitud necesitamos:
#     un vector por canción (embedding) -> comparar es checar que tan cerca están sus vectores
from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "processed" / "songs_clean.parquet"
OUT = ROOT / "data" / "processed" / "song_embeddings.npy"

MODEL_NAME = "all-mpnet-base-v2"
MAX_TOKENS = 300

# carga modelo de Hugging Face (all-mpnet-base-v2) que convierte texto en vector
def cargar_modelo():
    return SentenceTransformer(MODEL_NAME)

# Como las canciones se pasan de tokens las dividimos en fragmentos de máximo MAX_TOKENS
def dividir_en_fragmentos(model, letra, max_tokens=MAX_TOKENS):
    fragmentos, actual, n_actual = [], [], 0
    for linea in letra.split("\n"):
        n = len(model.tokenizer.tokenize(linea))
        if actual and n_actual + n > max_tokens:
            fragmentos.append("\n".join(actual))
            actual, n_actual = [], 0
        actual.append(linea)
        n_actual += n
    if actual:
        fragmentos.append("\n".join(actual))
    return fragmentos

# Función principal
def embeddings_canciones(model, letras):
    # 1. Juntar -> fragmenta canciones y las pone en una sola lista
    # duenos guarda el num de la canción a la que pertenece
    frags, duenos = [], []
   
    # 2. Codificar -> manda todos los fragmentos al modelo, y recibe un vector por fragmento
    for i, letra in enumerate(letras): # devuelve pares (indice, elemento)
        fs = dividir_en_fragmentos(model, letra)
        frags.extend(fs) # extend: agrega cada elemento de una lista
        duenos.extend([i] * len(fs))

    embs = model.encode(frags, batch_size=32, show_progress_bar=True,
                        normalize_embeddings=True)

    # 3. Reagrupar -> suma embeddings de cada fragmento a su canción, y normaliza resultado
    E = np.zeros((len(letras), embs.shape[1]), dtype=np.float32)
    np.add.at(E, np.array(duenos), embs) # suma cada embedding de su fragmento en la fila de su canción
    E /= np.linalg.norm(E, axis=1, keepdims=True) # calcula longitud de cada fila
    
    # Obtenemos un vector por canción que representa letra completa
    return E

# lee el parquet, carga el modelo, calcula los vectores y los guarda en song_embeddings.npy
def main():
    df = pd.read_parquet(DATA)
    model = cargar_modelo()
    E = embeddings_canciones(model, df["lyrics"].tolist())
    np.save(OUT, E)
    print(f"Embeddings {E.shape} guardados en {OUT}")


if __name__ == "__main__":
    main()