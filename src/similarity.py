import numpy as np

def matriz_similitud(E):
    # E es la matriz de embeddings de canciones
    # devuelve la matriz de similitud coseno
    # multiplicación con transpuesta
    return E @ E.T

def top_n(S, idx, n=5):
    # S es matriz de similitud
    # idx es el índice de la canción a comparar
    # devuelve los índices de las n canciones más similares a idx
    orden = np.argsort(S[idx])[::-1]
    orden = orden[orden != idx]
    return orden[:n]

# Nivel 2: Comparación frase a frase
# el usuario elige texto_1 y texto_2, y se devuelve una matriz frase-frase
# las canciones se parten en frases
def matriz_frases(model, frases_1, frases_2):
    E1 = model.encode(frases_1, normalize_embeddings=True)
    E2 = model.encode(frases_2, normalize_embeddings=True)

    # misma idea que la matriz global, pero entre líneas de dos canciones
    return E1 @ E2.T


# prueba
if __name__ == "__main__":
    from pathlib import Path
    import pandas as pd

    root = Path(__file__).resolve().parent.parent
    df = pd.read_parquet(root / "data/processed/songs_clean.parquet")
    E = np.load(root / "data/processed/song_embeddings.npy")
    S = matriz_similitud(E)

    i = 0
    print("Base:", df.loc[i, "song"], "-", df.loc[i, "artist"], f"({df.loc[i, 'main_genre']})")
    for j in top_n(S, i, 5):
        print(f"  {S[i, j]:.3f}  {df.loc[j, 'song']} - {df.loc[j, 'artist']} ({df.loc[j, 'main_genre']})")

    #  Prueba matriz frase a frase
    from embeddings import cargar_modelo
    from segment import segmentar
    
    model = cargar_modelo()

    # texto_1 = canción 0; texto_2 = su canción más similar
    j = top_n(S, i, 1)[0]
    frases_1 = segmentar(df.loc[i, "lyrics"])
    frases_2 = segmentar(df.loc[j, "lyrics"])

    M = matriz_frases(model, frases_1, frases_2)
    print("Forma de M:", M.shape)

    # argmax() da la posición del máximo como si la matriz fuera una lista plana;
    # unravel_index la convierte de vuelta a coordenadas (fila, columna).
    fi, fj = np.unravel_index(M.argmax(), M.shape)
    print(f"Par más similar ({M[fi, fj]:.3f}):")
    print("  texto_1:", frases_1[fi])
    print("  texto_2:", frases_2[fj])