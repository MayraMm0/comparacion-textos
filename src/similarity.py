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

    # Validación: mismo artista vs. distinto artista
    artistas = df["artist"].to_numpy()
    mismo = artistas[:, None] == artistas[None, :]
    np.fill_diagonal(mismo, False)
    distinto = ~mismo
    np.fill_diagonal(distinto, False)

    print("Mismo artista:   ", S[mismo].mean())
    print("Distinto artista:", S[distinto].mean())