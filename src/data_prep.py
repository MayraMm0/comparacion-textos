# ejecutar con (desde raíz): python src/data_prep.py
import re
from pathlib import Path

import pandas as pd
from langdetect import detect, DetectorFactory

DetectorFactory.seed = 0

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw" / "archive" / "final_milliondataset_BERT_500K_revised.json"
OUT = ROOT / "data" / "processed" / "songs_clean.parquet"

GENEROS = ["hip hop", "rock", "pop", "country", "folk",
           "jazz", "soul", "reggae", "electronic", "indie rock"]
CANDIDATAS_POR_GENERO = 400
CANCIONES_POR_GENERO = 200
MIN_PALABRAS = 50
MIN_LINEAS = 10


def cargar_datos(ruta):
    cols = ["Artist(s)", "song", "text", "Genre", "emotion", "Popularity"]
    partes = []
    for chunk in pd.read_json(ruta, lines=True, chunksize=50_000):
        partes.append(chunk[cols])
    df = pd.concat(partes, ignore_index=True)
    return df.rename(columns={"Artist(s)": "artist", "text": "lyrics",
                              "Genre": "genre", "Popularity": "popularity"})
    
    
def limpiar_tabla(df):
    df = df.dropna(subset=["song"])
    df = df.drop_duplicates(subset=["artist", "song"])
    df["main_genre"] = df["genre"].str.split(",").str[0].str.strip()
    return df


def preseleccionar(df):
    df = df[df["main_genre"].isin(GENEROS)].copy()
    df["lyrics"] = df["lyrics"].apply(limpiar_letra)
    df = df[df["lyrics"].str.split().str.len() >= MIN_PALABRAS]
    df = df[df["lyrics"].str.count("\n") + 1 >= MIN_LINEAS]
    return (df.sort_values("popularity", ascending=False)
              .groupby("main_genre")
              .head(CANDIDATAS_POR_GENERO))


def detectar_idioma(texto):
    try:
        return detect(texto[:1000])
    except Exception:
        return "desconocido"


def limpiar_letra(texto):
    texto = re.sub(r"\[.*?\]", "", texto)
    lineas = [l.strip() for l in texto.split("\n")]
    return "\n".join(l for l in lineas if l)


def main():
    df = cargar_datos(RAW)
    df = limpiar_tabla(df)
    cand = preseleccionar(df).copy()

    cand["lang"] = cand["lyrics"].apply(detectar_idioma)
    muestra = (cand[cand["lang"] == "en"]
               .groupby("main_genre")
               .head(CANCIONES_POR_GENERO)
               .reset_index(drop=True))

    OUT.parent.mkdir(parents=True, exist_ok=True)
    muestra.to_parquet(OUT, index=False)
    print(f"Guardadas {len(muestra)} canciones en {OUT}")


if __name__ == "__main__":
    main()