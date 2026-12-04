#streamlit run app/interfaz.py


import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st


ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT / "src"))
from similarity import matriz_similitud, top_n, matriz_frases  # noqa: E402
from segment import segmentar  # noqa: E402
from embeddings import cargar_modelo  # noqa: E402

DATA = ROOT / "data" / "processed"

st.set_page_config(page_title="Comparador de letras", layout="wide")


@st.cache_data(show_spinner="Cargando canciones y embeddings…")
def cargar_datos():
    df = pd.read_parquet(DATA / "songs_clean.parquet").reset_index(drop=True)
    E = np.load(DATA / "song_embeddings.npy")
    S = np.asarray(matriz_similitud(E))
    return df, S


@st.cache_resource(show_spinner="Cargando modelo all-mpnet-base-v2 (la 1.ª vez descarga ~400 MB)…")
def modelo():
    return cargar_modelo()


@st.cache_data(show_spinner=False)
def lineas(letra: str):
    return list(segmentar(letra))


@st.cache_data(show_spinner="Calculando similitud frase–frase…")
def sim_frases(_model, frases_1: tuple, frases_2: tuple):
    # _model con guion bajo → Streamlit no intenta hashearlo
    return np.asarray(matriz_frases(_model, list(frases_1), list(frases_2)), dtype=float)


df, S = cargar_datos()


def titulo(i: int) -> str:
    return f"{df.at[i, 'song']} – {df.at[i, 'artist']}"


def corto(texto: str, n: int = 70) -> str:
    return texto if len(texto) <= n else texto[: n - 1] + "…"


def puntos_seleccionados(event):
    """Devuelve la lista de puntos clicados en un plotly_chart con on_select."""
    if event is None:
        return []
    try:
        return list(event["selection"]["points"])
    except Exception:
        try:
            return list(event.selection.points)
        except Exception:
            return []


# ── Estado ───────────────────────────────────────────────────────────────────
for k, v in {"texto_1": None, "texto_2": None}.items():
    st.session_state.setdefault(k, v)


# ── Comparación frase–frase (se reutiliza en Nivel 2 y Matriz global) ────────
def render_comparacion(i: int, j: int, key: str):
    f1, f2 = lineas(df.at[i, "lyrics"]), lineas(df.at[j, "lyrics"])
    M = sim_frases(modelo(), tuple(f1), tuple(f2))

    c1, c2, c3 = st.columns([2, 2, 1])
    c1.markdown(f"**texto_1:** {titulo(i)}  \n`{df.at[i, 'main_genre']}` · {len(f1)} líneas")
    c2.markdown(f"**texto_2:** {titulo(j)}  \n`{df.at[j, 'main_genre']}` · {len(f2)} líneas")
    c3.metric("Similitud global", f"{S[i, j]:.3f}")

    # Rango de color real (excluye la diagonal si es la misma canción)
    valores = M[~np.eye(*M.shape, dtype=bool)] if i == j else M.ravel()
    zmin, zmax = float(valores.min()), float(valores.max())

    hover = np.empty(M.shape + (2,), dtype=object)
    for r, a in enumerate(f1):
        for c, b in enumerate(f2):
            hover[r, c, 0] = corto(a, 90)
            hover[r, c, 1] = corto(b, 90)

    fig = go.Figure(
        go.Heatmap(
            z=M,
            x=list(range(len(f2))),
            y=list(range(len(f1))),
            customdata=hover,
            zmin=zmin,
            zmax=zmax,
            colorscale="Viridis",
            colorbar=dict(title="sim"),
            hovertemplate=(
                "<b>T1 [%{y}]</b> %{customdata[0]}<br>"
                "<b>T2 [%{x}]</b> %{customdata[1]}<br>"
                "similitud = %{z:.3f}<extra></extra>"
            ),
        )
    )
    fig.update_layout(
        height=int(min(max(420, 14 * len(f1)), 1100)),
        margin=dict(l=10, r=10, t=30, b=10),
        xaxis_title="Línea j de texto_2",
        yaxis_title="Línea i de texto_1",
        yaxis_autorange="reversed",
    )

    event = st.plotly_chart(fig, on_select="rerun", selection_mode="points", key=f"{key}_hm_{i}_{j}")

    k_fila, k_col, k_last = f"{key}_fila_{i}_{j}", f"{key}_col_{i}_{j}", f"{key}_last_{i}_{j}"
    pts = puntos_seleccionados(event)
    if pts:
        try:
            r, c = int(pts[0]["y"]), int(pts[0]["x"])
            if st.session_state.get(k_last) != (r, c):  # solo aplicar clics nuevos
                st.session_state[k_fila], st.session_state[k_col] = r, c
                st.session_state[k_last] = (r, c)
        except (KeyError, TypeError, ValueError):
            pass

    st.markdown("##### Lineas mas parecidas")
    M2 = M.copy()
    if i == j:
        np.fill_diagonal(M2, -np.inf)
    orden = np.argsort(M2, axis=None)[::-1][:10]
    filas = [
        {"i": int(a), "línea texto_1": f1[a], "j": int(b), "línea texto_2": f2[b],
         "similitud": round(float(M[a, b]), 3)}
        for a, b in zip(*np.unravel_index(orden, M.shape))
    ]
    st.dataframe(pd.DataFrame(filas), hide_index=True)

    s1, s2 = st.columns(2)
    r = s1.selectbox("Línea i (texto_1)", range(len(f1)), key=k_fila,
                     format_func=lambda k: f"{k}: {corto(f1[k], 60)}")
    c = s2.selectbox("Línea j (texto_2)", range(len(f2)), key=k_col,
                     format_func=lambda k: f"{k}: {corto(f2[k], 60)}")

    l1, l2, l3 = st.columns([2, 2, 1])
    l1.info(f"**Línea {r} de texto_1**\n\n{f1[r]}")
    l2.success(f"**Línea {c} de texto_2**\n\n{f2[c]}")
    l3.metric("Similitud (i, j)", f"{M[r, c]:.3f}")




tab_comp, tab_glob = st.tabs(["Comparacion de canciones", "Matriz global"])

with tab_comp:
    st.subheader("Opciones de canciones")
    f1c, f2c = st.columns([1, 2])
    generos = sorted(df["main_genre"].unique())
    sel_gen = f1c.multiselect("Género", generos, placeholder="Todos")
    busqueda = f2c.text_input("Buscar por título o artista")

    vista = df
    if sel_gen:
        vista = vista[vista["main_genre"].isin(sel_gen)]
    if busqueda:
        q = busqueda.lower()
        vista = vista[vista["song"].str.lower().str.contains(q, regex=False)
                      | vista["artist"].str.lower().str.contains(q, regex=False)]
    vista = vista.sort_values("popularity", ascending=False)

    if vista.empty:
        st.warning("No hay canciones con esos filtros.")
    else:
        idx = st.selectbox(f"Canción ({len(vista)} resultados)", vista.index.tolist(), format_func=titulo)
        izq, der = st.columns([1, 2])
        with izq:
            st.markdown(f"### {df.at[idx, 'song']}\n**{df.at[idx, 'artist']}**")
            st.markdown(
                f"- Género: `{df.at[idx, 'main_genre']}` ({df.at[idx, 'genre']})\n"
                f"- Emoción: `{df.at[idx, 'emotion']}`\n"
                f"- Popularidad: `{df.at[idx, 'popularity']}`\n"
                f"- ID: `{idx}`"
            )
            if st.button("elegir", type="primary"):
                st.session_state.texto_1 = int(idx)
                st.session_state.texto_2 = None
        with der:
            with st.container(height=480):
                st.text(df.at[idx, "lyrics"])



    st.subheader("Comparacion frase a frase")
    t1 = st.session_state.texto_1
    if t1 is None:
        st.info("Elige una canción arriba y presiona **Usar como texto_1**.")
    else:
        st.markdown(f"Canciones más similares a **{titulo(t1)}**")
        res = [int(k) for k in top_n(S, t1, 10)]
        tabla = pd.DataFrame({
            "Canción": [df.at[k, "song"] for k in res],
            "Artista": [df.at[k, "artist"] for k in res],
            "Género": [df.at[k, "main_genre"] for k in res],
            "Similitud": [float(S[t1, k]) for k in res],
        })
        smin, smax = float(tabla["Similitud"].min()), float(tabla["Similitud"].max())
        sel = st.dataframe(
            tabla, hide_index=True,
            on_select="rerun", selection_mode="single-row",
            key=f"n1_tabla_{t1}_{10}",
            column_config={"Similitud": st.column_config.ProgressColumn(
                "Similitud", format="%.3f", min_value=min(smin, 0.0), max_value=max(smax, 1e-6))},
        )

        try:
            filas = list(sel["selection"]["rows"])
        except Exception:
            filas = []
        if filas:
            elegido = res[filas[0]]
            if st.session_state.texto_2 != elegido:
                st.session_state.texto_2 = elegido
                st.rerun()  # para que la barra lateral se actualice al instante

        t2 = st.session_state.texto_2
        if t2 is None or t2 not in res:
            st.info("Aún no eliges texto_2 de esta lista.")
        else:
            with st.expander("lyrics texto 2"):
                st.text(df.at[t2, "lyrics"])



    st.subheader("Mapa de calor")
    t1, t2 = st.session_state.texto_1, st.session_state.texto_2
    if t1 is None:
        st.info("Primero elige **texto_1** en la sección 1.")
    else:
        if t2 is None:
            st.info("Elige el texto 2")
        else:
            render_comparacion(t1, t2, "n2")


#matriz global
with tab_glob:
    st.subheader("Matriz de similitud entre canciones")
    g1, g2 = st.columns([2, 1])
    gens = g1.multiselect("Géneros", generos, default=generos)
    por_gen = g2.slider("Canciones por género (las más populares)", 5, 50, 15)

    if not gens:
        st.warning("Elige al menos un género.")
    else:
        sub = (df[df["main_genre"].isin(gens)]
               .sort_values(["main_genre", "popularity"], ascending=[True, False])
               .groupby("main_genre", group_keys=False).head(por_gen))
        ids = sub.index.tolist()
        k = len(ids)
        M = S[np.ix_(ids, ids)]
        fuera_diag = M[~np.eye(k, dtype=bool)]
        zmin, zmax = float(fuera_diag.min()), float(fuera_diag.max())

        nombres = [corto(titulo(x), 50) for x in ids]
        hover = np.empty((k, k, 2), dtype=object)
        for r in range(k):
            for c in range(k):
                hover[r, c, 0], hover[r, c, 1] = nombres[r], nombres[c]

        # Etiquetas y separadores por bloque de género
        bloques = sub["main_genre"].tolist()
        cortes = [p for p in range(1, k) if bloques[p] != bloques[p - 1]]
        inicios = [0] + cortes
        finales = cortes + [k]
        tickvals = [(a + b - 1) / 2 for a, b in zip(inicios, finales)]
        ticktext = [bloques[a] for a in inicios]

        fig = go.Figure(go.Heatmap(
            z=M, x=list(range(k)), y=list(range(k)), customdata=hover,
            zmin=zmin, zmax=zmax, colorscale="Viridis", colorbar=dict(title="sim"),
            hovertemplate="%{customdata[0]}<br>%{customdata[1]}<br>similitud = %{z:.3f}<extra></extra>",
        ))
        for p in cortes:
            fig.add_hline(y=p - 0.5, line_color="white", line_width=1)
            fig.add_vline(x=p - 0.5, line_color="white", line_width=1)
        fig.update_layout(
            height=750, margin=dict(l=10, r=10, t=30, b=10),
            xaxis=dict(tickvals=tickvals, ticktext=ticktext, tickangle=-45),
            yaxis=dict(tickvals=tickvals, ticktext=ticktext, autorange="reversed"),
        )

        st.caption(f"{k} canciones ordenadas por género. Rango de color sin la diagonal: "
                   f"{zmin:.2f} – {zmax:.2f}. Haz clic en una celda para comparar ese par.")
        event = st.plotly_chart(fig, on_select="rerun", selection_mode="points", key="glob_hm")

        # Validar selectores si cambió el subconjunto
        for kk, default in (("g_a", ids[0]), ("g_b", ids[min(1, k - 1)])):
            if st.session_state.get(kk) not in ids:
                st.session_state[kk] = default

        pts = puntos_seleccionados(event)
        if pts:
            try:
                r, c = int(pts[0]["y"]), int(pts[0]["x"])
                par = (ids[r], ids[c])
                if st.session_state.get("g_last") != par:
                    st.session_state.g_a, st.session_state.g_b = par
                    st.session_state.g_last = par
            except (KeyError, TypeError, ValueError, IndexError):
                pass
            
        # Selectores del par: muestran la celda que se clicó y permiten
        # elegir el par a mano si el clic en el heatmap no funciona.
        a1, a2 = st.columns(2)
        a = a1.selectbox("Canción A (fila)", ids, key="g_a", format_func=titulo)
        b = a2.selectbox("Canción B (columna)", ids, key="g_b", format_func=titulo)

        # Reutiliza la misma vista frase a frase del Nivel 2 con ese par.
        st.divider()
        render_comparacion(a, b, "glob")


