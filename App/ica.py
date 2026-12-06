"""ICA pesticide registry: ETL, analytics dashboard and avocado inputs.

Source: PUBLICACION-BD_RN-RF-4.xlsx (ICA national registry of chemical
pesticides). The Excel has two sheets with different headers; both are
harmonized to the same columns and cleaned into base_ica_limpia.csv.
"""

import os
import re
import unicodedata

import pandas as pd

CARPETA = os.path.dirname(os.path.abspath(__file__))
EXCEL_ICA = os.path.join(CARPETA, "datos_ica", "PUBLICACION-BD_RN-RF-4.xlsx")
CSV_ICA = os.path.join(CARPETA, "datos_ica", "base_ica_limpia.csv")

COLUMNAS = [
    "No REGISTRO", "NOMBRE DEL PRODUCTO", "NOMBRE EMPRESA", "INGREDIENTE ACTIVO",
    "CONCENTRACION", "CAT TOXIC", "CLASE DE PRODUCTO", "TIPO FOR.", "CULTIVO",
]
COLUMNAS_TEXTO = ["NOMBRE DEL PRODUCTO", "NOMBRE EMPRESA", "INGREDIENTE ACTIVO", "CULTIVO", "TIPO FOR."]

# Sheet "Table 2" uses other headers for the same data.
RENOMBRAR_TABLA_2 = {
    "REGISTRO DE VENTA ICA": "No REGISTRO",
    "NOMBRE COMERCIAL PRODUCTO": "NOMBRE DEL PRODUCTO",
    "NOMBRE EMPRESA PROPIETARIA": "NOMBRE EMPRESA",
    "INGREDIENTE(S) ACTIVOS(S) DE LA FORMULACION": "INGREDIENTE ACTIVO",
    "CONCENTRACIÓN INGREDIENTE(S) ACTIVOS(S)": "CONCENTRACION",
    "TIPO DE FORMULACIÓN": "TIPO FOR.",
    "CATEGORIA TOXICOLOGICA": "CAT TOXIC",
    "CLASIFICACION DE PRODUCTOS AREA": "CLASE DE PRODUCTO",
    "CULTIVO(S) AUTORIZADO(S)": "CULTIVO",
}

# Toxicological categories: Ia/Ib extremely/highly, II moderately,
# III slightly, IV practically non-toxic. Typos in the source use l/1 for I.
TOXICIDADES_VALIDAS = {"IA", "IB", "I", "II", "III", "IV"}
ORDEN_TOXICIDAD = ["IA", "IB", "I", "II", "III", "IV", "SIN DATO"]


def _sin_tildes(texto):
    """Remove accents but keep the Spanish Ñ (CAÑA must not become CANA)."""
    texto = str(texto).replace("Ñ", "\0").replace("ñ", "\1")
    texto = "".join(c for c in unicodedata.normalize("NFD", texto) if unicodedata.category(c) != "Mn")
    return texto.replace("\0", "Ñ").replace("\1", "ñ")


def _texto_limpio(valor):
    if pd.isna(valor):
        return ""
    return " ".join(str(valor).split()).upper()


def normalizar_toxicidad(valor):
    if valor is None or pd.isna(valor):
        return "SIN DATO"
    texto = str(valor).upper().replace(" ", "").replace("L", "I").replace("1", "I")
    return texto if texto in TOXICIDADES_VALIDAS else "SIN DATO"


# Product classes found in the registry, with the typos seen in the source.
CLASES_BASE = ["FUNGICIDA", "INSECTICIDA", "ACARICIDA", "HERBICIDA", "BACTERICIDA",
               "NEMATICIDA", "MOLUSQUICIDA", "RODENTICIDA", "DEFOLIANTE"]
ERRATAS_CLASE = {"HERBCIDA": "HERBICIDA", "HEBICIDA": "HERBICIDA", "FUGICIDA": "FUNGICIDA",
                 "INSECTICIA": "INSECTICIDA"}


def normalizar_clase(valor):
    """Canonical class: the base classes found, in order; regulators unified."""
    palabras = re.split(r"[^A-ZÑ]+", _sin_tildes(_texto_limpio(valor)))
    encontradas = []
    for palabra in palabras:
        palabra = ERRATAS_CLASE.get(palabra, palabra)
        if palabra.endswith("S") and palabra[:-1] in CLASES_BASE:
            palabra = palabra[:-1]
        if palabra in ("REGULADOR", "ACTIVADOR"):
            palabra = "REGULADOR FISIOLOGICO"
        if (palabra in CLASES_BASE or palabra == "REGULADOR FISIOLOGICO") and palabra not in encontradas:
            encontradas.append(palabra)
    return " ".join(encontradas) if encontradas else "SIN DATO"


def limpiar_tabla(crudo):
    df = crudo.copy()
    df.columns = [" ".join(str(c).split()) for c in df.columns]
    for columna in COLUMNAS_TEXTO:
        if columna in df.columns:
            df[columna] = df[columna].map(_texto_limpio)
    df["CAT TOXIC"] = df["CAT TOXIC"].map(normalizar_toxicidad)
    df["CLASE DE PRODUCTO"] = df["CLASE DE PRODUCTO"].map(normalizar_clase)
    df["APLICA AGUACATE"] = df["CULTIVO"].map(lambda c: "AGUACATE" in _sin_tildes(c))
    return df


def etl_excel(ruta_excel=EXCEL_ICA):
    """Read both sheets, harmonize headers, clean and drop duplicates."""
    hojas = pd.read_excel(ruta_excel, sheet_name=None)
    partes = []
    for nombre, hoja in hojas.items():
        hoja = hoja.copy()
        hoja.columns = [" ".join(str(c).split()) for c in hoja.columns]
        hoja = hoja.rename(columns=RENOMBRAR_TABLA_2)
        hoja = hoja[[c for c in COLUMNAS if c in hoja.columns]]
        hoja["FUENTE"] = nombre
        partes.append(hoja)
    df = limpiar_tabla(pd.concat(partes, ignore_index=True))
    df = df[df["NOMBRE DEL PRODUCTO"] != ""]
    return df.drop_duplicates(subset=["No REGISTRO", "NOMBRE DEL PRODUCTO"]).reset_index(drop=True)


def cargar_base(ruta_excel=EXCEL_ICA, ruta_csv=CSV_ICA):
    """Use the cleaned CSV; rebuild it when it is missing or older than the Excel."""
    if not os.path.exists(ruta_csv) or (
        os.path.exists(ruta_excel) and os.path.getmtime(ruta_excel) > os.path.getmtime(ruta_csv)
    ):
        os.makedirs(os.path.dirname(ruta_csv), exist_ok=True)
        etl_excel(ruta_excel).to_csv(ruta_csv, index=False)
    return pd.read_csv(ruta_csv, dtype=str, keep_default_na=False).assign(
        **{"APLICA AGUACATE": lambda d: d["APLICA AGUACATE"] == "True"}
    )


def insumos_aguacate(df, clase=None, ingredientes=None):
    """Products authorized for avocado, optionally by class and active ingredients."""
    resultado = df[df["APLICA AGUACATE"]]
    if clase and clase != "TODAS":
        resultado = resultado[resultado["CLASE DE PRODUCTO"].str.contains(clase, na=False)]
    if ingredientes:
        patron = "|".join(re.escape(_sin_tildes(i.upper())) for i in ingredientes)
        resultado = resultado[resultado["INGREDIENTE ACTIVO"].map(_sin_tildes).str.contains(patron, na=False)]
    return resultado


def lista_cultivos(df, minimo=5):
    """Individual crops (the CULTIVO column holds comma or dash separated lists)."""
    cultivos = df["CULTIVO"].map(_sin_tildes).str.split(r"\s*[,;]\s*|\s+-\s+|\s+Y\s+").explode().str.strip()
    conteo = cultivos[cultivos.str.len() > 2].value_counts()
    return sorted(conteo[conteo >= minimo].index)


# ---------------------------------------------------------------- interface

COLUMNAS_TABLA = ["NOMBRE DEL PRODUCTO", "NOMBRE EMPRESA", "INGREDIENTE ACTIVO", "CAT TOXIC", "CLASE DE PRODUCTO", "CULTIVO"]


def indicadores(sel, total):
    """KPI del filtro: [(etiqueta, valor, nota)] para los bloques del dashboard."""
    n = len(sel)
    fungicidas = sel["CLASE DE PRODUCTO"].str.contains("FUNGICIDA", na=False).sum() / n if n else 0.0
    return [("Registros", str(n), f"de {total}"),
            ("Aguacate", str(int(sel["APLICA AGUACATE"].sum())), "autorizados"),
            ("Fungicidas", f"{fungicidas:.0%}", "del filtro"),
            ("Empresas", str(sel["NOMBRE EMPRESA"].nunique()), "distintas")]


def _ejes_oscuros(fig, ax, titulo):
    import estilo
    fig.patch.set_alpha(0)
    ax.set_facecolor("none")
    ax.set_title(titulo, color=estilo.TEXTO, fontsize=12, fontweight="bold", loc="left", pad=12)
    ax.tick_params(colors=estilo.TENUE, labelsize=9)
    for lado, borde in ax.spines.items():
        borde.set_visible(lado == "bottom")
        borde.set_color((1, 1, 1, 0.12))
    ax.xaxis.label.set_color(estilo.TENUE)
    ax.grid(axis="x", color=(1, 1, 1, 0.06))
    ax.set_axisbelow(True)


def _figuras(df):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    import estilo
    paleta = [estilo.TEAL, estilo.LIMA, estilo.AZUL, "#9b8cff", estilo.AMBAR, "#ff7a8a", "#7fd1ff"]

    fig_tox, ax = plt.subplots(figsize=(5, 4))
    _ejes_oscuros(fig_tox, ax, "Categoría toxicológica")
    conteo = df["CAT TOXIC"].value_counts().reindex(ORDEN_TOXICIDAD).dropna()
    if len(conteo):
        _, _, autotextos = ax.pie(conteo, autopct=lambda p: f"{p:.0f}%" if p >= 4 else "", startangle=90,
                                  wedgeprops={"width": 0.38, "edgecolor": estilo.FONDO, "linewidth": 2},
                                  colors=paleta[: len(conteo)], pctdistance=0.8)
        ax.legend(conteo.index, loc="center left", bbox_to_anchor=(1, 0.5), frameon=False,
                  labelcolor=estilo.TEXTO, fontsize=9)
        for t in autotextos:
            t.set_color(estilo.FONDO)
            t.set_fontsize(8)
            t.set_fontweight("bold")
    fig_tox.tight_layout()

    fig_emp, ax = plt.subplots(figsize=(6, 4))
    _ejes_oscuros(fig_emp, ax, "Top 5 empresas con más registros")
    top = df["NOMBRE EMPRESA"].value_counts().head(5)[::-1]
    ax.barh([e[:30] for e in top.index], top.values, color=estilo.LIMA, height=0.55)
    ax.set_xlabel("Registros")
    fig_emp.tight_layout()

    fig_cla, ax = plt.subplots(figsize=(6, 4))
    _ejes_oscuros(fig_cla, ax, "Clase de producto")
    clases = df["CLASE DE PRODUCTO"].value_counts().head(8)[::-1]
    ax.barh(clases.index, clases.values, color=estilo.AZUL, height=0.55)
    fig_cla.tight_layout()
    plt.close("all")
    return fig_tox, fig_emp, fig_cla


def construir_pestanas_ica():
    """Create the ICA tabs inside the current gr.Blocks; returns nothing."""
    import gradio as gr

    import estilo

    df = cargar_base()
    cultivos = ["TODOS"] + lista_cultivos(df)
    clases = ["TODAS"] + sorted(c for c in df["CLASE DE PRODUCTO"].unique() if c)

    def filtrar(cultivo, clase):
        sel = df
        if cultivo != "TODOS":
            sel = sel[sel["CULTIVO"].str.contains(re.escape(cultivo), na=False)]
        if clase != "TODAS":
            sel = sel[sel["CLASE DE PRODUCTO"] == clase]
        resumen = estilo.kpis_html(indicadores(sel, len(df)))
        return (resumen, *_figuras(sel), sel[COLUMNAS_TABLA])

    def filtrar_aguacate(clase, texto):
        ingredientes = [t.strip() for t in (texto or "").split(",") if t.strip()] or None
        sel = insumos_aguacate(df, clase=clase, ingredientes=ingredientes)
        return (estilo.kpis_html([("Productos", str(len(sel)), "registrados para aguacate"),
                                  ("Empresas", str(sel["NOMBRE EMPRESA"].nunique()), "distintas")]),
                sel[COLUMNAS_TABLA])

    with gr.Tab("Dashboard ICA"):
        with gr.Column(elem_classes="hg-card"):
            gr.HTML(estilo.titulo("Dashboard analítico del ICA",
                                  "Registro nacional de plaguicidas químicos de uso agrícola"))
            with gr.Row():
                cultivo = gr.Dropdown(cultivos, value="AGUACATE" if "AGUACATE" in cultivos else "TODOS", label="Cultivo")
                clase = gr.Dropdown(clases, value="TODAS", label="Clase de producto")
        resumen = gr.HTML()
        with gr.Row(equal_height=True):
            with gr.Column(elem_classes="hg-card", min_width=220):
                g_tox = gr.Plot(show_label=False, elem_classes="hg-plot")
            with gr.Column(elem_classes="hg-card", min_width=220):
                g_emp = gr.Plot(show_label=False, elem_classes="hg-plot")
            with gr.Column(elem_classes="hg-card", min_width=220):
                g_cla = gr.Plot(show_label=False, elem_classes="hg-plot")
        with gr.Column(elem_classes="hg-card"):
            gr.HTML(estilo.titulo("Registros del filtro"))
            tabla = gr.Dataframe(wrap=True, show_label=False)
        salidas = [resumen, g_tox, g_emp, g_cla, tabla]
        cultivo.change(filtrar, [cultivo, clase], salidas)
        clase.change(filtrar, [cultivo, clase], salidas)

    with gr.Tab("Insumos para aguacate"):
        with gr.Column(elem_classes="hg-card"):
            gr.HTML(estilo.titulo("Insumos con registro ICA para aguacate",
                                  "Productos que incluyen aguacate entre sus cultivos autorizados. Antes de "
                                  "aplicar cualquier producto, consultá la etiqueta y a un ingeniero agrónomo."))
            with gr.Row():
                clase_a = gr.Dropdown(clases, value="FUNGICIDA", label="Clase de producto")
                texto_a = gr.Textbox(label="Ingrediente activo (opcional, separados por coma)", placeholder="COBRE, AZOXYSTROBIN")
        resumen_a = gr.HTML()
        with gr.Column(elem_classes="hg-card"):
            tabla_a = gr.Dataframe(wrap=True, show_label=False)
        clase_a.change(filtrar_aguacate, [clase_a, texto_a], [resumen_a, tabla_a])
        texto_a.submit(filtrar_aguacate, [clase_a, texto_a], [resumen_a, tabla_a])

    return [(filtrar, [cultivo, clase], salidas), (filtrar_aguacate, [clase_a, texto_a], [resumen_a, tabla_a])]
