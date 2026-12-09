"""Agente HassGuard: foto → enfermedad (CNN) → manejo según los documentos (RAG) → insumos ICA.

Es un agente con flujo fijo (no decide herramientas con el LLM: los modelos de 1-2 B
parámetros no llaman herramientas de forma fiable). Cada paso deja su evidencia visible:
  1. detector.diagnosticar: clase, confianza y top-3.
  2. conocimiento.consultar: recomendación de manejo con citas (o "no hay información").
  3. ica: productos con registro ICA para aguacate cuyos ingredientes activos aparecen
     en la recomendación.
"""
import re
import unicodedata

STEM = 7  # letras para comparar ingredientes: "tebuconazol" ≈ "TEBUCONAZOLE"
CONECTORES = {"DE", "Y", "DEL", "LA", "EL"}


def _norm(texto):
    texto = unicodedata.normalize("NFD", str(texto).upper())
    texto = "".join(c for c in texto if unicodedata.category(c) != "Mn")
    return re.sub(r"[^A-Z0-9]+", " ", texto).strip()


def _ingredientes_ica(df):
    """Nombres de ingrediente activo del registro, separando mezclas ("A + B", "A B")."""
    nombres = set()
    for valor in df["INGREDIENTE ACTIVO"].dropna():
        for parte in re.split(r"[+,;/]|\s-\s", str(valor)):
            parte = _norm(parte)
            palabras = parte.split()
            if not palabras:
                continue
            if CONECTORES & set(palabras):  # "OXICLORURO DE COBRE" es un solo ingrediente
                nombres.add(parte)
            else:  # "TRIFLOXYSTROBIN TEBUCONAZOLE" son dos
                nombres.update(p for p in palabras if len(p) >= 6)
    return nombres


def _aparece(nombre, palabras_texto, texto):
    if " " in nombre:
        return nombre in texto
    return any(p[:STEM] == nombre[:STEM] for p in palabras_texto if len(p) >= 6)


def ingredientes_mencionados(texto, df):
    """Ingredientes activos del registro ICA que menciona `texto`, en orden alfabético."""
    texto_n = _norm(texto)
    palabras = set(texto_n.split())
    return sorted(n for n in _ingredientes_ica(df) if _aparece(n, palabras, texto_n))


def productos_recomendados(texto, df, clase=None):
    """Filas del ICA autorizadas para aguacate con algún ingrediente mencionado en `texto`.
    `clase` (p. ej. "FUNGICIDA") descarta productos de otra clase que el modelo de lenguaje
    haya mezclado desde fragmentos sobre plagas."""
    aguacate = df[df["APLICA AGUACATE"]]
    if clase:
        aguacate = aguacate[aguacate["CLASE DE PRODUCTO"].str.contains(clase, na=False)]
    mencionados = ingredientes_mencionados(texto, aguacate)
    if not mencionados:
        return aguacate.iloc[0:0]

    def coincide(valor):
        valor_n = _norm(valor)
        palabras = set(valor_n.split())
        return any(_aparece(n, palabras, valor_n) for n in mencionados)
    return aguacate[aguacate["INGREDIENTE ACTIVO"].map(coincide)]


def analizar(imagen, tipo, modelo_llm=None):
    """Corre el flujo completo; devuelve (diagnóstico_md, manejo_md, fuentes_md, tabla_ica, resultado),
    donde `resultado` es el dict de detector.diagnosticar (para las tarjetas HTML de la interfaz)."""
    import conocimiento
    import detector
    import filtro_aguacate
    import ica

    columnas = ["NOMBRE DEL PRODUCTO", "NOMBRE EMPRESA", "INGREDIENTE ACTIVO", "CAT TOXIC", "CLASE DE PRODUCTO"]
    base = ica.cargar_base()
    vacia = base.iloc[0:0][columnas]
    filtro = filtro_aguacate.revisar(imagen)
    if not filtro["aguacate"]:
        return detector.resumen_markdown(filtro), filtro_aguacate.MENSAJE, "", vacia, filtro

    resultado = detector.diagnosticar(imagen, tipo)
    diagnostico = detector.resumen_markdown(resultado)
    if resultado["sana"]:
        return diagnostico, "La planta se ve sana: no se busca tratamiento.", "", vacia, resultado
    if not resultado["confiable"]:
        return diagnostico, "No se busca tratamiento porque la confianza del diagnóstico es baja.", "", vacia, resultado

    ficha = resultado["ficha"]
    consultas = [ficha["consulta"]] + ([ficha["consulta_extra"]] if "consulta_extra" in ficha else [])
    manejo, fuentes, texto_aceptado = [], [], []
    for consulta in consultas:
        respuesta, detalle, aceptada = conocimiento.consultar(conocimiento.pregunta_tratamiento(consulta), modelo_llm)
        manejo.append(f"#### Manejo de {consulta}\n{respuesta}")
        fuentes.append(f"#### {consulta}\n{detalle}")
        if aceptada:
            texto_aceptado.append(respuesta)
    productos = productos_recomendados(" ".join(texto_aceptado), base, ficha.get("clase_producto"))[columnas] if texto_aceptado else vacia
    if "nota" in ficha:
        manejo.append(ficha["nota"])
    nota = ("\n\n_Productos con registro ICA para aguacate que contienen los ingredientes activos "
            "mencionados. Leé la etiqueta y consultá a un ingeniero agrónomo antes de aplicar._") if len(productos) else ""
    return diagnostico, "\n\n".join(manejo) + nota, "\n\n".join(fuentes), productos, resultado
