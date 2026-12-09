"""Detector de enfermedades del aguacate a partir de una foto (CNN propias, ver entrenar_cnn.py).

Dos modelos:
  - hojas:  sana, pecosa (Pseudocercospora), boeremia, diaporthe_cladosporium, pecosa_y_alga
  - frutos: sano, rona (roña), antracnosis
El resultado es una sospecha visual con su confianza, no un diagnóstico confirmado: las
etiquetas de los datasets se asignaron a simple vista, sin análisis de laboratorio.
"""
import json
import os

import numpy as np

CARPETA = os.path.dirname(os.path.abspath(__file__))
MODELOS = os.path.join(CARPETA, "modelos")
TAMANO = 224
UMBRAL_CONFIANZA = 0.6

# Ficha por clase: nombre para mostrar, agente causal y la consulta que el agente hace a la
# base de conocimiento (términos que aparecen en los documentos AGROSAVIA/ICA).
FICHAS = {
    "sana": {"nombre": "Hoja sana", "agente": "—"},
    "sano": {"nombre": "Fruto sano", "agente": "—"},
    "pecosa": {"nombre": "Peca o mancha negra", "agente": "Pseudocercospora purpurea (hongo)",
               "consulta": "peca (Pseudocercospora)"},
    "pecosa_y_alga": {"nombre": "Peca + mancha de alga", "agente": "Pseudocercospora purpurea + Cephaleuros virescens (alga)",
                      "consulta": "mancha de alga (Cephaleuros virescens)", "consulta_extra": "peca (Pseudocercospora)"},
    # `nota`: aclaración que el agente muestra junto al manejo cuando la literatura es escasa.
    "boeremia": {"nombre": "Mancha foliar por Boeremia", "agente": "Boeremia sp. (hongo)",
                 "consulta": "Boeremia",
                 "nota": ("ℹ️ No se encontraron publicaciones técnicas sobre Boeremia en aguacate: la "
                          "etiqueta del dataset (Mendeley 10.17632/kb8gkdpggh) es una asociación visual "
                          "hecha por un agrónomo, sin aislamiento del hongo. Confirmá el diagnóstico en "
                          "laboratorio y consultá a un ingeniero agrónomo antes de aplicar productos.")},
    # Los documentos colombianos nombran a Diaporthe por su fase asexual, Phomopsis. Se
    # consulta aparte de Cladosporium porque el arnés exige que aparezcan todos los términos.
    "diaporthe_cladosporium": {"nombre": "Mancha foliar por Diaporthe / Cladosporium",
                               "agente": "Diaporthe sp. / Cladosporium sp. (hongos)",
                               "consulta": "Diaporthe (Phomopsis)", "consulta_extra": "Cladosporium",
                               "nota": ("ℹ️ Los documentos describen a Diaporthe (Phomopsis) como causa de "
                                        "la pudrición peduncular del fruto, no como mancha de hoja, y no "
                                        "recomiendan productos. La etiqueta del dataset es una asociación "
                                        "visual: consultá a un ingeniero agrónomo antes de aplicar productos.")},
    "rona": {"nombre": "Roña", "agente": "Sphaceloma perseae (hongo)", "consulta": "roña (Sphaceloma perseae)"},
    "antracnosis": {"nombre": "Antracnosis", "agente": "Colletotrichum gloeosporioides (hongo)",
                    "consulta": "antracnosis (Colletotrichum)"},
}

# Todas las enfermedades de los modelos son causadas por hongos o por un alga que se maneja
# con cobre: los insumos sugeridos se limitan a fungicidas.
for _ficha in FICHAS.values():
    if "consulta" in _ficha:
        _ficha["clase_producto"] = "FUNGICIDA"

_cache = {}


def interpretar(probabilidades, clases, umbral=UMBRAL_CONFIANZA):
    """Top-3 ordenado, clase ganadora y si la confianza alcanza el umbral."""
    orden = np.argsort(probabilidades)[::-1][:3]
    top = [(clases[i], float(probabilidades[i])) for i in orden]
    clase, confianza = top[0]
    return {"top": top, "clase": clase, "confianza": confianza,
            "confiable": confianza >= umbral, "sana": clase in ("sana", "sano")}


def modelo_disponible(tipo):
    return os.path.exists(os.path.join(MODELOS, f"cnn_{tipo}.keras"))


def cargar_modelo(tipo):
    if tipo not in _cache:
        import tensorflow as tf
        modelo = tf.keras.models.load_model(os.path.join(MODELOS, f"cnn_{tipo}.keras"))
        with open(os.path.join(MODELOS, f"cnn_{tipo}_clases.json"), encoding="utf-8") as f:
            _cache[tipo] = (modelo, json.load(f))
    return _cache[tipo]


def preprocesar(imagen):
    """Recorte cuadrado central y 224x224, como en el entrenamiento (la hoja o el fruto
    debe ocupar la mayor parte de la foto)."""
    from PIL import ImageOps
    imagen = ImageOps.exif_transpose(imagen).convert("RGB")
    lado = min(imagen.size)
    izq, arriba = (imagen.width - lado) // 2, (imagen.height - lado) // 2
    imagen = imagen.crop((izq, arriba, izq + lado, arriba + lado)).resize((TAMANO, TAMANO))
    return np.asarray(imagen, dtype="float32")[None]


def diagnosticar(imagen, tipo):
    """imagen: PIL.Image; tipo: 'hojas' o 'frutos'. Devuelve el dict de interpretar + ficha."""
    modelo, clases = cargar_modelo(tipo)
    probabilidades = modelo.predict(preprocesar(imagen), verbose=0)[0]
    resultado = interpretar(probabilidades, clases)
    resultado["ficha"] = FICHAS.get(resultado["clase"], {"nombre": resultado["clase"], "agente": "?"})
    return resultado


AVISO_SOSPECHA = ("Sospecha visual de un modelo entrenado con fotos etiquetadas a simple vista; "
                  "confirmala con un ingeniero agrónomo o un laboratorio de diagnóstico.")
AVISO_CONFIANZA = (f"⚠️ Confianza menor a {UMBRAL_CONFIANZA:.0%}: el modelo no está seguro. Tomá otra foto "
                   "más cerca, con buena luz y con la hoja o el fruto ocupando casi toda la imagen.")


def _nombre(clase):
    return FICHAS.get(clase, {"nombre": clase})["nombre"]


def gauge_html(resultado):
    """Tarjeta "Diagnóstico": anillo con la confianza, enfermedad, agente causal y avisos."""
    import estilo
    ficha = resultado["ficha"]
    if not resultado["confiable"]:
        color, etiqueta = estilo.AMBAR, "CONFIANZA BAJA"
    elif resultado["sana"]:
        color, etiqueta = estilo.LIMA, "SIN SÍNTOMAS"
    else:
        color, etiqueta = estilo.TEAL, "SOSPECHA"
    aviso = f'<div class="hg-warning">{estilo.esc(AVISO_CONFIANZA)}</div>' if not resultado["confiable"] else ""
    return (f'<div class="hg-diag">{estilo.anillo(resultado["confianza"], color)}'
            f'<div class="hg-diag-info"><div class="hg-diag-name">{estilo.esc(ficha["nombre"])}</div>'
            f'<div class="hg-diag-agent">Agente causal asociado: <i>{estilo.esc(ficha["agente"])}</i></div>'
            f'<span class="hg-tag" style="color:{color};background:{color}1f;border:1px solid {color}55">'
            f'{etiqueta} · confianza {resultado["confianza"]:.0%}</span></div></div>'
            f'{aviso}<div class="hg-disclaimer">{estilo.esc(AVISO_SOSPECHA)}</div>')


def lanes_html(resultado):
    """Tarjeta "Probabilidades": top-3 como carriles horizontales con el % a la derecha."""
    import estilo
    return estilo.carriles([(_nombre(c), p) for c, p in resultado["top"]])


def _sin_aguacate(resultado):
    """True si filtro_aguacate rechazó la imagen (el resultado no trae diagnóstico)."""
    return resultado.get("aguacate") is False


def tarjetas_html(resultado):
    """(gauge, lanes) para las tarjetas de la pestaña Diagnóstico."""
    if _sin_aguacate(resultado):
        import estilo
        import filtro_aguacate
        gauge = (f'<div class="hg-warning">{estilo.esc("⚠️ " + filtro_aguacate.MENSAJE)}</div>'
                 f'<div class="hg-disclaimer">Probabilidad de aguacate según CLIP: '
                 f'{resultado["prob_aguacate"]:.0%}.</div>')
        return gauge, estilo.vacio(filtro_aguacate.MENSAJE)
    return gauge_html(resultado), lanes_html(resultado)


def resumen_markdown(resultado):
    if _sin_aguacate(resultado):
        import filtro_aguacate
        return f"### ⚠️ {filtro_aguacate.MENSAJE}\nProbabilidad de aguacate según CLIP: {resultado['prob_aguacate']:.0%}."
    ficha = resultado["ficha"]
    lineas = [f"### {ficha['nombre']} — confianza {resultado['confianza']:.0%}",
              f"Agente causal asociado: *{ficha['agente']}*", "",
              "| Clase | Probabilidad |", "|---|---|"]
    lineas += [f"| {_nombre(c)} | {p:.1%} |" for c, p in resultado["top"]]
    if not resultado["confiable"]:
        lineas += ["", AVISO_CONFIANZA]
    lineas += ["", f"_{AVISO_SOSPECHA}_"]
    return "\n".join(lineas)
