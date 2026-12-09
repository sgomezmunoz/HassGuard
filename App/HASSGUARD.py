"""HassGuard: agente local para enfermedades del aguacate Hass (proyecto final TAM).

Pestañas:
  - Diagnóstico: foto de hoja o fruto → CNN → manejo según documentos (RAG) → insumos ICA.
  - Base de conocimiento: preguntas libres sobre los documentos y carga de PDFs nuevos.
  - Dashboard ICA e Insumos para aguacate: analítica del registro de plaguicidas del ICA.

Uso (desde esta carpeta):  py -3.12 HASSGUARD.py   →  http://127.0.0.1:7860
"""
import inspect

import gradio as gr

import agente
import conocimiento
import detector
import estilo
import ica

TIPOS = {"Hoja": "hojas", "Fruto": "frutos"}


def opciones_tema():
    """Gradio 4/5 recibe theme, css y js en Blocks; Gradio 6 los recibe en launch()."""
    opciones = {"theme": estilo.tema(), "css": estilo.CSS, "js": estilo.JS}
    en_blocks = "theme" in inspect.signature(gr.Blocks.__init__).parameters
    return (opciones, {}) if en_blocks else ({}, opciones)


def opciones_pestanas():
    """Barra lateral: en Gradio 6 las pestañas que "no caben" se esconden en un menú; con
    overflow_behavior="wrap" se muestran todas (el CSS las apila en vertical)."""
    admite = "overflow_behavior" in inspect.signature(gr.Tabs.__init__).parameters
    return {"overflow_behavior": "wrap"} if admite else {}


def analizar(imagen, tipo, modelo):
    """Devuelve (gauge_html, lanes_html, manejo_md, fuentes_html, fuentes_md, tabla_ica)."""
    if imagen is None:
        raise gr.Error("Subí una foto de una hoja o de un fruto de aguacate.")
    tipo = TIPOS[tipo]
    if not detector.modelo_disponible(tipo):
        raise gr.Error(f"Falta el modelo modelos/cnn_{tipo}.keras: corré `python entrenar_cnn.py {tipo}`.")
    _, manejo, fuentes, productos, resultado = agente.analizar(imagen, tipo, modelo or None)
    gauge, lanes = detector.tarjetas_html(resultado)
    return gauge, lanes, manejo, estilo.fuentes_html(fuentes), fuentes, productos


def construir_pestana_diagnostico():
    with gr.Tab("Diagnóstico"):
        with gr.Row(equal_height=False):
            with gr.Column(scale=4, min_width=300, elem_classes="hg-card"):
                gr.HTML(estilo.titulo("Foto", "Hoja o fruto ocupando casi toda la imagen"))
                imagen = gr.Image(type="pil", show_label=False, height=280)
                tipo = gr.Radio(list(TIPOS), value="Hoja", label="¿Qué muestra la foto?")
                modelo = gr.Dropdown([conocimiento.MODELO_RAG], value=conocimiento.MODELO_RAG,
                                     label="Modelo de lenguaje (Ollama)", allow_custom_value=True)
                boton = gr.Button("Analizar", variant="primary")
            with gr.Column(scale=5, min_width=320):
                with gr.Column(elem_classes="hg-card"):
                    gr.HTML(estilo.titulo("Diagnóstico", "CNN propia con transfer learning"))
                    diagnostico = gr.HTML(estilo.vacio("Subí una foto y presioná Analizar."))
                with gr.Column(elem_classes="hg-card"):
                    gr.HTML(estilo.titulo("Probabilidades", "Las 3 clases más probables"))
                    probabilidades = gr.HTML(estilo.vacio("Sin resultados todavía."))
            with gr.Column(scale=4, min_width=280, elem_classes="hg-card"):
                gr.HTML(estilo.titulo("Fuentes", "Documentos y páginas citados por el arnés"))
                fuentes = gr.HTML(estilo.fuentes_html(""))
                with gr.Accordion("Detalle del arnés y fragmentos", open=False):
                    fuentes_md = gr.Markdown()
        with gr.Row(equal_height=False):
            with gr.Column(scale=5, elem_classes="hg-card"):
                gr.HTML(estilo.titulo("Manejo recomendado", "Según los documentos (AGROSAVIA, ICA…), vía RAG"))
                manejo = gr.Markdown("Necesita Ollama encendido (`ollama serve`) con `qwen2.5:1.5b` y "
                                     "`nomic-embed-text`.")
            with gr.Column(scale=7, elem_classes="hg-card"):
                gr.HTML(estilo.titulo("Insumos ICA", "Productos con registro ICA para aguacate con los "
                                                    "ingredientes recomendados"))
                productos = gr.Dataframe(show_label=False, wrap=True)
        boton.click(conocimiento.con_errores(analizar), [imagen, tipo, modelo],
                    [diagnostico, probabilidades, manejo, fuentes, fuentes_md, productos])


def crear_interfaz():
    kwargs_blocks, kwargs_launch = opciones_tema()
    with gr.Blocks(title="HassGuard", **kwargs_blocks) as interfaz:
        gr.HTML(estilo.encabezado_html(estilo.cargar_metricas()))
        with gr.Tabs(elem_id="hg-nav", **opciones_pestanas()):
            construir_pestana_diagnostico()
            conocimiento.construir_pestana_conocimiento()
            manejadores_ica = ica.construir_pestanas_ica()
        for funcion, entradas, salidas in manejadores_ica:  # el dashboard se llena al abrir la app
            interfaz.load(funcion, entradas, salidas)
    return interfaz, kwargs_launch


if __name__ == "__main__":
    interfaz, kwargs_launch = crear_interfaz()
    conocimiento.iniciar_indexado_inicial()  # los 8 documentos originales, sin apretar el botón
    interfaz.launch(inbrowser=True, **kwargs_launch)
