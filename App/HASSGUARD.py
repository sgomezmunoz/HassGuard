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
import ica

TIPOS = {"Hoja": "hojas", "Fruto": "frutos"}


def tema_claro():
    return gr.themes.Default(primary_hue="green", neutral_hue="slate").set(
        body_background_fill="*neutral_100", block_background_fill="white",
        block_border_color="*neutral_300", block_label_background_fill="*primary_100",
        block_label_text_color="*primary_800")


def opciones_tema():
    """Gradio 4/5 recibe theme en Blocks; Gradio 6 lo recibe en launch()."""
    en_blocks = "theme" in inspect.signature(gr.Blocks.__init__).parameters
    return ({"theme": tema_claro()}, {}) if en_blocks else ({}, {"theme": tema_claro()})


def analizar(imagen, tipo, modelo):
    if imagen is None:
        raise gr.Error("Subí una foto de una hoja o de un fruto de aguacate.")
    tipo = TIPOS[tipo]
    if not detector.modelo_disponible(tipo):
        raise gr.Error(f"Falta el modelo modelos/cnn_{tipo}.keras: corré `python entrenar_cnn.py {tipo}`.")
    return agente.analizar(imagen, tipo, modelo or None)


def construir_pestana_diagnostico():
    with gr.Tab("Diagnóstico"):
        gr.Markdown(
            "## Diagnóstico por foto\n"
            "1. Elegí si la foto es de una **hoja** o de un **fruto** y subila (que ocupe casi toda la imagen).\n"
            "2. La **CNN** propone la enfermedad con su confianza.\n"
            "3. El **agente** busca el manejo en los documentos (AGROSAVIA, ICA…) y los **insumos con "
            "registro ICA** para aguacate que contienen los ingredientes recomendados.\n\n"
            "Necesita Ollama encendido (`ollama serve`) con `qwen2.5:1.5b` y `nomic-embed-text`."
        )
        with gr.Row():
            with gr.Column(scale=1):
                imagen = gr.Image(type="pil", label="Foto", height=320)
                tipo = gr.Radio(list(TIPOS), value="Hoja", label="¿Qué muestra la foto?")
                modelo = gr.Dropdown([conocimiento.MODELO_RAG], value=conocimiento.MODELO_RAG,
                                     label="Modelo de lenguaje (Ollama)", allow_custom_value=True)
                boton = gr.Button("Analizar", variant="primary")
            with gr.Column(scale=2):
                diagnostico = gr.Markdown()
                manejo = gr.Markdown()
        productos = gr.Dataframe(label="Insumos con registro ICA para aguacate", wrap=True)
        with gr.Accordion("Fuentes y verificación del arnés", open=False):
            fuentes = gr.Markdown()
        boton.click(conocimiento.con_errores(analizar), [imagen, tipo, modelo],
                    [diagnostico, manejo, fuentes, productos])


def crear_interfaz():
    kwargs_blocks, kwargs_launch = opciones_tema()
    with gr.Blocks(title="HassGuard", **kwargs_blocks) as interfaz:
        gr.Markdown("# 🥑 HassGuard\nDetección de enfermedades del aguacate Hass y recomendaciones de manejo.")
        with gr.Tabs():
            construir_pestana_diagnostico()
            conocimiento.construir_pestana_conocimiento()
            ica.construir_pestanas_ica()
    return interfaz, kwargs_launch


if __name__ == "__main__":
    interfaz, kwargs_launch = crear_interfaz()
    interfaz.launch(inbrowser=True, **kwargs_launch)
