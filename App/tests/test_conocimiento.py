import os
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import conocimiento as kb  # noqa: E402

TEXTO = ("La antracnosis del aguacate es causada por Colletotrichum gloeosporioides. "
         "Se maneja con podas de ramas secas y fungicidas a base de cobre durante la floración.")


class ChromaFalso:
    def __init__(self, distancia):
        self.distancia = distancia

    def similarity_search_with_score(self, consulta, k):
        doc = SimpleNamespace(page_content=TEXTO, metadata={"source": "/x/manual_ica.pdf", "page": 26})
        return [(doc, self.distancia)]


class LLMFalso:
    def __init__(self, respuesta):
        self.respuesta = respuesta
        self.llamadas = 0

    def invoke(self, prompt):
        self.llamadas += 1
        return SimpleNamespace(content=self.respuesta)


PREGUNTA = "¿Cómo se maneja la antracnosis del aguacate?"


def test_rechaza_pregunta_lejana_sin_llamar_al_modelo():
    llm = LLMFalso("cualquier cosa")
    respuesta, detalle, aceptada = kb.rag_con_arnes(PREGUNTA, llm, ChromaFalso(0.9))
    assert (respuesta, aceptada, llm.llamadas) == (kb.SIN_INFORMACION, False, 0)
    assert "Filtro 1" in detalle


def test_descarta_respuesta_sin_respaldo_en_documentos():
    llm = LLMFalso("Aplicar glifosato y nitrato de amonio cada semana en invernadero.")
    respuesta, detalle, aceptada = kb.rag_con_arnes(PREGUNTA, llm, ChromaFalso(0.2))
    assert "glifosato" not in respuesta  # the invented answer is never shown
    assert "Filtro 3" in detalle


def test_sin_fragmentos_del_tema_el_rechazo_del_filtro_3_es_sin_informacion():
    llm = LLMFalso("Aplicar glifosato y nitrato de amonio cada semana en invernadero.")
    respuesta, _, aceptada = kb.rag_con_arnes("¿Qué dosis se recomienda?", llm, ChromaFalso(0.2))
    assert (respuesta, aceptada) == (kb.SIN_INFORMACION, False)


def test_acepta_respuesta_respaldada_y_cita_documento_y_pagina():
    llm = LLMFalso("Con podas de ramas secas y fungicidas a base de cobre durante la floración.")
    respuesta, detalle, aceptada = kb.rag_con_arnes(PREGUNTA, llm, ChromaFalso(0.2))
    assert aceptada is True
    assert respuesta.startswith("Con podas")
    assert "manual_ica.pdf, página 27" in detalle


TEXTO_RONA = ("La roña del aguacate, causada por Sphaceloma perseae, se controla con aplicaciones "
              "de oxicloruro de cobre desde la floración hasta el cuajado del fruto.")


class ChromaConTexto(ChromaFalso):
    """Embeddings that miss the topic, but the collection does contain it (lexical fallback)."""

    def get(self, include=None):
        return {"documents": [TEXTO, TEXTO_RONA],
                "metadatas": [{"source": "manual_ica.pdf", "page": 26}, {"source": "tamayo.pdf", "page": 9}]}


def test_busqueda_lexica_recupera_el_tema_que_los_embeddings_no_traen():
    llm = LLMFalso("Con aplicaciones de oxicloruro de cobre desde la floración hasta el cuajado del fruto.")
    respuesta, detalle, aceptada = kb.rag_con_arnes("¿Cómo se maneja la roña del aguacate?", llm, ChromaConTexto(0.25))
    assert aceptada is True
    assert "tamayo.pdf, página 10" in detalle


def test_si_el_modelo_inventa_devuelve_extracto_textual_del_tema():
    llm = LLMFalso("Se recomienda regar con vinagre y sembrar girasoles alrededor del lote.")
    respuesta, detalle, aceptada = kb.rag_con_arnes("¿Cómo se maneja la roña del aguacate?", llm, ChromaConTexto(0.25))
    assert aceptada is True
    assert "oxicloruro de cobre" in respuesta
    assert "vinagre" not in respuesta
    assert "Extracto" in respuesta and "tamayo.pdf, página 10" in respuesta
    assert "Filtro 3" in detalle


def test_verbos_de_la_pregunta_no_son_terminos_distintivos():
    assert kb.terminos_distintivos("¿Cómo se previene la pudrición radical por Phytophthora?") == [
        "pudricion", "radical", "phytophthora"]


def test_pregunta_de_tratamiento_nombra_la_enfermedad():
    assert "antracnosis" in kb.pregunta_tratamiento("antracnosis").lower()


class ChromaVarios:
    """Devuelve primero fragmentos genéricos (más cercanos) y al final el de antracnosis."""
    def __init__(self):
        self.k_pedido = None

    def similarity_search_with_score(self, consulta, k):
        self.k_pedido = k
        genericos = [(SimpleNamespace(page_content=f"El aguacate Hass se siembra en ladera; lote {i}.",
                                      metadata={"source": "/x/general.pdf", "page": i}), 0.20 + i / 100)
                     for i in range(8)]
        antracnosis = SimpleNamespace(page_content=TEXTO, metadata={"source": "/x/manual_ica.pdf", "page": 26})
        return (genericos + [(antracnosis, 0.35)])[:k]


def test_rechaza_enfermedad_ausente_sin_llamar_al_modelo():
    llm = LLMFalso("Con podas de ramas secas y fungicidas a base de cobre durante la floración.")
    respuesta, _, aceptada = kb.rag_con_arnes("¿Cómo se controla la Boeremia del aguacate?", llm, ChromaFalso(0.2))
    assert (respuesta, aceptada, llm.llamadas) == (kb.SIN_INFORMACION, False, 0)


def test_filtro_2b_exige_cada_termino_distintivo_en_el_contexto():
    llm = LLMFalso("Con podas de ramas secas y fungicidas a base de cobre durante la floración.")
    pregunta = "¿Cómo se maneja la Boeremia del aguacate con fungicidas a base de cobre?"
    respuesta, detalle, aceptada = kb.rag_con_arnes(pregunta, llm, ChromaFalso(0.2))
    assert (respuesta, aceptada, llm.llamadas) == (kb.SIN_INFORMACION, False, 0)
    assert "Filtro 2b (términos distintivos)" in detalle
    assert "boeremia" in detalle.lower()


def test_reordena_candidatos_para_traer_el_fragmento_de_la_enfermedad():
    chroma = ChromaVarios()
    llm = LLMFalso("Con podas de ramas secas y fungicidas a base de cobre durante la floración.")
    respuesta, detalle, aceptada = kb.rag_con_arnes(PREGUNTA, llm, chroma)
    assert chroma.k_pedido == 12
    assert aceptada is True and llm.llamadas == 1
    assert "Distancia 0.20" in detalle  # el filtro 1 usa la mejor distancia sin reordenar
    assert detalle.index("manual_ica.pdf, página 27") < detalle.index("general.pdf")
