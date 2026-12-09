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


# ------------------------------------------------------------
# Indexado automático de los documentos originales al arrancar
# ------------------------------------------------------------
import subprocess  # noqa: E402
import threading  # noqa: E402

import pytest  # noqa: E402

import descargar_documentos  # noqa: E402

RAIZ_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


@pytest.fixture
def estado_limpio(monkeypatch):
    monkeypatch.setitem(kb._estado, "indexando", False)
    monkeypatch.setitem(kb._estado, "error_indexado", None)
    monkeypatch.setattr(kb, "leer_manifiesto", lambda: {})


def test_indexado_inicial_corre_en_segundo_plano_y_avisa_mientras_dura(monkeypatch, estado_limpio):
    liberar, empezo = threading.Event(), threading.Event()

    def indexar_lento(progreso=None):
        empezo.set()
        liberar.wait(5)

    monkeypatch.setattr(kb, "indexar_documentos", indexar_lento)
    hilo = kb.iniciar_indexado_inicial()
    assert empezo.wait(5) and hilo.is_alive() and hilo.daemon
    assert "Indexando los documentos en segundo plano" in kb.listar_documentos()
    liberar.set()
    hilo.join(5)
    assert not hilo.is_alive()
    assert kb.listar_documentos() == "Todavía no hay documentos indexados."


def test_indexado_inicial_sin_ollama_no_rompe_la_app_y_lo_informa(monkeypatch, estado_limpio):
    def sin_ollama(progreso=None):
        raise ConnectionError("Ollama no responde")

    monkeypatch.setattr(kb, "indexar_documentos", sin_ollama)
    hilo = kb.iniciar_indexado_inicial()
    hilo.join(5)
    texto = kb.listar_documentos()
    assert "No se pudieron indexar los documentos automáticamente" in texto
    assert "Ollama no responde" in texto
    assert "Indexar documentos" in texto
    assert not kb._estado["indexando"]


def _preparar_indice_falso(monkeypatch, tmp_path):
    carpeta = tmp_path / "documentos"
    carpeta.mkdir()
    monkeypatch.setattr(kb, "CARPETA_DOCUMENTOS", str(carpeta))
    monkeypatch.setattr(kb, "_abrir_indice", lambda: None)
    monkeypatch.setattr(kb, "_fragmentar", lambda ruta, nombre: ([1, 2], ["f1", "f2", "f3"]))
    monkeypatch.setattr(kb, "_indexar_pdf", lambda *a: None)
    manifiesto = {}
    monkeypatch.setattr(kb, "leer_manifiesto", lambda: dict(manifiesto))
    monkeypatch.setattr(kb, "_guardar_manifiesto", lambda m: manifiesto.update(m))
    monkeypatch.setitem(kb._estado, "indexando", False)
    monkeypatch.setitem(kb._estado, "error_indexado", None)
    return carpeta, manifiesto


def _espera_al_bloqueo(funcion):
    """Corre `funcion` con el bloqueo del índice tomado: debe esperar y terminar al soltarlo."""
    resultado = {}
    with kb._bloqueo_indice:
        hilo = threading.Thread(target=lambda: resultado.setdefault("salida", funcion()))
        hilo.start()
        hilo.join(0.3)
        assert hilo.is_alive(), "no esperó al bloqueo del índice"
    hilo.join(5)
    assert not hilo.is_alive()
    return resultado["salida"]


def test_indexar_documentos_espera_al_bloqueo_y_sigue_indexando_pendientes(monkeypatch, tmp_path):
    carpeta, manifiesto = _preparar_indice_falso(monkeypatch, tmp_path)
    (carpeta / "manual.pdf").write_bytes(b"%PDF-1.4 manual")
    salida = _espera_al_bloqueo(kb.indexar_documentos)
    assert "Indexados ahora: manual.pdf" in salida
    assert [d["nombre"] for d in manifiesto.values()] == ["manual.pdf"]


def test_agregar_pdf_espera_al_bloqueo_y_sigue_agregando(monkeypatch, tmp_path):
    carpeta, manifiesto = _preparar_indice_falso(monkeypatch, tmp_path)
    origen = tmp_path / "nuevo.pdf"
    origen.write_bytes(b"%PDF-1.4 nuevo")
    salida = _espera_al_bloqueo(lambda: kb.agregar_pdf(str(origen), "Guía de poscosecha",
                                                       progreso=lambda *a, **k: None))
    assert "**nuevo.pdf** agregado: 2 páginas → 3 fragmentos" in salida
    assert (carpeta / "nuevo.pdf").exists()
    assert [d["descripcion"] for d in manifiesto.values()] == ["Guía de poscosecha"]


def test_los_documentos_originales_no_los_ignora_git():
    rutas = [os.path.join("App", "documentos", n) for n in descargar_documentos.DOCUMENTOS]
    try:
        r = subprocess.run(["git", "check-ignore", *rutas], cwd=RAIZ_REPO, capture_output=True, text=True)
    except FileNotFoundError:
        pytest.skip("git no está instalado")
    assert r.stdout.strip() == "", f"ignorados por .gitignore: {r.stdout}"
    otro = subprocess.run(["git", "check-ignore", os.path.join("App", "documentos", "subido_por_usuario.pdf")],
                          cwd=RAIZ_REPO, capture_output=True, text=True)
    assert otro.stdout.strip(), "los PDF que sube el usuario deben seguir fuera del repo"


def test_reindexar_a_mano_borra_el_error_del_arranque(monkeypatch, tmp_path):
    carpeta, manifiesto = _preparar_indice_falso(monkeypatch, tmp_path)
    (carpeta / "manual.pdf").write_bytes(b"%PDF-1.4 manual")
    llamadas = []

    def indexar_pdf(*a):
        llamadas.append(1)
        if len(llamadas) == 1:
            raise ConnectionError("Ollama no responde")

    monkeypatch.setattr(kb, "_indexar_pdf", indexar_pdf)
    kb.iniciar_indexado_inicial().join(5)
    assert "No se pudieron indexar" in kb.listar_documentos()
    salida = kb.indexar_documentos()
    assert "Indexados ahora: manual.pdf" in salida
    assert "No se pudieron indexar" not in salida
    assert "No se pudieron indexar" not in kb.listar_documentos()


TEXTO_PHOMOPSIS = ("Phomopsis es el agente causal de la patología conocida como pudrición peduncular, "
                   "una pudrición suave de bordes definidos que inicia en el área del cuello del fruto.")


class ChromaPhomopsis:
    def similarity_search_with_score(self, consulta, k):
        return [(SimpleNamespace(page_content=TEXTO_PHOMOPSIS, metadata={"source": "gutierrez.pdf", "page": 6}), d)
                for d in (0.2, 0.25)]


def test_diaporthe_se_busca_tambien_por_su_sinonimo_phomopsis():
    llm = LLMFalso("Phomopsis causa la pudrición peduncular, una pudrición suave que inicia en el cuello del fruto.")
    respuesta, detalle, aceptada = kb.rag_con_arnes("¿Qué causa la Diaporthe en el fruto?", llm, ChromaPhomopsis())
    assert aceptada is True and llm.llamadas == 1
    assert "pudrición peduncular" in respuesta and "gutierrez.pdf, página 7" in detalle


def test_un_termino_sin_sinonimo_ausente_sigue_rechazado():
    llm = LLMFalso("No debería llamarse.")
    respuesta, detalle, aceptada = kb.rag_con_arnes("¿Qué causa la Boeremia en la hoja?", llm, ChromaPhomopsis())
    assert (respuesta, aceptada, llm.llamadas) == (kb.SIN_INFORMACION, False, 0)
    assert "Filtro 2b" in detalle and "«boeremia»" in detalle


def test_rechaza_preguntas_sobre_otro_cultivo_sin_llamar_al_modelo():
    for pregunta, cultivo in (("¿Cómo se controla la roya del café?", "cafe"),
                              ("¿Cómo se maneja el tizón tardío de la papa?", "papa")):
        llm = LLMFalso("Aplicar clorotalonil.")
        respuesta, detalle, aceptada = kb.rag_con_arnes(pregunta, llm, ChromaFalso(0.2))
        assert (respuesta, aceptada, llm.llamadas) == (kb.SIN_INFORMACION, False, 0)
        assert detalle.startswith("🛑 Filtro 0 (cultivo):") and f"«{cultivo}»" in detalle


def test_palabras_que_contienen_un_cultivo_no_se_rechazan():
    assert kb.cultivos_ajenos("¿Qué papel cumple el cobre en el aguacate Hass?") == []
    assert kb.cultivos_ajenos("¿Cómo se maneja la peca del aguacate?") == []
    # "flores" y "naranja" también describen al aguacate (floración, manchas color naranja)
    assert kb.cultivos_ajenos("¿Qué causa manchas de color naranja en las flores del aguacate?") == []
