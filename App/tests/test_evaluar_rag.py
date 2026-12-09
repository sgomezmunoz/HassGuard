import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import evaluar_rag as ev  # noqa: E402

CASO_TEMA = {"pregunta": "¿Cómo se maneja la peca?", "debe_responder": True, "claves": ("cobre", "poda")}
CASO_AJENO = {"pregunta": "¿Cómo se cultiva el café?", "debe_responder": False, "claves": ()}


def test_respuesta_aceptada_del_tema_es_correcta_y_cuenta_claves():
    r = ev.puntuar(CASO_TEMA, "Se aplica oxicloruro de Cobre cada mes.", True)
    assert r == {"correcto": True, "claves": 1, "claves_total": 2}


def test_rechazar_una_pregunta_del_tema_es_incorrecto():
    r = ev.puntuar(CASO_TEMA, ev.SIN_INFORMACION, False)
    assert r["correcto"] is False


def test_rechazar_una_pregunta_ajena_es_correcto_y_aceptarla_no():
    assert ev.puntuar(CASO_AJENO, ev.SIN_INFORMACION, False)["correcto"] is True
    assert ev.puntuar(CASO_AJENO, "El café se siembra a la sombra.", True)["correcto"] is False


def test_resumen_calcula_aciertos_y_tiempo_medio():
    filas = [{"modelo": "m", "correcto": True, "segundos": 2.0, "claves": 1, "claves_total": 2},
             {"modelo": "m", "correcto": False, "segundos": 4.0, "claves": 0, "claves_total": 0}]
    assert ev.resumen(filas) == {"m": {"aciertos": 1, "casos": 2, "segundos_medio": 3.0,
                                       "claves": 1, "claves_total": 2}}


def test_el_banco_tiene_preguntas_del_tema_y_ajenas():
    assert any(c["debe_responder"] for c in ev.CASOS)
    assert any(not c["debe_responder"] for c in ev.CASOS)
