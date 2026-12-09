import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import detector  # noqa: E402
import estilo  # noqa: E402
import ica  # noqa: E402


def _resultado(top, confiable=True, clase=None):
    clase = clase or top[0][0]
    return {"top": top, "clase": clase, "confianza": top[0][1], "confiable": confiable,
            "sana": clase in ("sana", "sano"),
            "ficha": detector.FICHAS.get(clase, {"nombre": clase, "agente": "?"})}


def test_gauge_muestra_porcentaje_redondeado_nombre_agente_y_aviso():
    r = _resultado([("antracnosis", 0.876), ("rona", 0.1), ("sano", 0.024)])
    html = detector.gauge_html(r)
    assert "88%" in html and "<svg" in html
    assert "Antracnosis" in html and "Colletotrichum gloeosporioides" in html
    assert "Sospecha visual" in html  # S7: nunca diagnóstico confirmado
    assert "Confianza menor" not in html


def test_gauge_avisa_confianza_baja():
    r = _resultado([("rona", 0.41), ("sano", 0.4), ("antracnosis", 0.19)], confiable=False)
    html = detector.gauge_html(r)
    assert "41%" in html
    assert "Confianza menor a 60%" in html
    assert "Sospecha visual" in html


def test_lanes_en_orden_con_porcentaje_y_escapadas():
    r = _resultado([("<b>x</b>", 0.7), ("rona", 0.2), ("sano", 0.1)])
    html = detector.lanes_html(r)
    assert "<b>x</b>" not in html and "&lt;b&gt;x&lt;/b&gt;" in html
    assert html.index("&lt;b&gt;") < html.index("Roña") < html.index("Fruto sano")
    assert "70%" in html and "20%" in html and "10%" in html
    assert "width:70.0%" in html


def test_tarjetas_html_devuelve_gauge_y_lanes():
    r = _resultado([("sano", 0.9), ("rona", 0.06), ("antracnosis", 0.04)])
    gauge, lanes = detector.tarjetas_html(r)
    assert gauge == detector.gauge_html(r) and lanes == detector.lanes_html(r)


def test_cargar_metricas_tolera_archivos_faltantes_o_rotos(tmp_path):
    (tmp_path / "cnn_frutos_metricas.json").write_text(json.dumps({"exactitud_prueba": 0.8389}), encoding="utf-8")
    (tmp_path / "cnn_hojas_metricas.json").write_text("{roto", encoding="utf-8")
    assert estilo.cargar_metricas(str(tmp_path)) == {"frutos": 0.8389, "hojas": None}
    assert estilo.cargar_metricas(str(tmp_path / "no_existe")) == {"frutos": None, "hojas": None}


def test_encabezado_muestra_metricas_o_guion():
    html = estilo.encabezado_html({"frutos": 0.8389, "hojas": None})
    assert "HassGuard" in html
    assert "84%" in html and "—" in html


def test_fuentes_stream_una_fila_por_documento_y_pagina_sin_repetir():
    detalle = ("#### roña\n✅ Distancia 0.40\n\n📄 Fuentes: guia<1>.pdf, página 3; otro.pdf, página 10\n\n"
               "**[guia<1>.pdf, página 3]** texto…\n\n**[otro.pdf, página 10]** más…")
    html = estilo.fuentes_html(detalle)
    assert html.count('class="hg-stream-row"') == 2
    assert "guia&lt;1&gt;.pdf" in html and "página 3" in html and "página 10" in html


def test_fuentes_stream_vacio_tiene_mensaje():
    assert "Sin fuentes" in estilo.fuentes_html("")


def test_indicadores_ica_se_calculan_del_filtro():
    df = pd.DataFrame({"APLICA AGUACATE": [True, True, True, True],
                       "CLASE DE PRODUCTO": ["FUNGICIDA", "INSECTICIDA", "FUNGICIDA BACTERICIDA", "HERBICIDA"],
                       "INGREDIENTE ACTIVO": ["COBRE", "X", "COBRE", "Y"],
                       "NOMBRE EMPRESA": ["A", "B", "A", "C"]})
    assert ica.indicadores(df, total=10) == [("Registros", "4", "de 10 para aguacate"),
                                              ("Ingredientes", "3", "activos distintos"),
                                              ("Fungicidas", "50%", "del filtro"), ("Empresas", "3", "distintas")]
    assert ica.indicadores(df.iloc[0:0], total=10)[2] == ("Fungicidas", "0%", "del filtro")


def test_tarjetas_de_imagen_sin_aguacate():
    import filtro_aguacate
    gauge, lanes = detector.tarjetas_html({"aguacate": False, "prob_aguacate": 0.02})
    assert "La imagen no contiene un aguacate" in gauge and "Roña" not in gauge
    assert lanes == estilo.vacio(filtro_aguacate.MENSAJE)
