import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import agente  # noqa: E402

ICA = pd.DataFrame({
    "NOMBRE DEL PRODUCTO": ["COBRE X", "NATIVO SC", "ABAMEC", "RIDOMIL"],
    "INGREDIENTE ACTIVO": ["OXICLORURO DE COBRE", "TRIFLOXYSTROBIN TEBUCONAZOLE", "ABAMECTINA", "METALAXYL M MANCOZEB"],
    "CLASE DE PRODUCTO": ["FUNGICIDA", "FUNGICIDA", "INSECTICIDA", "FUNGICIDA"],
    "APLICA AGUACATE": [True, True, True, True],
})


def test_ingredientes_mencionados_en_la_recomendacion():
    texto = "Aplicar Tebuconazole y Trifloxystrobin en rotación; también oxicloruro de cobre (2 g/l)."
    assert agente.ingredientes_mencionados(texto, ICA) == ["OXICLORURO DE COBRE", "TEBUCONAZOLE", "TRIFLOXYSTROBIN"]


def test_ingredientes_mencionados_vacio_si_no_hay_coincidencias():
    assert agente.ingredientes_mencionados("Podar y mejorar el drenaje.", ICA) == []


def test_productos_filtra_por_clase_para_enfermedades_de_hongos():
    texto = "Usar abamectina y oxicloruro de cobre."
    assert agente.productos_recomendados(texto, ICA)["NOMBRE DEL PRODUCTO"].tolist() == ["COBRE X", "ABAMEC"]
    assert agente.productos_recomendados(texto, ICA, clase="FUNGICIDA")["NOMBRE DEL PRODUCTO"].tolist() == ["COBRE X"]


def test_productos_ica_para_la_recomendacion():
    productos = agente.productos_recomendados("Usar tebuconazol o tebuconazole según etiqueta.", ICA)
    assert productos["NOMBRE DEL PRODUCTO"].tolist() == ["NATIVO SC"]


def _analizar_con(monkeypatch, clase, respuesta, aceptada):
    import conocimiento
    import detector
    import filtro_aguacate
    import ica
    monkeypatch.setattr(filtro_aguacate, "revisar", lambda imagen: {"aguacate": True, "prob_aguacate": 0.95})
    resultado = {"clase": clase, "sana": False, "confiable": True, "ficha": detector.FICHAS[clase]}
    monkeypatch.setattr(detector, "diagnosticar", lambda imagen, tipo: resultado)
    monkeypatch.setattr(detector, "resumen_markdown", lambda r: "diagnóstico")
    monkeypatch.setattr(ica, "cargar_base", lambda: ICA.assign(**{"NOMBRE EMPRESA": "X", "CAT TOXIC": "III"}))
    consultas = []
    monkeypatch.setattr(conocimiento, "consultar",
                        lambda pregunta, modelo=None: consultas.append(pregunta) or (respuesta, "detalle", aceptada))
    return agente.analizar(None, "hojas"), consultas


def test_boeremia_sin_literatura_muestra_la_nota_explicativa(monkeypatch):
    import conocimiento
    import detector
    (_, manejo, _, productos, _), _ = _analizar_con(monkeypatch, "boeremia", conocimiento.SIN_INFORMACION, False)
    nota = detector.FICHAS["boeremia"]["nota"]
    assert nota in manejo and "agrónomo" in nota and len(productos) == 0


def test_diaporthe_consulta_por_phomopsis_y_cladosporium_por_separado(monkeypatch):
    import detector
    (_, manejo, _, _, _), consultas = _analizar_con(monkeypatch, "diaporthe_cladosporium", "Pudrición peduncular.", True)
    assert len(consultas) == 2
    assert "Diaporthe (Phomopsis)" in consultas[0] and "Cladosporium" in consultas[1]
    assert detector.FICHAS["diaporthe_cladosporium"]["nota"] in manejo


def test_una_ficha_sin_nota_no_agrega_texto(monkeypatch):
    (_, manejo, _, _, _), _ = _analizar_con(monkeypatch, "rona", "Aplicar oxicloruro de cobre.", True)
    assert manejo.startswith("#### Manejo de roña")


def test_imagen_sin_aguacate_no_se_diagnostica_ni_busca_tratamiento(monkeypatch):
    import conocimiento
    import detector
    import filtro_aguacate
    import ica

    def no_llamar(*a, **k):
        raise AssertionError("no debe llamarse con una imagen sin aguacate")
    monkeypatch.setattr(filtro_aguacate, "revisar", lambda imagen: {"aguacate": False, "prob_aguacate": 0.02})
    monkeypatch.setattr(detector, "diagnosticar", no_llamar)
    monkeypatch.setattr(conocimiento, "consultar", no_llamar)
    monkeypatch.setattr(ica, "cargar_base", lambda: ICA.assign(**{"NOMBRE EMPRESA": "X", "CAT TOXIC": "III"}))
    diagnostico, manejo, fuentes, productos, resultado = agente.analizar(None, "frutos")
    assert resultado == {"aguacate": False, "prob_aguacate": 0.02}
    assert filtro_aguacate.MENSAJE in diagnostico and "La imagen no contiene un aguacate" in diagnostico
    assert manejo == filtro_aguacate.MENSAJE and fuentes == "" and len(productos) == 0
