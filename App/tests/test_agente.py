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
