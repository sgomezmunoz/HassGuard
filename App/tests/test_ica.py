import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import ica  # noqa: E402


def test_normaliza_categoria_toxicologica():
    entradas = ["III", "lll", "iii", "ll", "II", "1A", "1a", "IA", "lb", "I B", "Ib", "IV", "I", "600 g/kg", None]
    esperado = ["III", "III", "III", "II", "II", "IA", "IA", "IA", "IB", "IB", "IB", "IV", "I", "SIN DATO", "SIN DATO"]
    assert [ica.normalizar_toxicidad(x) for x in entradas] == esperado


def test_normaliza_clase_de_producto():
    assert ica.normalizar_clase("FUNGICIDA AGRÍCOLA") == "FUNGICIDA"
    assert ica.normalizar_clase("fungicida agricola ") == "FUNGICIDA"
    assert ica.normalizar_clase("INSECTICIDA ACARICIDA") == "INSECTICIDA ACARICIDA"
    assert ica.normalizar_clase("INSECTICIDA – ACARICIDA") == "INSECTICIDA ACARICIDA"
    assert ica.normalizar_clase("FUNGICIDA E INSECTICIDA") == "FUNGICIDA INSECTICIDA"
    assert ica.normalizar_clase("HERBCIDA") == "HERBICIDA"
    assert ica.normalizar_clase("FUGICIDA") == "FUNGICIDA"
    assert ica.normalizar_clase("FUNGICIDAS") == "FUNGICIDA"
    assert ica.normalizar_clase("HERBICIDA PRE Y POST EMERGENTE") == "HERBICIDA"
    assert ica.normalizar_clase("REGULADOR DE CRECIEMIENTO") == "REGULADOR FISIOLOGICO"
    assert ica.normalizar_clase("SUSPENSION") == "SIN DATO"
    assert ica.normalizar_clase("") == "SIN DATO"


def test_limpiar_tabla_unifica_texto_y_detecta_aguacate():
    crudo = pd.DataFrame({
        "No REGISTRO": [1, 2],
        "NOMBRE DEL\nPRODUCTO": ["OXICLORURO DE COBRE\nAGROCIENCIAS", "X"],
        "NOMBRE EMPRESA": ["ROTAM\nCOLOMBIA  LTDA", "Y"],
        "INGREDIENTE ACTIVO": ["oxicloruro de cobre", "Z"],
        "CAT TOXIC": ["lll", "II"],
        "CLASE DE PRODUCTO": ["FUNGICIDA AGRICOLA", "HERBICIDA"],
        "CULTIVO": ["ROSA, Aguacate,PAPA", "ARROZ"],
    })
    limpio = ica.limpiar_tabla(crudo)
    assert limpio.loc[0, "NOMBRE DEL PRODUCTO"] == "OXICLORURO DE COBRE AGROCIENCIAS"
    assert limpio.loc[0, "NOMBRE EMPRESA"] == "ROTAM COLOMBIA LTDA"
    assert limpio.loc[0, "INGREDIENTE ACTIVO"] == "OXICLORURO DE COBRE"
    assert limpio.loc[0, "CAT TOXIC"] == "III"
    assert limpio.loc[0, "CLASE DE PRODUCTO"] == "FUNGICIDA"
    assert limpio["APLICA AGUACATE"].tolist() == [True, False]
    assert crudo.loc[0, "CAT TOXIC"] == "lll"  # the input is not modified


def test_insumos_aguacate_filtra_por_clase():
    df = pd.DataFrame({
        "NOMBRE DEL PRODUCTO": ["A", "B", "C"],
        "CLASE DE PRODUCTO": ["FUNGICIDA", "INSECTICIDA", "FUNGICIDA"],
        "APLICA AGUACATE": [True, True, False],
    })
    assert ica.insumos_aguacate(df, clase="FUNGICIDA")["NOMBRE DEL PRODUCTO"].tolist() == ["A"]
    assert ica.insumos_aguacate(df)["NOMBRE DEL PRODUCTO"].tolist() == ["A", "B"]


def test_dashboard_muestra_solo_registros_de_aguacate_y_filtra_clase_exacta():
    df = pd.DataFrame({
        "NOMBRE DEL PRODUCTO": ["A", "B", "C", "D"],
        "CLASE DE PRODUCTO": ["FUNGICIDA", "FUNGICIDA BACTERICIDA", "FUNGICIDA", "INSECTICIDA"],
        "APLICA AGUACATE": [True, True, False, True],
    })
    assert ica.datos_dashboard(df, "TODAS")["NOMBRE DEL PRODUCTO"].tolist() == ["A", "B", "D"]
    assert ica.datos_dashboard(df, "FUNGICIDA")["NOMBRE DEL PRODUCTO"].tolist() == ["A"]
    assert ica.clases_dashboard(df) == ["TODAS", "FUNGICIDA", "FUNGICIDA BACTERICIDA", "INSECTICIDA"]
