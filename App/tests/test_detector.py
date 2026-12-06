import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import detector  # noqa: E402

CLASES = ["antracnosis", "rona", "sano"]


def test_interpretar_ordena_top3_y_acepta_con_confianza_alta():
    r = detector.interpretar(np.array([0.1, 0.85, 0.05]), CLASES)
    assert [c for c, _ in r["top"]] == ["rona", "antracnosis", "sano"]
    assert r["clase"] == "rona"
    assert r["confiable"] is True
    assert r["sana"] is False


def test_interpretar_marca_baja_confianza():
    r = detector.interpretar(np.array([0.45, 0.40, 0.15]), CLASES, umbral=0.6)
    assert r["confiable"] is False


def test_interpretar_reconoce_clase_sana():
    r = detector.interpretar(np.array([0.02, 0.03, 0.95]), CLASES)
    assert r["sana"] is True


def test_toda_clase_de_los_modelos_tiene_ficha_con_consulta():
    for clase in ["sana", "pecosa", "boeremia", "diaporthe_cladosporium", "pecosa_y_alga", "sano", "rona", "antracnosis"]:
        ficha = detector.FICHAS[clase]
        assert ficha["nombre"]
        assert ("consulta" in ficha) or clase in ("sana", "sano")
