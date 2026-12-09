import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import filtro_aguacate  # noqa: E402


def _probs(aguacate, otras):
    """Reparte `aguacate` entre las etiquetas de aguacate y `otras` entre el resto."""
    n_si = sum(es for _, es in filtro_aguacate.ETIQUETAS)
    n_no = len(filtro_aguacate.ETIQUETAS) - n_si
    return [aguacate / n_si if es else otras / n_no for _, es in filtro_aguacate.ETIQUETAS]


def test_etiquetas_incluyen_hoja_fruto_y_rostro():
    textos = " ".join(t for t, _ in filtro_aguacate.ETIQUETAS)
    assert "avocado leaf" in textos and "avocado fruit" in textos and "face" in textos
    assert any(es for _, es in filtro_aguacate.ETIQUETAS) and not all(es for _, es in filtro_aguacate.ETIQUETAS)


def test_rostro_se_rechaza():
    r = filtro_aguacate.decidir(_probs(0.03, 0.97))
    assert r == {"aguacate": False, "prob_aguacate": pytest.approx(0.03)}


def test_aguacate_se_acepta():
    r = filtro_aguacate.decidir(_probs(0.9, 0.1))
    assert r == {"aguacate": True, "prob_aguacate": pytest.approx(0.9)}


def test_umbral_inclusivo():
    u = filtro_aguacate.UMBRAL
    assert filtro_aguacate.decidir(_probs(u, 1 - u))["aguacate"] is True
    assert filtro_aguacate.decidir(_probs(u - 0.01, 1 - u + 0.01))["aguacate"] is False


def test_largo_de_probabilidades_distinto_falla():
    with pytest.raises(ValueError):
        filtro_aguacate.decidir([1.0])


def test_sin_torch_deja_pasar_con_aviso(monkeypatch):
    import builtins
    real = builtins.__import__

    def falso(nombre, *a, **k):
        if nombre in ("torch", "transformers"):
            raise ImportError(nombre)
        return real(nombre, *a, **k)
    monkeypatch.setattr(builtins, "__import__", falso)
    monkeypatch.setattr(filtro_aguacate, "_cache", {})
    with pytest.warns(UserWarning, match="Filtro de aguacate desactivado"):
        assert filtro_aguacate.revisar(None) == {"aguacate": True, "prob_aguacate": None}


def test_resumen_de_rechazo_no_diagnostica():
    import detector
    md = detector.resumen_markdown({"aguacate": False, "prob_aguacate": 0.03})
    assert "La imagen no contiene un aguacate" in md and "confianza" not in md and "3%" in md
