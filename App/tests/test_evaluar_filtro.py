import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import evaluar_filtro  # noqa: E402


def test_resumir_cuenta_aceptadas_y_rechazadas_con_umbral_inclusivo():
    assert evaluar_filtro.resumir([0.9, 0.5, 0.2], True, 0.5) == (2, 3, 0.2, 0.9)
    assert evaluar_filtro.resumir([0.9, 0.5, 0.2], False, 0.5) == (1, 3, 0.2, 0.9)
    assert evaluar_filtro.resumir([], True, 0.5) == (0, 0, None, None)
