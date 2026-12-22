import numpy as np
import pytest
from rasterio.transform import from_origin

from morloquio.vie import linee

GRIGLIA = from_origin(100, 300, 0.5, 0.5)


@pytest.fixture
def striscia():
    p = np.zeros((3, 240, 240), dtype="float32")
    p[1, 117:123, 20:220] = 0.9
    return p


def estrai(p):
    p[0] = 1 - p[1] - p[2]
    return linee(p, GRIGLIA, 0.6)


def test_una_striscia_diventa_una_linea(striscia):
    ((tipo, punti),) = estrai(striscia)
    assert tipo == "naturale"
    assert np.linalg.norm(np.diff(punti, axis=0), axis=1).sum() == pytest.approx(100, abs=4)
    assert np.allclose(punti[:, 1], 240, atol=1)


def test_un_incrocio_diventa_piu_linee(striscia):
    striscia[1, 20:220, 117:123] = 0.9
    vie = estrai(striscia)
    assert len(vie) == 4
    for _, p in vie:
        assert np.min(np.linalg.norm(p[[0, -1]] - [160, 240], axis=1)) <= 1


def test_i_pezzetti_spariscono(striscia):
    striscia[:, :, 40:] = 0
    assert estrai(striscia) == []


def test_un_buco_piccolo_si_chiude(striscia):
    striscia[:, :, 118:122] = 0
    assert len(estrai(striscia)) == 1


def test_il_tipo_e_quello_piu_probabile(striscia):
    striscia[2] = striscia[1] * 0.55
    striscia[1] *= 0.45
    assert estrai(striscia)[0][0] == "asfalto"


def test_niente_sopra_la_soglia(striscia):
    assert estrai(striscia * 0.5) == []


def test_isteresi_tiene_la_parte_debole_collegata(striscia):
    striscia[:, :, 50:] *= 0.5
    ((_, p),) = estrai(striscia)
    assert np.ptp(p[:, 0]) > 95


def test_un_anello_senza_estremi(striscia):
    striscia[1, 40:120, 20:26] = 0.9
    striscia[1, 40:120, 214:220] = 0.9
    striscia[1, 40:46, 20:220] = 0.9
    ((_, p),) = estrai(striscia)
    assert np.array_equal(p[0], p[-1]) and len(p) >= 5


def test_il_minimo_vale_per_la_componente(striscia):
    striscia[1, 98:120, 117:123] = 0.9
    assert len(estrai(striscia)) == 3
