import numpy as np
import pytest

from morloquio import zona
from morloquio.pagella import Voto, margine, somma, vota

R = zona.riquadro("C4-44")


def via(*xy, tipo="naturale"):
    return tipo, np.array([(R.ovest + x, R.sud + y) for x, y in xy], float)


VERA = via((20, 50), (220, 50), tipo="sentiero")


def test_linea_identica():
    v = vota([VERA], [via((20, 50), (220, 50))], R)
    assert v.completezza == v.correttezza == v.f1 == 1
    assert v.disegnati == pytest.approx(200, abs=1)


def test_tolleranza_di_cinque_metri():
    assert vota([VERA], [via((20, 54), (220, 54))], R).f1 == 1
    assert vota([VERA], [via((20, 57), (220, 57))], R).f1 == 0


def test_meta_strada():
    v = vota([VERA], [via((20, 50), (120, 50))], R)
    assert v.completezza == pytest.approx(0.525, abs=0.02) and v.correttezza == 1


def test_fuori_dal_riquadro_non_conta():
    v = vota([via((-100, 50), (100, 50), tipo="sterrata")], [via((-100, 50), (100, 50))], R)
    assert v.disegnati == pytest.approx(100, abs=1) and v.trovati == pytest.approx(100, abs=1)


def test_asfalto_e_incerto_non_spostano_il_voto():
    vere = [
        VERA,
        via((20, 150), (220, 150), tipo="incerto"),
        via((20, 200), (220, 200), tipo="asfalto"),
    ]
    v = vota(vere, [via((20, y), (220, y)) for y in (50, 150, 200)], R)
    assert v.f1 == 1 and v.trovati == pytest.approx(200, abs=1)


def test_un_inganno_segnato_come_via_e_un_errore():
    v = vota([via((20, 50), (220, 50), tipo="fosso")], [via((20, 50), (220, 50))], R)
    assert (v.disegnati, v.giusti, v.correttezza) == (0, 0, 0)


def test_riquadro_vuoto():
    assert vota([], [], R).f1 == 1
    assert vota([], [via((20, 50), (220, 50))], R).f1 == 0
    assert vota([VERA], [], R).f1 == 0


def test_margine_ricampiona_i_riquadri():
    voti = [Voto(100, 90, 100, 90)] * 5 + [Voto(100, 10, 100, 10)] * 5
    basso, alto = margine(voti)
    assert basso < somma(voti).f1 < alto and margine(voti) == (basso, alto)


def test_la_tolleranza_include_il_limite():
    assert vota([VERA], [via((20, 55), (220, 55))], R).f1 == 1
    assert vota([VERA], [via((20, 55), (220, 55))], R, 4).f1 == 0


def test_valgono_anche_due_disegni_ma_non_l_asfalto_trovato():
    assert vota([VERA], [VERA], R).f1 == 1
    assert vota([VERA], [via((20, 50), (220, 50), tipo="asfalto")], R).trovati == 0


def test_somma_in_metri():
    assert somma([Voto(10, 5, 5, 5), Voto(20, 10, 10, 10)]) == Voto(30, 15, 15, 15)


def test_asfalto_escluso_solo_entro_la_tolleranza():
    asfalto = via((20, 50), (220, 50), tipo="asfalto")
    assert vota([asfalto], [via((20, 55), (220, 55))], R).trovati == 0
    assert vota([asfalto], [via((20, 56), (220, 56))], R) == Voto(0, 0, 200, 0)


@pytest.mark.parametrize("tipo", ["asfalto", "incerto"])
def test_una_proposta_esclusa_non_ritrova_un_sentiero(tipo):
    vere = [VERA, via((20, 57), (220, 57), tipo=tipo)]
    assert vota(vere, [via((20, 54), (220, 54))], R) == Voto(200, 0, 0, 0)
