import random

import pytest

from morloquio.esame import Tratto, confronta, confronta_a_occhio, estrai, strato

NOI, OSM = "morloquio", "osm"


def zona_finta(solo_noi, solo_loro, comuni, metri=100.0):
    """Tratti da 100 m con un nome, chi li mostra e se ci si passa davvero."""
    elenco, vero = [], {}
    for mappe, (quanti, giusti) in {
        frozenset({NOI}): solo_noi,
        frozenset({OSM}): solo_loro,
        frozenset({NOI, OSM}): comuni,
    }.items():
        for k in range(quanti):
            nome = f"{'+'.join(sorted(mappe))}-{k}"
            elenco.append(Tratto(nome, metri, mappe))
            vero[nome] = k < giusti
    return elenco, vero


def controlla(elenco, vero, scelti):
    return [
        Tratto(
            t.id,
            t.metri,
            t.mappe,
            ("percorribile" if vero[t.id] else "non_percorribile") if t.id in scelti else None,
        )
        for t in elenco
    ]


def test_controllando_tutto_il_conto_e_esatto():
    elenco, vero = zona_finta((200, 140), (80, 70), (260, 250))
    esito = confronta(controlla(elenco, vero, set(vero)), OSM)
    assert esito.noi.km == pytest.approx(39.0)
    assert esito.loro.km == pytest.approx(32.0)
    assert esito.differenza.km == pytest.approx(7.0)
    assert esito.differenza.minimo == pytest.approx(7.0) == esito.differenza.massimo
    assert esito.precisione == pytest.approx(390 / 460)
    assert esito.verdetto == "più chilometri, ma troppi sbagliati"


def test_vittoria_solo_con_precisione_alta():
    elenco, vero = zona_finta((200, 190), (80, 70), (260, 250))
    assert confronta(controlla(elenco, vero, set(vero)), OSM).verdetto == "vince"


def test_disegnare_linee_ovunque_non_fa_vincere():
    elenco, vero = zona_finta((5_000, 300), (10, 10), (260, 250))
    esito = confronta(controlla(elenco, vero, set(estrai(elenco, 150))), OSM)
    assert esito.differenza.km > 0 and esito.verdetto != "vince"


def test_sconfitta_e_incertezza():
    elenco, vero = zona_finta((20, 19), (200, 190), (100, 95))
    assert confronta(controlla(elenco, vero, set(vero)), OSM).verdetto == "perde"
    elenco, vero = zona_finta((60, 57), (60, 57), (100, 95))
    esito = confronta(controlla(elenco, vero, set(estrai(elenco, 45))), OSM)
    assert esito.verdetto == "non si sa ancora"


def test_strati_uguali_non_contano_nella_differenza():
    """Dove le due mappe dicono la stessa cosa la differenza è zero, senza incertezza."""
    elenco, vero = zona_finta((0, 0), (0, 0), (300, 200))
    esito = confronta(controlla(elenco, vero, set(estrai(elenco, 30))), OSM)
    assert (esito.differenza.km, esito.differenza.minimo, esito.differenza.massimo) == (0, 0, 0)


def test_un_disaccordo_raro_che_il_campione_non_ha_visto_resta_incerto():
    meta = "meta"
    elenco = [Tratto(f"a{k}", 100, frozenset({NOI, OSM, meta})) for k in range(290)]
    elenco += [Tratto(f"b{k}", 100, frozenset({NOI, OSM})) for k in range(10)]
    scelti = [t.id for t in elenco[:30]]
    esito = confronta(controlla(elenco, dict.fromkeys((t.id for t in elenco), True), scelti), meta)
    assert esito.differenza.km == 0 and esito.differenza.massimo > 1


def test_tutti_giusti_nel_campione_non_vuol_dire_certezza():
    elenco, vero = zona_finta((300, 300), (0, 0), (0, 0))
    esito = confronta(controlla(elenco, vero, set(estrai(elenco, 20))), OSM)
    assert esito.noi.km == pytest.approx(30) and esito.noi.minimo < 28


def test_nel_dubbio_il_punto_va_al_rivale():
    elenco = [
        *(Tratto(f"n{k}", 100, frozenset({NOI}), "non_raggiunto") for k in range(10)),
        *(Tratto(f"o{k}", 100, frozenset({OSM}), "non_raggiunto") for k in range(10)),
    ]
    esito = confronta(elenco, OSM)
    assert (esito.noi.km, esito.loro.km, esito.non_raggiunti) == (0, 1, 20)


def test_estrazione_riproducibile_e_cieca():
    elenco, _ = zona_finta((200, 0), (80, 0), (260, 0))
    scelti = estrai(elenco, 100)
    assert scelti == estrai(list(reversed(elenco)), 100) != estrai(elenco, 100, seme="altro")
    assert len(scelti) == len(set(scelti)) == 100
    per_strato = [sum(strato(t) == s for t in elenco if t.id in scelti) for s in ("noi", "loro")]
    assert min(per_strato) >= 15
    assert scelti != sorted(scelti)
    assert len(estrai(elenco, 10_000)) == len(elenco)


def test_servono_almeno_due_controlli_per_strato():
    elenco, vero = zona_finta((20, 10), (20, 10), (0, 0))
    with pytest.raises(ValueError, match="controlli"):
        confronta(controlla(elenco, vero, {"morloquio-1", "morloquio-2"}), OSM)


def test_intervallo_onesto():
    """Su 500 esami simulati, il valore vero deve cadere nell'intervallo circa 95 volte su 100."""
    caso = random.Random(4)
    dentro = 0
    for giro in range(500):
        elenco, vero = zona_finta((200, 140), (80, 70), (260, 250))
        scelti = set(estrai(elenco, 100, seme=str(caso.random())))
        d = confronta(controlla(elenco, vero, scelti), OSM).differenza
        dentro += d.minimo <= 7.0 <= d.massimo
        assert giro or d.massimo - d.minimo < 9
    assert 0.92 <= dentro / 500 <= 0.99


def test_mappe_chiuse_guardate_a_occhio():
    elenco, vero = zona_finta((200, 190), (0, 0), (0, 0))
    scelti = set(estrai(elenco, 60))
    controllati = controlla(elenco, vero, scelti)
    mostrati = {i: k % 2 == 0 for k, i in enumerate(sorted(scelti))}
    esito = confronta_a_occhio(controllati, mostrati, [0] * 50 + [250] * 10, riquadri=200)
    assert esito.differenza.km == pytest.approx(9.5 - 200 * 41.67 / 1000, abs=1.2)
    assert esito.differenza.minimo < esito.differenza.km < esito.differenza.massimo
    with pytest.raises(ValueError, match="manca"):
        confronta_a_occhio(controllati, {}, [0, 0], riquadri=200)
