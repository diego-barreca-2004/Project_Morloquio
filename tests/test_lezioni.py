import http.client
import json
import threading
import uuid

import pytest

from morloquio import tessere, zona
from morloquio.lezioni import FILE, Tavolo
from morloquio.quaderno import Quaderno

ORDINE = ("C4-43", "C4-44")


@pytest.fixture
def tavolo(tmp_path):
    with Tavolo(0, Quaderno(tmp_path / "q.sqlite3"), ORDINE) as server:
        threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True).start()
        yield server
        server.shutdown()


def chiama(tavolo, percorso, dati=None, **testate):
    casa = f"127.0.0.1:{tavolo.server_port}"
    collegamento = http.client.HTTPConnection(casa, timeout=10)
    base = {"Host": casa}
    if dati is not None:
        base |= {"Origin": f"http://{casa}", "Content-Type": "application/json"}
    corpo = dati if isinstance(dati, bytes | None) else json.dumps(dati).encode()
    collegamento.request("POST" if dati is not None else "GET", percorso, corpo, base | testate)
    risposta = collegamento.getresponse()
    contenuto = risposta.read()
    collegamento.close()
    if risposta.headers.get_content_type() in ("application/json", "application/geo+json"):
        contenuto = json.loads(contenuto)
    return risposta.status, contenuto


def tratto(nome="C4-43", **cambi):
    r = zona.riquadro(nome)
    punti = zona.in_gradi([(r.ovest + 20, r.sud + 20), (r.ovest + 90, r.sud + 60)])
    return {
        "id": uuid.uuid4().hex,
        "tipo": "sterrata",
        "fonte": "visto",
        "quando": "",
        "percorribile": "non_so",
        "nota": "",
        "punti": [list(p) for p in punti],
    } | cambi


def test_pagine_e_zona(tavolo):
    for percorso in FILE:
        assert chiama(tavolo, percorso)[0] == 200
    stato, z = chiama(tavolo, "/zona")
    assert stato == 200 and {b["id"] for b in z["esame"]} == zona.esame()
    assert [r["id"] for r in z["riquadri"]] == [r.id for r in zona.lezioni()]


def test_giro_completo(tavolo):
    d = tratto()
    stato, dopo = chiama(tavolo, "/tratto", d)
    assert stato == 200 and [t["id"] for t in dopo["tratti"]] == [d["id"]]
    assert chiama(tavolo, "/lezioni.geojson")[1]["features"][0]["id"] == d["id"]
    assert chiama(tavolo, "/tratto/ritira", {"id": d["id"]})[1]["tratti"] == []


def test_il_sorteggio_lo_decide_il_programma(tavolo):
    assert chiama(tavolo, "/stato")[1]["prossimo"] == "C4-43"
    chiama(tavolo, "/riquadro", {"id": "C4-44", "completo": True})
    _, dopo = chiama(tavolo, "/riquadro", {"id": "C4-43", "completo": True})
    assert dopo["completi"] == {"C4-44": "scelto", "C4-43": "sorteggiato"}
    assert dopo["prossimo"] is None


def test_ripetere_e_finito_non_cambia_come_e_stato_scelto(tavolo):
    """Se la risposta si perde per strada chi disegna ripreme: il riquadro resta sorteggiato."""
    for _ in range(2):
        _, dopo = chiama(tavolo, "/riquadro", {"id": "C4-43", "completo": True})
    assert dopo["completi"] == {"C4-43": "sorteggiato"}


def test_la_zona_dice_dove_sono_le_viste(tavolo):
    z = chiama(tavolo, "/zona")[1]
    assert z["viste"] == {"foto": "/foto/{z}/{x}/{y}", "rilievo": "/rilievo/{z}/{x}/{y}"}
    (sud, ovest), (nord, est) = z["limiti"]
    angoli = [p for r in z["riquadri"] for p in r["bordo"]]
    assert all(sud <= lat <= nord and ovest <= lon <= est for lat, lon in angoli)


def test_traccia_gpx_solo_propria(tavolo):
    gpx = (
        '<gpx xmlns="http://www.topografix.com/GPX/1/1"><trk><trkseg>'
        '<trkpt lat="38.07" lon="15.67"/><trkpt lat="38.071" lon="15.671"/></trkseg></trk></gpx>'
    )
    d = {"nome": "giro.gpx", "contenuto": gpx}
    assert chiama(tavolo, "/traccia", d)[0] == 400
    stato, dopo = chiama(tavolo, "/traccia", d | {"mia": True})
    assert stato == 200 and dopo["tracce"][0]["nome"] == "giro.gpx"
    assert "tracce" not in chiama(tavolo, "/lezioni.geojson")[1]
    assert chiama(tavolo, "/traccia/togli", {"id": dopo["tracce"][0]["id"]})[1]["tracce"] == []


@pytest.mark.parametrize(
    ("percorso", "dati", "atteso"),
    [
        ("/tratto", b"{", 400),
        ("/tratto", b"\xff", 400),
        ("/tratto", b"[" * 100_000, 400),
        ("/tratto", [], 400),
        ("/tratto", {}, 400),
        ("/tratto", tratto(tipo=["sentiero"]), 400),
        ("/riquadro", {}, 400),
        ("/riquadro", {"id": 7, "completo": True}, 400),
        ("/riquadro", {"id": ["C4-43"], "completo": True}, 400),
        ("/riquadro", {"id": "C5-1", "completo": True}, 400),
        ("/traccia", {"nome": "a", "contenuto": "ciao", "mia": True}, 400),
        ("/traccia/togli", {"id": [1]}, 400),
        ("/boh", {}, 404),
    ],
)
def test_richieste_sbagliate(tavolo, percorso, dati, atteso):
    stato, corpo = chiama(tavolo, percorso, dati)
    assert stato == atteso and corpo["errore"]
    assert chiama(tavolo, "/stato")[1]["tratti"] == []


def test_altri_siti_non_possono_leggere_ne_scrivere(tavolo):
    assert chiama(tavolo, "/stato", Host="esempio.it")[0] == 403
    assert chiama(tavolo, "/tratto", tratto(), Origin="http://esempio.it")[0] == 403
    assert chiama(tavolo, "/tratto", tratto(), **{"Content-Type": "text/plain"})[0] == 403
    assert chiama(tavolo, "/tratto", b"", **{"Content-Length": "99999999"})[0] == 413


@pytest.mark.parametrize(
    "percorso", ["/foto/17/1", "/foto/17/1/../2", "/foto/a/1/2", "/rilievo/-1/2/3", "/../README.md"]
)
def test_indirizzi_inventati(tavolo, percorso):
    assert chiama(tavolo, percorso)[0] == 404


def test_foto_fuori_zona_e_geoportale_fermo(tavolo, monkeypatch):
    assert chiama(tavolo, "/foto/17/0/0") == (200, tessere.VUOTA)

    def fermo(*_):
        raise tessere.FotoNonDisponibile("spento")

    monkeypatch.setattr(tessere, "foto", fermo)
    assert chiama(tavolo, "/foto/17/71244/50523")[0] == 502


def test_confermare_le_proposte_chiude_il_riquadro(tavolo):
    linee = [{c: tratto()[c] for c in ("tipo", "punti")}]
    stato, dopo = chiama(tavolo, "/proposte", {"riquadro": "C4-43", "linee": linee})
    ((p,),) = (dopo["proposte"],)
    assert stato == 200 and (p["riquadro"], p["tipo"], dopo["completi"]) == (
        "C4-43",
        "sterrata",
        {},
    )
    chi = {"riquadro": "C4-43", "tipi": {p["id"]: "sentiero"}}
    for _ in range(2):
        stato, dopo = chiama(tavolo, "/proposte/conferma", chi)
        assert stato == 200 and dopo["proposte"] == []
        assert dopo["completi"] == {"C4-43": "sorteggiato"}
        assert [t["tipo"] for t in dopo["tratti"]] == ["sentiero"]


def test_una_conferma_sbagliata_non_chiude_il_riquadro(tavolo):
    for chi in ({"riquadro": "C4-43", "tipi": {}}, {"riquadro": "C4-43"}, {}):
        assert chiama(tavolo, "/proposte/conferma", chi)[0] == 400
    assert chiama(tavolo, "/stato")[1]["completi"] == {}


def test_durante_il_ripasso_lo_stato_nasconde_i_vecchi_disegni(tavolo, monkeypatch):
    q, vecchio = tavolo.quaderno, tratto()
    q.salva(vecchio)
    q.proponi("C4-44", [tratto("C4-44")])
    q.aggiungi_traccia("giro", "", [vecchio["punti"]])
    inizio = {"modo": "ripasso", "id": "C4-43", "completo": False}
    with monkeypatch.context() as m:
        m.setattr("morloquio.quaderno.adesso", lambda: "2020-01-01T00:00:00+00:00")
        q.completa("C4-43", True, "sorteggiato")
        assert chiama(tavolo, "/stato")[1]["da_ripassare"] is None
        assert chiama(tavolo, "/riquadro", inizio)[0] == 400
    assert chiama(tavolo, "/stato")[1]["da_ripassare"] == "C4-43"
    assert chiama(tavolo, "/riquadro", inizio | {"id": "C4-44"})[0] == 400
    for stato in (
        chiama(tavolo, "/riquadro", inizio)[1],
        chiama(tavolo, "/riquadro", inizio)[1],
        chiama(tavolo, "/stato")[1],
    ):
        assert stato["ripasso"] == "C4-43"
        assert stato["tratti"] == stato["tracce"] == stato["proposte"] == []
    assert chiama(tavolo, "/lezioni.geojson")[0] == 409
    secondo = tratto(giro=2, riquadro="C4-43")
    for percorso, dati in (
        ("/tratto", tratto()),
        ("/tratto", secondo | {"riquadro": "C4-44"}),
        ("/tratto", tratto("C4-44", giro=2, riquadro="C4-43")),
        ("/tratto/ritira", {"id": vecchio["id"], "giro": 2, "riquadro": "C4-43"}),
        ("/riquadro", {"id": "C4-43", "completo": False}),
        ("/riquadro", inizio | {"id": "C4-44", "completo": True}),
        ("/proposte", {"riquadro": "C4-44", "linee": [tratto("C4-44")]}),
        ("/traccia/togli", {"id": 1}),
    ):
        assert chiama(tavolo, percorso, dati)[0] == 400, percorso
    chiama(tavolo, "/tratto", secondo)
    stato = chiama(tavolo, "/stato")[1]
    assert [t["id"] for t in stato["tratti"]] == [secondo["id"]]
    assert chiama(tavolo, "/tratto/ritira", secondo)[1]["tratti"] == []
    for _ in range(2):
        codice, stato = chiama(tavolo, "/riquadro", inizio | {"completo": True})
        assert codice == 200 and stato["ripasso"] is None
        assert stato["completi"] == {"C4-43": "sorteggiato"}
        assert [t["id"] for t in stato["tratti"]] == [vecchio["id"]]
        assert len(stato["proposte"]) == len(stato["tracce"]) == 1
    assert chiama(tavolo, "/tratto", secondo)[0] == 400
    assert q.ripassi()["C4-43"][1] == []
