import gzip
import http.client
import json
import sqlite3
import threading
import time
from http.server import ThreadingHTTPServer

import pytest
from test_quaderno import tratto

from morloquio.nuvola import BISCOTTO, SCADENZA, Nuvola, SportelloDelSito
from morloquio.quaderno import Quaderno, Rifiuto

CHIAVE = "una-chiave-lunga-e-segreta"


class Cassetto:
    """L'archivio di Vercel in un dizionario: una versione scritta non si sovrascrive."""

    def __init__(self):
        self.versioni, self.elenchi, self.rompi = {}, 0, None

    def numeri(self):
        self.elenchi += 1
        return list(self.versioni)

    def esiste(self, numero):
        return numero in self.versioni

    def leggi(self, numero):
        return self.versioni[numero]

    def scrivi(self, numero, contenuto):
        if self.rompi:
            guasto, self.rompi = self.rompi, None
            guasto(numero, contenuto)
        if numero in self.versioni:
            return False
        self.versioni[numero] = contenuto
        return True


def nomi(nuvola):
    return {t["id"] for t in nuvola.leggi(Quaderno.tratti)}


def test_ogni_salvataggio_e_una_versione_nuova():
    cassetto = Cassetto()
    nuvola, a, b = Nuvola(cassetto), tratto(), tratto()
    assert nomi(nuvola) == set() and cassetto.versioni == {}
    nuvola.cambia(lambda q: q.salva(a))
    nuvola.cambia(lambda q: q.salva(b))
    assert sorted(cassetto.versioni) == [1, 2] and nomi(nuvola) == {a["id"], b["id"]}


def test_due_telefoni_insieme_non_si_cancellano():
    cassetto = Cassetto()
    uno, due, a, b, c = Nuvola(cassetto), Nuvola(cassetto), tratto(), tratto(), tratto()
    uno.cambia(lambda q: q.salva(a))
    due.leggi(Quaderno.tratti)
    uno.cambia(lambda q: q.salva(b))
    due.cambia(lambda q: q.salva(c))
    assert nomi(uno) == nomi(due) == {a["id"], b["id"], c["id"]}


def test_chi_riparte_da_zero_trova_l_ultima_versione():
    cassetto, a = Cassetto(), tratto()
    prima = Nuvola(cassetto)
    prima.cambia(lambda q: q.salva(a))
    prima.cambia(lambda q: q.completa("C4-37", True, "scelto"))
    dopo = Nuvola(cassetto)
    assert nomi(dopo) == {a["id"]} and dopo.leggi(Quaderno.completi) == {"C4-37": "scelto"}
    dopo.leggi(Quaderno.tratti)
    assert cassetto.elenchi == 2, "l'elenco costa: si chiede una volta sola per avvio"


def test_chi_e_rimasto_fermo_a_lungo_riparte_dall_elenco(monkeypatch):
    """Le versioni vecchie si buttano: ripartire da una di quelle coprirebbe i disegni nuovi."""
    cassetto, a, b, c = Cassetto(), tratto(), tratto(), tratto()
    ferma, attiva = Nuvola(cassetto), Nuvola(cassetto)
    ferma.cambia(lambda q: q.salva(a))
    attiva.cambia(lambda q: q.salva(b))
    attiva.cambia(lambda q: q.completa("C4-37", True, "scelto"))
    del cassetto.versioni[1], cassetto.versioni[2]
    dopo = time.time() + SCADENZA + 1
    monkeypatch.setattr(time, "time", lambda: dopo)
    ferma.cambia(lambda q: q.salva(c))
    assert sorted(cassetto.versioni) == [3, 4]
    assert nomi(Nuvola(cassetto)) == {a["id"], b["id"], c["id"]}


def test_un_rifiuto_o_una_ripetizione_non_scrivono():
    cassetto, a = Cassetto(), tratto()
    nuvola = Nuvola(cassetto)
    nuvola.cambia(lambda q: q.salva(a))
    nuvola.cambia(lambda q: q.salva(a))
    with pytest.raises(Rifiuto):
        nuvola.cambia(lambda q: q.salva(tratto(tipo="autostrada")))
    assert sorted(cassetto.versioni) == [1]


def test_scritto_ma_senza_conferma():
    """L'archivio ha salvato e poi la risposta si è persa: riprovare non raddoppia."""
    cassetto, a = Cassetto(), tratto()

    def salva_e_cadi(numero, contenuto):
        cassetto.versioni[numero] = contenuto
        raise TimeoutError

    cassetto.rompi = salva_e_cadi
    nuvola = Nuvola(cassetto)
    with pytest.raises(TimeoutError):
        nuvola.cambia(lambda q: q.salva(a))
    nuvola.cambia(lambda q: q.salva(a))
    assert sorted(cassetto.versioni) == [1] and nomi(nuvola) == {a["id"]}


@pytest.fixture
def sito():
    class Prova(SportelloDelSito):
        nuvola, chiave, ordine = Nuvola(Cassetto()), CHIAVE, ("C4-43", "C4-44")

        def origine(self):
            return "https://sito.example"

    with ThreadingHTTPServer(("127.0.0.1", 0), Prova) as server:
        threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True).start()
        yield server
        server.shutdown()


def chiama(sito, percorso, dati=None, **testate):
    collegamento = http.client.HTTPConnection("127.0.0.1", sito.server_port, timeout=10)
    base = {"Cookie": f"{BISCOTTO}={CHIAVE}"}
    if dati is not None:
        base |= {"Origin": "https://sito.example", "Content-Type": "application/json"}
    testate = {k: v for k, v in (base | testate).items() if v is not None}
    corpo = None if dati is None else json.dumps(dati).encode()
    collegamento.request("POST" if dati is not None else "GET", percorso, corpo, testate)
    risposta = collegamento.getresponse()
    contenuto = risposta.read()
    collegamento.close()
    if "json" in risposta.headers.get_content_type():
        contenuto = json.loads(contenuto)
    return risposta.status, contenuto, risposta.headers


@pytest.mark.parametrize("biscotto", [None, "", f"{BISCOTTO}=", f"{BISCOTTO}=altra", "à=è", ";;="])
def test_senza_chiave_non_si_legge_ne_si_scrive(sito, biscotto):
    cassetto = sito.RequestHandlerClass.nuvola.archivio
    for percorso, dati in [
        ("/stato", None),
        ("/lezioni.geojson", None),
        ("/quaderno.gz", None),
        ("/entra", None),
        ("/boh", None),
        ("/tratto", tratto()),
    ]:
        stato, corpo, testate = chiama(sito, percorso, dati, Cookie=biscotto)
        assert stato == 401 and "link personale" in corpo["errore"], percorso
        assert "Set-Cookie" not in testate
    assert cassetto.elenchi == 0 and cassetto.versioni == {}


def test_si_entra_con_il_link_e_poi_basta_il_biscotto(sito):
    stato, _, testate = chiama(sito, "/entra", Cookie=None, Authorization=f"Bearer {CHIAVE}")
    biscotto = testate["Set-Cookie"]
    assert stato == 200
    for parte in ("__Host-", "HttpOnly", "Secure", "SameSite=Strict", "Path=/"):
        assert parte in biscotto
    assert chiama(sito, "/stato", Cookie=biscotto.split(";")[0])[0] == 200
    assert chiama(sito, "/entra", Cookie=None, Authorization="Bearer altra")[0] == 401


def test_giro_completo_sul_sito(sito, tmp_path):
    d = tratto()
    assert chiama(sito, "/stato")[1]["prossimo"] == "C4-43"
    stato, dopo, _ = chiama(sito, "/tratto", d)
    assert stato == 200 and [t["id"] for t in dopo["tratti"]] == [d["id"]]
    assert chiama(sito, "/riquadro", {"id": "C4-43", "completo": True})[1]["prossimo"] == "C4-44"
    assert chiama(sito, "/tratto", d, Origin="https://altro.example")[0] == 403
    assert chiama(sito, "/tratto", tratto(tipo="boh"))[0] == 400
    assert chiama(sito, "/boh")[0] == 404
    copia = tmp_path / "copia.sqlite3"
    copia.write_bytes(gzip.decompress(chiama(sito, "/quaderno.gz")[1]))
    assert Quaderno(copia).completi() == {"C4-43": "sorteggiato"}
    with sqlite3.connect(copia) as db:
        assert db.execute("PRAGMA integrity_check").fetchone() == ("ok",)


def test_archivio_fermo(sito):
    def cadi(*_):
        raise ConnectionError("spento")

    sito.RequestHandlerClass.nuvola.archivio.rompi = cadi
    d = tratto()
    stato, corpo, _ = chiama(sito, "/tratto", d)
    assert stato == 503 and "resta qui" in corpo["errore"]
    assert chiama(sito, "/tratto", d)[0] == 200


def test_quaderno_troppo_grande_per_il_sito(sito, monkeypatch):
    """Oltre il limite di Vercel la pagina non si aprirebbe più: meglio fermarsi prima."""
    chiama(sito, "/tratto", tratto())
    monkeypatch.setattr(sito.RequestHandlerClass, "massimo", 600)
    stato, corpo, _ = chiama(sito, "/tratto", tratto(nota="x" * 100))
    assert stato == 400 and "traccia" in corpo["errore"]
    assert len(chiama(sito, "/stato")[1]["tratti"]) == 1


def test_una_richiesta_ripetuta_non_rivela_il_primo_giro(sito, monkeypatch):
    nuvola = sito.RequestHandlerClass.nuvola
    altro = Nuvola(nuvola.archivio)
    d = tratto()
    with monkeypatch.context() as m:
        m.setattr("morloquio.quaderno.adesso", lambda: "2020-01-01T00:00:00+00:00")
        chiama(sito, "/tratto", d)
        chiama(sito, "/riquadro", {"id": "C4-37", "completo": True})
    altro.cambia(lambda q: q.completa("C4-37", False, "ripasso"))
    assert chiama(sito, "/tratto", d)[0] == 400
    assert chiama(sito, "/stato")[1]["tratti"] == []
