import gzip
import io
import json
import re
import subprocess
import sys
import urllib.error
import urllib.request

import numpy as np
import pytest
from PIL import Image
from pyproj import Transformer
from test_quaderno import tratto

from morloquio import lezioni, muro, sito, sportello, tessere, zona
from morloquio.quaderno import Quaderno

LINK = "https://lezioni.example/#chiave=abc-DEF_123"
CONFIGURAZIONE = json.loads((sito.MODELLO / "vercel.json").read_text())


@pytest.fixture(scope="module")
def cartella(mosaico, tmp_path_factory):
    tutte = tessere.della_zona

    def campione(zoom):
        """A zoom 16 bastano i due fogli finti e una cornice di tessere vuote."""
        for z, x, y in tutte(zoom):
            if z == 12 or (abs(x - 35622) <= 4 and abs(y - 25262) <= 4):
                yield z, x, y

    uscita = tmp_path_factory.mktemp("sito")
    (uscita / ".vercel").mkdir()
    (uscita / "public").mkdir()
    (uscita / "public" / "vecchio.html").write_text("resto di una volta prima")
    with pytest.MonkeyPatch.context() as m:
        m.setattr(sito, "ZOOM", (12, 16))
        m.setattr(tessere, "della_zona", campione)
        sito.prepara(uscita, mosaico)
    return uscita


def test_nella_cartella_c_e_solo_quello_che_serve(cartella):
    assert {p.name for p in cartella.iterdir()} == {
        *(".vercel", ".python-version", "vercel.json", "requirements.txt", "ordine.json"),
        *("api", "morloquio", "public"),
    }
    assert {p.name for p in (cartella / "public").iterdir()} == {
        *("index.html", "lezioni.css", "lezioni.js", "leaflet"),
        *("zona.json", "vuota.webp", "rilievo"),
    }


def test_la_zona_del_sito(cartella, mosaico):
    z = json.loads((cartella / "public" / "zona.json").read_text())
    assert z["riquadri"] == lezioni.descrizione_zona()["riquadri"]
    assert z["viste"] == {"foto": tessere.FOTO, "rilievo": "/rilievo/{z}/{x}/{y}.webp"}
    ordine = json.loads((cartella / "ordine.json").read_text())
    assert ordine == list(lezioni.sorteggio(mosaico)) and ordine


def test_il_rilievo_del_sito(cartella, mosaico):
    tessera = cartella / "public" / "rilievo" / "16" / "35622" / "25262.webp"
    assert tessere.rilievo(16, 35622, 25262, mosaico) and tessera.read_bytes()[8:12] == b"WEBP"
    assert not (cartella / "public/rilievo/16/35618/25258.webp").exists()
    pagina = (sito.lezioni.PAGINE / "lezioni.js").read_text()
    assert f"minZoom: {min(sito.ZOOM)}," in pagina and f"maxNativeZoom: {max(sito.ZOOM)}," in pagina


@pytest.mark.parametrize("zoom", [12, 17])
@pytest.mark.usefixtures("vieta_letture_sigillate")
def test_il_rilievo_pubblicato_si_ferma_prima_della_fascia(
    confine,
    zoom,
    monkeypatch,
    tmp_path,
):
    file, r = confine
    proiezione = Transformer.from_crs(zona.CRS, 3857, always_xy=True)
    x, y = proiezione.transform(r.ovest + zona.LATO / 2, r.nord)
    lato = 2 * tessere.MERCATORE / 2**zoom
    colonna, riga = int((x + tessere.MERCATORE) / lato), int((tessere.MERCATORE - y) / lato)
    monkeypatch.setattr(sito, "ZOOM", [zoom])
    monkeypatch.setattr(tessere, "della_zona", lambda z: [(z, colonna, riga)])
    assert sito._rilievo(tmp_path, file) == 1
    (tessera,) = (tmp_path / "rilievo").rglob("*.webp")
    alfa = np.asarray(Image.open(tessera).convert("RGBA"))[:, :, 3]
    i, j = np.indices(alfa.shape)
    _, nord = proiezione.transform(
        (colonna + (j + 0.5) / tessere.PIXEL) * lato - tessere.MERCATORE,
        tessere.MERCATORE - (riga + (i + 0.5) / tessere.PIXEL) * lato,
        direction="INVERSE",
    )
    assert alfa[nord < r.nord].any()
    assert not alfa[nord >= r.nord].any()


def test_la_funzione_parte_leggera(cartella):
    """Su Vercel rasterio non parte, perché manca libexpat. Le altre allungano la prima risposta."""
    prova = (
        f"import sys; sys.path.insert(0, {str(cartella)!r}); import morloquio.nuvola as n; "
        f"assert n.__file__.startswith({str(cartella)!r}); "
        "assert not {'rasterio', 'numpy', 'scipy', 'PIL'} & set(sys.modules)"
    )
    subprocess.run([sys.executable, "-c", prova], check=True, cwd=cartella)


def test_ogni_richiesta_arriva_alla_funzione():
    regole = [r for r in CONFIGURAZIONE["rewrites"] if r["destination"] == "/api/index"]
    for percorso in (*sportello.AZIONI, "/stato", "/lezioni.geojson", "/entra", "/quaderno.gz"):
        assert any(re.fullmatch(r["source"], percorso) for r in regole), percorso


def test_le_testate_del_sito():
    ((_, testate),) = [(r["source"], r["headers"]) for r in CONFIGURAZIONE["headers"]]
    testate = {t["key"]: t["value"] for t in testate}
    agea = f"https://{muro.fonti()['agea']['siti'][0]}"
    assert testate["Content-Security-Policy"] == sportello.sicurezza(f"'self' data: {agea}")
    assert testate["X-Robots-Tag"] == "noindex"


@pytest.fixture
def risposta(monkeypatch, tmp_path):
    """Il sito finto risponde con un quaderno che contiene un tratto."""
    online, chieste = Quaderno(tmp_path / "online" / "q.sqlite3"), []
    online.salva(tratto())

    class Risposta:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            return None

        def read(self):
            return gzip.compress(online.percorso.read_bytes())

    monkeypatch.setattr(urllib.request, "urlopen", lambda r, **_: chieste.append(r) or Risposta())
    return chieste


def test_riporta_a_casa_le_lezioni(tmp_path, risposta, capsys):
    privato = tmp_path / "privato"
    assert sito.ritira(privato) == 1 and "sito.txt" in capsys.readouterr().out
    privato.mkdir(exist_ok=True)
    (privato / "sito.txt").write_text(LINK + "\n")
    assert sito.ritira(privato) == 0
    assert len(Quaderno(privato / "quaderno.sqlite3").tratti()) == 1
    assert len(list((privato / "copie").iterdir())) == 1
    (chiesta,) = risposta
    assert chiesta.full_url == "https://lezioni.example/quaderno.gz"
    assert chiesta.get_header("Authorization") == "Bearer abc-DEF_123"


@pytest.fixture
def file_proposte(tmp_path):
    (tmp_path / "sito.txt").write_text(LINK + "\n")
    linee = [["sterrata", [[10, 20], [110, 20]]], ["fosso", [[10, 80], [110, 80]]]]
    file = tmp_path / "proposte.json"
    file.write_text(json.dumps({"C4-37": linee, "C4-38": linee[:1]}))
    return file


def test_manda_al_sito_le_linee_da_controllare(tmp_path, risposta, file_proposte, capsys):
    assert sito.proponi(file_proposte, tmp_path) == 0
    prima, seconda = risposta
    assert prima.full_url == "https://lezioni.example/proposte"
    assert prima.get_header("Origin") == "https://lezioni.example"
    assert prima.get_header("Authorization") == "Bearer abc-DEF_123"
    corpo = json.loads(prima.data)
    q = Quaderno(tmp_path / "prova.sqlite3")
    q.proponi(corpo["riquadro"], corpo["linee"])
    assert [p["tipo"] for p in q.proposte()] == ["sterrata", "fosso"]
    ((x, y), *_) = zona.in_metri(q.proposte()[0]["punti"])
    dove = zona.riquadro("C4-37")
    assert abs(x - dove.ovest - 10) < 0.05 and abs(y - dove.sud - 20) < 0.05
    assert json.loads(seconda.data)["riquadro"] == "C4-38"
    assert "chiave" not in capsys.readouterr().out


def test_dice_perche_il_sito_rifiuta(tmp_path, file_proposte, monkeypatch, capsys):
    def rifiuta(richiesta, **_):
        corpo = io.BytesIO('{"errore": "Questo riquadro è già finito."}'.encode())
        raise urllib.error.HTTPError(richiesta.full_url, 400, "", {}, corpo)

    monkeypatch.setattr(urllib.request, "urlopen", rifiuta)
    assert sito.proponi(file_proposte, tmp_path) == 1
    assert "C4-37: Questo riquadro è già finito." in capsys.readouterr().out


@pytest.mark.parametrize(
    "link", ["", "http://a.example/#chiave=x", "https://a.example/", "file:///"]
)
def test_link_sbagliato(link, risposta):
    with pytest.raises(muro.Vietato):
        muro.lezioni(link)
    with pytest.raises(muro.Vietato):
        muro.proponi(link, "C4-37", [])
    assert risposta == []
