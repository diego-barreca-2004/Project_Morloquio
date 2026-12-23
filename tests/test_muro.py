import re
import urllib.request

import pytest

from morloquio import muro
from morloquio.dati import DATI, RADICE

APERTE = {"CC-BY-4.0", "CC0-1.0", "MIT", "Apache-2.0", "BSD-3-Clause", "ODbL-1.0"}
CODICE = sorted((RADICE / "morloquio").rglob("*.py"))
PAGINE = [RADICE / "web" / n for n in ("index.html", "lezioni.js", "lezioni.css")]


def test_ogni_fonte_ha_licenza_e_un_solo_uso():
    for nome, fonte in muro.fonti().items():
        assert fonte["uso"] in muro.USI and fonte["prova"].startswith("https://"), nome
        assert (fonte["licenza"] in APERTE) == (fonte["uso"] != "occhio"), nome
        assert ("siti" in fonte) == (fonte["uso"] == "rete"), nome


def test_solo_i_pesi_del_modello_generico():
    indirizzo = "https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth"
    muro._ammetti(indirizzo)
    with pytest.raises(muro.Vietato):
        muro._ammetti(indirizzo.replace("pretrain", "altro"))


@pytest.mark.parametrize(
    "indirizzo",
    [
        "https://www.openstreetmap.org/way/1",
        "https://heatmap-external-a.strava.com/tiles/all/hot/12/1/1.png",
        "https://mt1.google.com/vt/lyrs=m&x=1&y=1&z=1",
        "https://geoportale.agea.gov.it.esempio.org/foto",
        "https://geoportale.agea.gov.it@esempio.org/foto",
        "http://geoportale.agea.gov.it/foto",
        "file:///etc/passwd",
    ],
)
def test_non_si_scarica_da_chi_non_insegna(indirizzo, monkeypatch):
    monkeypatch.setattr(urllib.request, "urlopen", lambda *_, **__: pytest.fail("uscito"))
    with pytest.raises(muro.Vietato):
        muro.scarica(indirizzo)


def test_un_rimando_non_scavalca_il_muro(monkeypatch):
    class Risposta:
        url = "https://www.openstreetmap.org/"

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return None

        def read(self):
            pytest.fail("letto")

    monkeypatch.setattr(urllib.request, "urlopen", lambda *_, **__: Risposta())
    with pytest.raises(muro.Vietato):
        muro.scarica("https://geoportale.agea.gov.it/foto")


def test_i_rivali_si_aprono_solo_a_mappa_congelata(tmp_path):
    mappa, sigillo = tmp_path / "vie.gpkg", tmp_path / "esame" / "sigillo.json"
    mappa.write_bytes(b"la nostra mappa")
    with pytest.raises(muro.Vietato, match="Prima si congela"):
        muro.rivale("osm", mappa, sigillo)
    muro.congela(mappa, sigillo)
    assert muro.rivale("osm", mappa, sigillo) == DATI / "confronto" / "osm"
    with pytest.raises(muro.Vietato, match="una volta sola"):
        muro.congela(mappa, sigillo)
    for nome in ("strava", "google_maps", "pst", "inventata"):
        with pytest.raises(muro.Vietato, match="non è una mappa aperta"):
            muro.rivale(nome, mappa, sigillo)
    mappa.write_bytes(b"ritoccata dopo aver visto i rivali")
    with pytest.raises(muro.Vietato, match="cambiata"):
        muro.rivale("osm", mappa, sigillo)


def test_una_sola_porta_verso_internet():
    """Nessun altro modulo scarica, e nessun file nomina siti fuori dalle fonti della rete."""
    porte = re.compile(r"urllib\.request|urlopen|http\.client|requests|httpx|aiohttp|vsicurl|curl")
    siti = {s for f in muro.fonti().values() if f["uso"] == "rete" for s in f["siti"]}
    for file in CODICE:
        if file.name != "muro.py":
            assert not porte.search(file.read_text("utf-8")), file.name
    for file in [*CODICE, *PAGINE]:
        trovati = set(re.findall(r"(?:https?:)?//([\w.-]+\.[a-z]{2,})", file.read_text("utf-8")))
        assert trovati <= siti, file.name


def test_solo_l_esame_puo_aprire_i_rivali():
    aprono = {f.name for f in CODICE if re.search(r"rivale\(|confronto", f.read_text("utf-8"))}
    assert aprono <= {"muro.py", "esame.py"}
