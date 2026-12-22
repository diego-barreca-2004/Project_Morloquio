import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from morloquio import dati, tessere, zona


@pytest.fixture(scope="module")
def mosaico(tmp_path_factory):
    """Due fogli finti affiancati, con pendenza costante, più un foglio rotto."""
    fogli, uscita = tmp_path_factory.mktemp("pst"), tmp_path_factory.mktemp("pronti")
    for cartella in dati.MOSAICI.values():
        (fogli / cartella).mkdir()
        for k, ovest in enumerate((15.67, 15.68)):
            colonne = np.arange(1000) + 1000 * k
            quote = np.broadcast_to(100 + 0.4 * colonne, (1000, 1000)).astype("float32")
            with rasterio.open(
                fogli / cartella / f"D{k}.tif",
                "w",
                driver="GTiff",
                width=1000,
                height=1000,
                count=1,
                dtype="float32",
                crs=4326,
                transform=from_origin(ovest, 38.08, 1e-5, 1e-5),
                nodata=dati.VUOTO,
            ) as f:
                f.write(quote, 1)
        (fogli / cartella / "rotto.tif").write_bytes(b"<html>errore</html>")
    assert dati.prepara(fogli, uscita) == {"dtm": ["rotto.tif"], "dsm": ["rotto.tif"]}
    return uscita / "dtm.tif"


def test_mosaico_senza_buchi_tra_i_fogli(mosaico):
    with rasterio.open(mosaico) as f:
        assert (f.width, f.height, f.crs.to_epsg()) == (12_000, 12_000, zona.CRS)
        (giunto,) = zona.in_metri([(15.68, 38.075)])
        riga, colonna = f.index(*giunto)
        striscia = f.read(1)[riga, colonna - 20 : colonna + 20]
    assert (striscia > dati.VUOTO).all()
    assert np.diff(striscia) == pytest.approx(0.4 / 0.878, abs=0.05)


def test_riquadri_coperti(mosaico):
    coperti = dati.coperti(mosaico)
    dentro = zona.riquadro_in(*zona.in_metri([(15.68, 38.075)])[0])
    assert dentro.id in coperti
    assert not any(i.startswith("F") for i in coperti)


def test_rilievo_solo_dove_ci_sono_quote(mosaico):
    z, n = 16, 2**16
    x = int((15.68 + 180) / 360 * n)
    y = 25262
    png = tessere.rilievo(z, x, y, mosaico)
    assert tessere.tipo(png) == "image/png"
    assert tessere.rilievo(z, x + 40, y, mosaico) is None
    assert tessere.rilievo(18, 4 * x, 4 * y, mosaico) is None


def test_un_ripiano_risalta_sul_versante():
    est = np.arange(120.0)
    versante = np.broadcast_to(0.7 * est, (120, 120)).copy()
    versante[:, 58:62] = versante[:, 60:61]
    grigio = tessere.ombreggia(versante, 1.0)
    assert grigio[60, 59:61].min() > grigio[60, 20:40].max() + 0.1


def test_foto_scaricata_una_volta_sola(monkeypatch, tmp_path):
    chiamate = []

    def finto(indirizzo):
        chiamate.append(indirizzo)
        return contenuti.pop(0)

    contenuti = [b"<html>manutenzione</html>", b"\xff\xd8\xff foto"]
    monkeypatch.setattr(tessere.muro, "scarica", finto)
    posto = (17, 71244, 50523)
    with pytest.raises(tessere.FotoNonDisponibile):
        tessere.foto(*posto, tmp_path)
    assert tessere.foto(*posto, tmp_path) == b"\xff\xd8\xff foto"
    assert tessere.foto(*posto, tmp_path) == b"\xff\xd8\xff foto"
    assert len(chiamate) == 2 and chiamate[0].endswith("/17/50523/71244")
    assert tessere.foto(17, 0, 0, tmp_path) is None
    assert tessere.foto(19, 71244 * 4, 50523 * 4, tmp_path) is None
