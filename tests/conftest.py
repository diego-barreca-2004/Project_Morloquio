import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from morloquio import dati, zona


@pytest.fixture
def confine(tmp_path):
    """Un riquadro di lezione e i due a nord, con la stessa quota anche oltre il confine."""
    r = next(r for r in zona.lezioni() if zona.sigillato(r.ovest, r.nord))
    file = tmp_path / "confine.tif"
    ovest, sud = zona.ORIGINE
    altezza = zona.BLOCCO * zona.RIGHE
    with rasterio.open(
        file,
        "w",
        driver="GTiff",
        count=1,
        dtype="float32",
        width=zona.BLOCCO * len(zona.COLONNE),
        height=altezza,
        transform=from_origin(ovest, sud + altezza, 1, 1),
        crs=zona.CRS,
        nodata=dati.VUOTO,
        tiled=True,
        sparse_ok=True,
    ) as f:
        finestra = f.window(r.ovest, r.sud, r.est, r.nord + 2 * zona.LATO)
        f.write(np.full((3 * zona.LATO, zona.LATO), 100, "float32"), 1, window=finestra)
    return file, r


@pytest.fixture
def vieta_letture_sigillate(monkeypatch):
    leggi = rasterio.DatasetReader.read

    def controlla(foglio, *args, **kwargs):
        finestra = kwargs.get("window")
        assert finestra is not None, "Lettura dell'intero mosaico"
        ovest, sud, est, nord = foglio.window_bounds(finestra)
        for x, y in map(zona.angolo, zona.esame()):
            assert (
                est <= x - zona.FASCIA
                or ovest >= x + zona.BLOCCO + zona.FASCIA
                or nord <= y - zona.FASCIA
                or sud >= y + zona.BLOCCO + zona.FASCIA
            ), "Lettura di una finestra sigillata"
        return leggi(foglio, *args, **kwargs)

    monkeypatch.setattr(rasterio.DatasetReader, "read", controlla)


@pytest.fixture(scope="session")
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
