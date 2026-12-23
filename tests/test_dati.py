import numpy as np
import pytest
import rasterio
from rasterio.enums import ColorInterp
from rasterio.transform import from_origin
from rasterio.warp import transform

from morloquio import dati, tessere, zona
from morloquio.__main__ import main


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


def test_copertura_solo_sui_riquadri_liberi(confine, vieta_letture_sigillate):
    file, r = confine
    assert dati.coperti(file) == {r.id}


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


def _foto(file, griglia, crs, rgb, valida=None):
    with rasterio.open(
        file,
        "w",
        driver="GTiff",
        count=3,
        dtype="uint8",
        width=rgb.shape[2],
        height=rgb.shape[1],
        transform=griglia,
        crs=crs,
    ) as f:
        f.write(rgb)
        if valida is not None:
            f.write_mask(valida)


def test_due_foto_in_sistemi_diversi(tmp_path):
    x, y = 558875, 4214625
    for i, crs in enumerate((32633, 3004)):
        (est,), (nord,) = transform(32633, crs, [x + 25 * i], [y])
        rgb = np.zeros((3, 100, 100), "uint8")
        rgb[i, 45:55, 45:55] = 255
        _foto(tmp_path / f"{i}.TIF", from_origin(est - 10, nord + 10, 0.2, 0.2), crs, rgb)
    file = dati.prepara_foto(tmp_path, tmp_path / "uscita")
    assert file == tmp_path / "uscita" / "foto.tif"
    with rasterio.open(file) as f:
        assert f.crs.to_epsg() == 32633 and f.res == (0.5, 0.5)
        assert f.dtypes == ("uint8",) * 4
        for i in range(2):
            centro = x + 25 * i
            finestra = f.window(centro - 5, y - 5, centro + 5, y + 5)
            colori = f.read(window=finestra)
            assert colori[3].min() == 255  # Anche il nero è un colore valido.
            righe, colonne = np.where(colori[i] > 128)
            assert (righe.mean(), colonne.mean()) == pytest.approx((9.5, 9.5), abs=1)
        assert next(f.sample([(x + 12, y)]))[3] == 0


def test_foto_senza_letture_sigillate(tmp_path, vieta_letture_sigillate):
    r = next(r for r in zona.lezioni() if zona.sigillato(r.ovest, r.nord))
    griglia = from_origin(r.ovest, r.nord + 1.1, 0.2, 0.2)
    _foto(tmp_path / "confine.tif", griglia, zona.CRS, np.ones((3, 20, 20), "uint8"))
    with rasterio.open(dati.prepara_foto(tmp_path, tmp_path / "uscita")) as f:
        assert f.read(4, window=f.window(r.ovest, r.nord - 2, r.ovest + 4, r.nord)).min() == 255


def test_prepara_foto_da_terminale_rispetta_la_maschera(tmp_path, monkeypatch):
    monkeypatch.setattr(dati, "PRONTI", tmp_path / "pronti")
    griglia = from_origin(558870, 4214630, 0.5, 0.5)
    valida = np.ones((20, 20), bool)
    valida[:, :10] = False
    _foto(tmp_path / "unica.tiff", griglia, 32633, np.full((3, 20, 20), 81, "uint8"), valida)
    assert main(["prepara-foto", str(tmp_path)]) == 0
    with rasterio.open(dati.PRONTI / "foto.tif") as f:
        assert next(f.sample([(558872, 4214625)]))[3] == 0
        assert tuple(next(f.sample([(558877, 4214625)]))) == (81, 81, 81, 255)


def test_foto_senza_coordinate_non_sostituisce_il_mosaico(tmp_path):
    _foto(
        tmp_path / "incerta.tif",
        from_origin(558870, 4214630, 1, 1),
        None,
        np.ones((3, 10, 10), "uint8"),
    )
    uscita = tmp_path / "uscita"
    uscita.mkdir()
    (uscita / "foto.tif").write_bytes(b"precedente")
    with pytest.raises(ValueError, match=r"incerta\.tif"):
        dati.prepara_foto(tmp_path, uscita)
    assert (uscita / "foto.tif").read_bytes() == b"precedente"


def test_una_foto_fuori_zona_non_produce_un_mosaico_vuoto(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(dati, "PRONTI", tmp_path / "pronti")
    _foto(
        tmp_path / "fuori.tif",
        from_origin(510000, 4214630, 1, 1),
        32633,
        np.ones((3, 10, 10), "uint8"),
    )
    assert main(["prepara-foto", str(tmp_path)]) == 1
    assert "AGEA" in capsys.readouterr().err
    assert not (dati.PRONTI / "foto.tif").exists()


def test_foto_con_bande_in_ordine_diverso(tmp_path):
    file = tmp_path / "blu.tif"
    bgr = np.broadcast_to(np.array([30, 20, 10], "uint8")[:, None, None], (3, 10, 10))
    _foto(file, from_origin(558870, 4214630, 1, 1), zona.CRS, bgr)
    with rasterio.open(file, "r+") as f:
        f.colorinterp = (ColorInterp.blue, ColorInterp.green, ColorInterp.red)
    with rasterio.open(dati.prepara_foto(tmp_path, tmp_path / "pronti")) as f:
        assert tuple(next(f.sample([(558875, 4214625)]))) == (10, 20, 30, 255)


def test_foto_con_nodata_zero_conserva_il_rosso_puro(tmp_path):
    file = tmp_path / "rosso.tif"
    rgb = np.zeros((3, 10, 10), "uint8")
    rgb[0, :, :5] = 255
    _foto(file, from_origin(558870, 4214630, 1, 1), zona.CRS, rgb)
    with rasterio.open(file, "r+") as f:
        f.nodata = 0
    with rasterio.open(dati.prepara_foto(tmp_path, tmp_path / "pronti")) as f:
        assert tuple(next(f.sample([(558872, 4214625)]))) == (255, 0, 0, 255)
        assert next(f.sample([(558878, 4214625)]))[3] == 0
