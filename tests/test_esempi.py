import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin, rowcol

from morloquio import esempi, zona
from morloquio.dati import VUOTO, prepara_foto
from morloquio.esempi import _rilievo, prepara

R = zona.riquadro("C4-44")


def versante(cartella, r, buco=False):
    x = np.arange(378, dtype="float32") + 0.5 - 64
    z = np.tile(x * np.tan(np.deg2rad(20)), (378, 1))
    z[:, abs(x - 100.5) <= 0.75] -= 0.3
    for nome, quota in (("dtm", z), ("dsm", z + 4)):
        if buco and nome == "dsm":
            quota[80:100, 80:100] = VUOTO
        with rasterio.open(
            cartella / f"{nome}.tif",
            "w",
            driver="GTiff",
            count=1,
            dtype="float32",
            height=378,
            width=378,
            transform=from_origin(r.ovest - 64, r.nord + 64, 1, 1),
            crs=zona.CRS,
            nodata=VUOTO,
        ) as foglio:
            foglio.write(quota, 1)
    return cartella / "dtm.tif", cartella / "dsm.tif"


def tratto(tipo, x):
    return {"tipo": tipo, "punti": zona.in_gradi([(R.ovest + x, y) for y in (R.sud - 30, R.nord)])}


@pytest.fixture(scope="module")
def mosaici(tmp_path_factory):
    return versante(tmp_path_factory.mktemp("versante"), R)


@pytest.fixture(scope="module")
def esempio(mosaici):
    tratti = [
        tratto(tipo, x)
        for tipo, x in [
            ("sentiero", 100.5),
            ("fosso", 130),
            ("sterrata", 150),
            ("asfalto", 180),
            ("incerto", 210),
            ("muretto", 100.5),
            ("altro", 230),
        ]
    ]
    return prepara(R, tratti, [R.id], *mosaici)


def posizione(e, x, y=125):
    return rowcol(e.griglia, R.ovest + x, R.sud + y)


def test_forme_e_numeri_finiti(esempio):
    e = esempio
    assert e.terreno.shape == (5, 756, 756) and e.terreno.dtype == np.float32
    assert e.bersaglio.shape == e.peso.shape == (756, 756)
    assert e.bersaglio.dtype == np.uint8 and e.peso.dtype == np.float32
    assert e.foto is None and np.isfinite(e.terreno).all() and np.isfinite(e.peso).all()
    assert e.terreno[0][posizione(e, 50)] == pytest.approx(20 / 45, abs=1e-4)
    assert e.terreno[4][posizione(e, 50)] == pytest.approx(0.2, abs=1e-5)


def test_la_cavita_si_accende_sul_solco(esempio):
    assert esempio.terreno[1][posizione(esempio, 100.5)] > 0.4
    assert abs(esempio.terreno[1][posizione(esempio, 115.5)]) < 0.1


@pytest.mark.parametrize(
    "x,classe,peso",
    [
        (101.5, 1, 1),
        (103.5, 0, 0),
        (110.5, 0, 1),
        (130, 0, 3),
        (151.5, 1, 1),
        (154, 0, 0),
        (182.5, 2, 1),
        (185.5, 0, 0),
        (214.5, 0, 0),
        (215.5, 0, 1),
        (230, 0, 3),
    ],
)
def test_distanze_e_pesi(esempio, x, classe, peso):
    p = posizione(esempio, x)
    assert (esempio.bersaglio[p], esempio.peso[p]) == (classe, peso)


def test_nel_contorno_vale_solo_il_disegno(esempio):
    assert esempio.peso[posizione(esempio, 100.5, -10)] == 1
    assert esempio.peso[posizione(esempio, 110, -10)] == 0


def test_riquadro_vuoto_ma_finito(mosaici):
    e = prepara(R, [], [R.id], *mosaici)
    assert not e.bersaglio.any()
    assert e.peso[128:-128, 128:-128].min() == 1 and e.peso.sum() == 500**2


def test_riquadro_non_finito(mosaici):
    e = prepara(R, [tratto("sterrata", 150)], [], *mosaici)
    assert e.peso[posizione(e, 150)] == 1 and e.peso[posizione(e, 100)] == 0


def test_buco_nel_lidar(tmp_path):
    e = prepara(R, [], [R.id], *versante(tmp_path, R, True))
    assert not e.peso[160:200, 160:200].any()
    assert not e.terreno[:, 160:200, 160:200].any() and np.isfinite(e.terreno).all()


def test_niente_esempi_nella_zona_d_esame(tmp_path):
    with pytest.raises(ValueError, match="sigillat"):
        prepara(zona.riquadro("C5-30"), [], [], tmp_path / "mai.tif", tmp_path / "mai.tif")


def test_contorno_chiuso_prima_della_lettura(monkeypatch, mosaici):
    monkeypatch.setattr(zona, "sigillato", lambda x, y: x < R.ovest)
    e = prepara(R, [], [R.id], *mosaici)
    assert not e.valido[:, :128].any()
    assert not e.terreno[:, :, :128].any()
    assert e.valido[:, 128:].all()


def test_un_buco_largo_non_porta_quote_da_oltre_il_contorno():
    z = np.zeros((100, 180), np.float32)
    valido = np.ones_like(z, dtype=bool)
    valido[:, 61:125] = False
    z[:, 125:] = 100
    canali, _ = _rilievo(z, z, valido)
    assert not canali[:, :, :122].any()


def _tetti():
    z = np.zeros((378, 378), "float32")
    z[100:120, 150:190] = 8
    z[211:230, 107:155] = 6
    z[260:300, 240:270] = 10
    return z


@pytest.mark.parametrize("dy,dx,metri", [(0, 6, 3), (-8, 6, 5), (0, 0, 0)])
def test_lo_scostamento_fra_foto_e_lidar(dy, dx, metri):
    dsm = _tetti().repeat(2, 0).repeat(2, 1)
    foto = 200 - 12 * np.roll(dsm, (dy, dx), (0, 1))
    assert esempi.scostamento(foto, dsm) == pytest.approx(metri, abs=0.5)


def test_due_pendenze_costanti_non_allineano_la_foto():
    y, x = np.indices((128, 128), dtype="float32")
    with pytest.raises(ValueError, match="bordi"):
        esempi.scostamento(y, x)


def _foto_con_tetti(cartella, spostamento, buco=False):
    dtm, dsm = versante(cartella, R, buco=True)
    tetti = _tetti()
    with rasterio.open(dsm, "r+") as f:
        f.write(100 + tetti, 1)
        f.write(np.full((20, 20), VUOTO, "float32"), 1, window=((80, 100), (80, 100)))
    foto = cartella / "foto.tif"
    with rasterio.open(
        foto,
        "w",
        driver="GTiff",
        count=4,
        dtype="uint8",
        height=756,
        width=756,
        transform=from_origin(R.ovest - 64, R.nord + 64, 0.5, 0.5),
        crs=zona.CRS,
    ) as f:
        colore = np.roll(tetti.repeat(2, 0).repeat(2, 1), spostamento, 1)
        for i in range(1, 4):
            f.write((10 * i + 20 * colore).astype("uint8"), i)
        valida = np.full((756, 756), 255, "uint8")
        if buco:
            valida[300, 300] = 0
        f.write(valida, 4)
        if buco:
            f.colorinterp = (rasterio.enums.ColorInterp.undefined,) * 4
    return dtm, dsm, foto


def test_foto_mancante_per_un_riquadro(tmp_path):
    with pytest.raises(ValueError, match=r"C4-44.*foto"):
        prepara(R, [], [R.id], *_foto_con_tetti(tmp_path, 0, buco=True))


def test_file_foto_assente(tmp_path, mosaici):
    with pytest.raises(ValueError, match=r"C4-44.*foto"):
        prepara(R, [], [R.id], *mosaici, tmp_path / "assente.tif")


def test_foto_spostata_per_un_riquadro(tmp_path):
    with pytest.raises(ValueError, match=r"C4-44.*3([.,]0+)? m"):
        prepara(R, [], [R.id], *_foto_con_tetti(tmp_path, 6))


def test_foto_a_due_metri_ammessa_e_buco_lidar_escluso(tmp_path):
    dtm, dsm, foto = _foto_con_tetti(tmp_path, 4)
    originali = tmp_path / "agea"
    originali.mkdir()
    foto.rename(originali / "tetti.tif")
    mosaico = prepara_foto(originali, tmp_path / "pronti")
    e = prepara(R, [], [R.id], dtm, dsm, mosaico)
    assert e.foto.shape == (3, 756, 756) and e.foto.dtype == np.float32
    assert e.foto[:, 300, 300] == pytest.approx(np.array([10, 20, 30]) / 255)
    assert np.isfinite(e.foto).all() and not e.foto[:, 160:200, 160:200].any()


def test_foto_uniforme_non_prova_che_i_bordi_coincidono(tmp_path):
    dtm, dsm, foto = _foto_con_tetti(tmp_path, 0)
    with rasterio.open(foto, "r+") as f:
        f.write(np.zeros((3, 756, 756), "uint8"), [1, 2, 3])
    with pytest.raises(ValueError, match=r"C4-44.*foto"):
        prepara(R, [], [R.id], dtm, dsm, foto)


def test_griglia_foto_sfalsata_ferma_la_lettura_prima_del_sigillo(tmp_path, monkeypatch):
    r = next(r for r in zona.lezioni() if zona.sigillato(r.ovest, r.nord))
    foto = tmp_path / "foto.tif"
    with rasterio.open(
        foto,
        "w",
        driver="GTiff",
        count=4,
        dtype="uint8",
        height=756,
        width=756,
        transform=from_origin(r.ovest - 64, r.nord + 64.1, 0.5, 0.5),
        crs=zona.CRS,
    ):
        pass

    def vieta(*args, **kwargs):
        pytest.fail("Aperta una finestra di pixel a cavallo del sigillo.")

    monkeypatch.setattr(rasterio.DatasetReader, "read", vieta)
    with pytest.raises(ValueError, match=r.id):
        esempi._leggi(foto, r, 0.5, 4)
