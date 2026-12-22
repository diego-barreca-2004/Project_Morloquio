import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin, rowcol

from morloquio import zona
from morloquio.dati import VUOTO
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
