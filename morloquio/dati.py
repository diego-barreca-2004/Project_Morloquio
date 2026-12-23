"""Mosaici LiDAR e ortofoto a partire dai fogli originali."""

from contextlib import ExitStack
from functools import lru_cache
from math import ceil, floor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import rasterio
from rasterio.coords import disjoint_bounds
from rasterio.enums import ColorInterp
from rasterio.errors import RasterioIOError
from rasterio.merge import merge
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject, transform_bounds
from rasterio.windows import Window, intersect

from morloquio import zona

RADICE = Path(__file__).resolve().parent.parent
DATI = RADICE / "data"
PRONTI = DATI / "pronti"
VUOTO = -9999.0
MOSAICI = {"dtm": "dtm_1x1", "dsm": "dsm_first_1x1"}
PASSO_FOTO = 0.5
RGB = (ColorInterp.red, ColorInterp.green, ColorInterp.blue)


def _finestra(foglio, limiti):
    rettangolo = transform_bounds(zona.CRS, foglio.crs, *limiti)
    righe, colonne = foglio.window(*rettangolo).toranges()
    return Window.from_slices(
        (floor(righe[0]), ceil(righe[1])),
        (floor(colonne[0]), ceil(colonne[1])),
        boundless=True,
    )


def _parti_libere(finestra, sigilli):
    """Esclude prima della lettura anche i pixel originali a cavallo del sigillo."""
    for i, sigillo in enumerate(sigilli):
        if not intersect(finestra, sigillo):
            continue
        (a, b), (c, d) = finestra.intersection(sigillo).toranges()
        (alto, basso), (sinistra, destra) = finestra.toranges()
        for righe, colonne in (
            ((alto, a), (sinistra, destra)),
            ((b, basso), (sinistra, destra)),
            ((a, b), (sinistra, c)),
            ((a, b), (d, destra)),
        ):
            parte = Window.from_slices(righe, colonne)
            if parte.width and parte.height:
                yield from _parti_libere(parte, sigilli[i + 1 :])
        return
    yield finestra


def _sorgente(foglio):
    if (
        not foglio.crs
        or not foglio.transform.is_rectilinear
        or foglio.transform.e >= 0
        or foglio.transform.a <= 0
    ):
        raise ValueError(f"{foglio.name}: controlla le coordinate e l'orientamento della foto.")
    if any(foglio.colorinterp.count(colore) != 1 for colore in RGB):
        raise ValueError(f"{foglio.name}: controlla che siano indicate le bande RGB.")
    bande = [foglio.colorinterp.index(colore) + 1 for colore in RGB]
    if any(foglio.dtypes[b - 1] != "uint8" for b in bande):
        raise ValueError(f"{foglio.name}: servono tre bande RGB a 8 bit.")
    fascia = zona.FASCIA
    lato = zona.BLOCCO + fascia
    sigilli = [
        _finestra(foglio, (x - fascia, y - fascia, x + lato, y + lato))
        for x, y in map(zona.angolo, zona.esame())
    ]
    return foglio, bande, transform_bounds(foglio.crs, zona.CRS, *foglio.bounds), sigilli


def _mosaico_foto(sorgenti, uscita):
    # Una finestra alla volta, per non tenere in memoria i fogli AGEA interi.
    lato = int(zona.LATO / PASSO_FOTO)
    scritto = False
    for i in range(0, uscita.height, lato):
        for j in range(0, uscita.width, lato):
            finestra = Window(j, i, lato, lato)
            limiti = uscita.window_bounds(finestra)
            if zona.sigillato(*limiti[:2]):
                continue
            colori = None
            for foglio, bande, confini, sigilli in sorgenti:
                if disjoint_bounds(limiti, confini):
                    continue
                zona_foto = _finestra(foglio, limiti).crop(foglio.height, foglio.width)
                if not zona_foto.width or not zona_foto.height:
                    continue
                for parte in _parti_libere(zona_foto, sigilli):
                    rgb = foglio.read(bande, window=parte, masked=True)
                    # Con nodata=0 un rosso puro ha comunque due canali a zero.
                    valida = ~np.ma.getmaskarray(rgb).all(axis=0)
                    if colori is None:
                        colori = np.zeros((4, lato, lato), "uint8")
                    reproject(
                        np.vstack((rgb.data, (valida * np.uint8(255))[None])),
                        colori,
                        src_transform=foglio.window_transform(parte),
                        src_crs=foglio.crs,
                        src_alpha=4,
                        dst_transform=uscita.window_transform(finestra),
                        dst_crs=zona.CRS,
                        dst_alpha=4,
                        init_dest_nodata=False,
                        resampling=Resampling.bilinear,
                    )
            if colori is not None and colori[3].any():
                uscita.write(colori, window=finestra)
                scritto = True
    if not scritto:
        raise ValueError("Nessuna foto valida nella zona delle lezioni. Controlla i fogli AGEA.")


def prepara_foto(fogli: Path, uscita: Path = PRONTI) -> Path:
    """Unisce le ortofoto AGEA in UTM 33N. La quarta banda indica la copertura."""
    file = uscita / "foto.tif"
    originali = sorted(p for p in fogli.iterdir() if p.suffix.lower() in {".tif", ".tiff"})
    if not originali or file in originali:
        raise ValueError("Indica una cartella separata con i GeoTIFF originali AGEA.")
    uscita.mkdir(parents=True, exist_ok=True)
    larghezza = zona.BLOCCO * len(zona.COLONNE)
    altezza = zona.BLOCCO * zona.RIGHE
    griglia = from_origin(zona.ORIGINE[0], zona.ORIGINE[1] + altezza, PASSO_FOTO, PASSO_FOTO)
    with TemporaryDirectory(dir=uscita) as cartella, ExitStack() as aperti:
        sorgenti = [
            _sorgente(aperti.enter_context(rasterio.open(p, driver="GTiff"))) for p in originali
        ]
        temporaneo = Path(cartella) / file.name
        with rasterio.open(
            temporaneo,
            "w",
            driver="GTiff",
            width=int(larghezza / PASSO_FOTO),
            height=int(altezza / PASSO_FOTO),
            count=4,
            dtype="uint8",
            crs=zona.CRS,
            transform=griglia,
            tiled=True,
            compress="deflate",
            sparse_ok=True,
        ) as mosaico:
            mosaico.colorinterp = (*RGB, ColorInterp.alpha)
            _mosaico_foto(sorgenti, mosaico)
            mosaico.update_tags(FONTE="AGEA, Ortofoto 2024, CC BY 4.0")
        temporaneo.replace(file)
    return file


def prepara(fogli: Path, uscita: Path = PRONTI) -> dict[str, list[str]]:
    """Unisce i fogli PST in due mosaici UTM a 1 m. Restituisce i fogli illeggibili, per nome."""
    uscita.mkdir(parents=True, exist_ok=True)
    larghezza = zona.BLOCCO * len(zona.COLONNE)
    altezza = zona.BLOCCO * zona.RIGHE
    griglia = from_origin(zona.ORIGINE[0], zona.ORIGINE[1] + altezza, 1, 1)
    scartati = {}
    for nome, cartella in MOSAICI.items():
        aperti, scartati[nome] = [], []
        for foglio in sorted((fogli / cartella).glob("*.tif")):
            try:
                aperti.append(rasterio.open(foglio))
            except RasterioIOError:
                scartati[nome].append(foglio.name)
        if not aperti:
            raise FileNotFoundError(f"Nessun foglio leggibile in {fogli / cartella}")
        unione, posizione = merge(aperti, nodata=VUOTO)
        mosaico = np.full((altezza, larghezza), VUOTO, "float32")
        reproject(
            unione[0],
            mosaico,
            src_transform=posizione,
            src_crs=aperti[0].crs,
            src_nodata=VUOTO,
            dst_transform=griglia,
            dst_crs=zona.CRS,
            dst_nodata=VUOTO,
            resampling=Resampling.bilinear,
        )
        for sorgente in aperti:
            sorgente.close()
        with rasterio.open(
            uscita / f"{nome}.tif",
            "w",
            driver="GTiff",
            width=larghezza,
            height=altezza,
            count=1,
            dtype="float32",
            crs=zona.CRS,
            transform=griglia,
            nodata=VUOTO,
            tiled=True,
            compress="deflate",
            predictor=3,
            sparse_ok=True,
        ) as foglio:
            foglio.write(mosaico, 1)
            foglio.update_tags(FONTE="MASE, Piano Straordinario di Telerilevamento, CC BY 4.0")
    return scartati


def controlla_griglia(foglio: rasterio.DatasetReader) -> None:
    """I bordi dei riquadri devono cadere esattamente tra i pixel del mosaico."""
    nord = zona.ORIGINE[1] + zona.BLOCCO * zona.RIGHE
    if foglio.crs != zona.CRS or foglio.transform != from_origin(zona.ORIGINE[0], nord, 1, 1):
        raise ValueError("Griglia LiDAR inattesa. Controlla il mosaico a 1 m.")


@lru_cache
def coperti(mosaico: Path = PRONTI / "dtm.tif") -> frozenset[str]:
    """Riquadri di lezione in cui il LiDAR c'è per almeno il 99% della superficie."""
    lato = zona.LATO // 5
    aperti = set()
    with rasterio.open(mosaico) as foglio:
        controlla_griglia(foglio)
        for r in zona.lezioni():
            finestra = foglio.window(r.ovest, r.sud, r.est, r.nord)
            quote = foglio.read(1, window=finestra, out_shape=(lato, lato))
            if (quote > VUOTO).mean() >= 0.99:
                aperti.add(r.id)
    return frozenset(aperti)
