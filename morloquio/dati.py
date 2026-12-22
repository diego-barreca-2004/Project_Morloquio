"""Mosaici LiDAR pronti all'uso, a partire dai fogli originali del ministero (PST)."""

from functools import lru_cache
from pathlib import Path

import numpy as np
import rasterio
from rasterio.errors import RasterioIOError
from rasterio.merge import merge
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject

from morloquio import zona

RADICE = Path(__file__).resolve().parent.parent
DATI = RADICE / "data"
PRONTI = DATI / "pronti"
VUOTO = -9999.0
MOSAICI = {"dtm": "dtm_1x1", "dsm": "dsm_first_1x1"}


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
