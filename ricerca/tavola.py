"""Foto e rilievo di un riquadro, affiancati, con la griglia in metri e le linee da proporre.

Serve a chi prepara le proposte: legge lo stesso file di `morloquio proponi`, quindi si ritocca
una linea, si rifà la tavola e si guarda se cade sulla via. Senza `--da` mostra tutto il riquadro.

    uv run python ricerca/tavola.py proposte.json D6-25 --da 60 95 --lato 70
"""

import argparse
import io
import json
import math
import warnings
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image, ImageDraw, ImageFont
from rasterio.errors import NotGeoreferencedWarning
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject, transform_bounds

from morloquio import tessere, zona
from morloquio.dati import DATI, PRONTI, VUOTO

LATO_PX = 1100
COLORI = {
    "sentiero": "#ff2d2d",
    "sterrata": "#ff9d1f",
    "asfalto": "#ffffff",
    "fosso": "#2fd3ff",
    "muretto": "#c86bff",
    "altro": "#7dff6b",
    "incerto": "#ffff3c",
}


def foto(ovest: float, sud: float, lato: float) -> Image.Image:
    passo = 2 * tessere.MERCATORE / 2**18  # lato di una tessera allo zoom 18, in metri
    a, b, c, d = transform_bounds(32633, 3857, ovest, sud, ovest + lato, sud + lato)
    x0, x1 = (int((v + tessere.MERCATORE) // passo) for v in (a, c))
    y0, y1 = (int((tessere.MERCATORE - v) // passo) for v in (d, b))
    tutto = Image.new("RGB", ((x1 - x0 + 1) * 256, (y1 - y0 + 1) * 256))
    for x in range(x0, x1 + 1):
        for y in range(y0, y1 + 1):
            tessera = Image.open(io.BytesIO(tessere.foto(18, x, y)))
            tutto.paste(tessera, ((x - x0) * 256, (y - y0) * 256))
    angolo = x0 * passo - tessere.MERCATORE, tessere.MERCATORE - y0 * passo
    uscita = np.zeros((3, LATO_PX, LATO_PX), "uint8")
    reproject(
        np.asarray(tutto).transpose(2, 0, 1),
        uscita,
        src_transform=from_origin(*angolo, passo / 256, passo / 256),
        src_crs=3857,
        dst_transform=from_origin(ovest, sud + lato, lato / LATO_PX, lato / LATO_PX),
        dst_crs=32633,
        resampling=Resampling.cubic,
    )
    return Image.fromarray(uscita.transpose(1, 2, 0))


def rilievo(ovest: float, sud: float, lato: float) -> Image.Image:
    passo, bordo = 0.5, 24  # il bordo serve all'ombreggiatura, poi si taglia
    n = int(lato / passo) + 2 * bordo
    quote = np.full((n, n), np.nan, "float32")
    angolo = ovest - bordo * passo, sud + lato + bordo * passo
    with rasterio.open(PRONTI / "dtm.tif") as mosaico:
        reproject(
            rasterio.band(mosaico, 1),
            quote,
            src_nodata=VUOTO,
            dst_nodata=np.nan,
            dst_transform=from_origin(*angolo, passo, passo),
            dst_crs=32633,
            resampling=Resampling.cubic,
        )
    buone = np.isfinite(quote)
    piene = np.where(buone, quote, quote[buone].mean() if buone.any() else 0).astype(float)
    grigio = np.where(buone, tessere.ombreggia(piene, passo), 0)[bordo:-bordo, bordo:-bordo]
    immagine = Image.fromarray((grigio * 255).astype("uint8"))
    return immagine.resize((LATO_PX, LATO_PX), Image.Resampling.BICUBIC).convert("RGB")


def tavola(riquadro: str, linee: list, da: tuple[float, float], lato: float) -> Image.Image:
    if riquadro not in {r.id for r in zona.lezioni()}:
        raise SystemExit(f"{riquadro} non è un riquadro di lezione: non si guarda.")
    dove, scala = zona.riquadro(riquadro), LATO_PX / lato
    scritta = {"font": ImageFont.load_default(17), "stroke_width": 3, "stroke_fill": "black"}

    def px(x: float, y: float) -> tuple[float, float]:
        return (x - da[0]) * scala, LATO_PX - (y - da[1]) * scala

    foglio = Image.new("RGB", (LATO_PX * 2 + 10, LATO_PX))
    for posto, vista in enumerate((foto, rilievo)):
        immagine = vista(dove.ovest + da[0], dove.sud + da[1], lato)
        penna, passo = ImageDraw.Draw(immagine, "RGBA"), 25 if lato > 150 else 10
        for v in range(math.ceil(min(da) / passo) * passo, int(max(da) + lato) + 1, passo):
            penna.line([px(v, da[1]), px(v, da[1] + lato)], fill=(255, 255, 255, 60))
            penna.line([px(da[0], v), px(da[0] + lato, v)], fill=(255, 255, 255, 60))
            penna.text((px(v, 0)[0] + 2, LATO_PX - 20), str(v), "#ffff66", **scritta)
            penna.text((2, px(0, v)[1] - 20), str(v), "#ffff66", **scritta)
        penna.rectangle([px(0, zona.LATO), px(zona.LATO, 0)], outline="#ffff00")
        for n, (tipo, punti) in enumerate(linee, 1):
            lungo = [px(*p) for p in punti]
            penna.line(lungo, fill=COLORI[tipo], width=3)
            x, y = lungo[len(lungo) // 2]
            penna.text((x + 5, y - 9), str(n), COLORI[tipo], **scritta)
        # Per ultimo, sopra a tutto: il margine può cadere nella zona d'esame.
        for ovest, sud in map(zona.angolo, zona.esame()):
            x, y = ovest - zona.FASCIA - dove.ovest, sud - zona.FASCIA - dove.sud
            largo = zona.BLOCCO + 2 * zona.FASCIA
            penna.rectangle([px(x, y + largo), px(x + largo, y)], fill="black")
        foglio.paste(immagine, (posto * (LATO_PX + 10), 0))
    return foglio


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("file", type=Path)
    parser.add_argument("riquadro")
    parser.add_argument("--da", type=float, nargs=2, default=(-8, -8), metavar=("X", "Y"))
    parser.add_argument("--lato", type=float, default=zona.LATO + 16)
    scelta = parser.parse_args()
    tutte = json.loads(scelta.file.read_text("utf-8")) if scelta.file.exists() else {}
    warnings.simplefilter("ignore", NotGeoreferencedWarning)
    fatta = tavola(scelta.riquadro, tutte.get(scelta.riquadro, []), tuple(scelta.da), scelta.lato)
    uscita = DATI / "tavole" / f"{scelta.riquadro}.png"
    uscita.parent.mkdir(parents=True, exist_ok=True)
    fatta.save(uscita)
    print(uscita)
