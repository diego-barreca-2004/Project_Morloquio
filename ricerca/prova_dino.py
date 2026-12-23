"""Verifica locale dei pesi ufficiali su una foto sintetica a dimensione intera."""

import os
from contextlib import nullcontext

import numpy as np
import torch
from rasterio.transform import from_origin

from morloquio.__main__ import _riserva_gpu
from morloquio.allievi.dino import Dino
from morloquio.dati import RADICE
from morloquio.esempi import Esempio
from morloquio.zona import riquadro


def prova():
    torch.set_num_threads(4)
    r = riquadro("C4-44")
    griglia = from_origin(r.ovest - 64, r.nord + 64, 0.5, 0.5)
    z = np.zeros((756, 756), np.float32)
    z[370:376, 128:-128] = 1
    e = Esempio(
        r, griglia, np.stack([z] * 5), np.stack([z] * 3), z.astype("uint8"), np.ones_like(z)
    )
    rete = Dino(passi=2)
    rete.impara([e], seme=0)
    p = rete.guarda(e)
    assert p.shape == (3, 756, 756)
    np.testing.assert_allclose(p.sum(0), 1, atol=1e-5, rtol=0)
    rete.impara([e], seme=0)
    np.testing.assert_array_equal(p, rete.guarda(e))
    print(rete.dispositivo, p.shape, "Scarto massimo dalla somma 1", np.max(np.abs(p.sum(0) - 1)))


if __name__ == "__main__":
    cpu = os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    with nullcontext() if cpu else _riserva_gpu(RADICE / "runs"):
        prova()
