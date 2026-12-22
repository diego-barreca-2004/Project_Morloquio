"""U-Net a quattro livelli, addestrata da zero a ogni divisione dello studio."""

from collections.abc import Sequence
from contextlib import contextmanager
from typing import Literal

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from morloquio.esempi import CLASSI, TERRENO, Esempio
from morloquio.quaderno import controlla_posto


def _blocco(ingresso, uscita):
    return nn.Sequential(
        nn.Conv2d(ingresso, uscita, 3, padding=1, bias=False),
        nn.BatchNorm2d(uscita),
        nn.ReLU(inplace=True),
        nn.Conv2d(uscita, uscita, 3, padding=1, bias=False),
        nn.BatchNorm2d(uscita),
        nn.ReLU(inplace=True),
    )


class _Rete(nn.Module):
    def __init__(self, canali, larghezza):
        super().__init__()
        a = larghezza
        self.discesa = nn.ModuleList([_blocco(canali, a), _blocco(a, 2 * a), _blocco(2 * a, 4 * a)])
        self.fondo = _blocco(4 * a, 8 * a)
        livelli = (4 * a, 2 * a, a)
        self.ingrandisci = nn.ModuleList(nn.ConvTranspose2d(2 * n, n, 2, 2) for n in livelli)
        self.salita = nn.ModuleList(_blocco(2 * n, n) for n in livelli)
        self.uscita = nn.Conv2d(a, len(CLASSI), 1)

    def forward(self, x):
        # I tre dimezzamenti richiedono un multiplo di otto, ma il riquadro ha lato 756.
        h, w = x.shape[-2:]
        if h % 8 or w % 8:
            x = F.pad(x, (0, -w % 8, 0, -h % 8))
        dettagli = []
        for blocco in self.discesa:
            dettagli.append(blocco(x))
            x = F.max_pool2d(dettagli[-1], 2)
        x = self.fondo(x)
        for ingrandisci, blocco in zip(self.ingrandisci, self.salita, strict=True):
            x = blocco(torch.cat((ingrandisci(x), dettagli.pop()), dim=1))
        return self.uscita(x)[..., :h, :w]


def _perdita(uscita, bersaglio, peso):
    # La NLLLoss di cross_entropy non garantisce la ripetibilità su CUDA.
    log_p = uscita.log_softmax(1)
    entropia = -log_p.gather(1, bersaglio[:, None]).squeeze(1)
    naturale = log_p[:, 1].exp()
    vera = bersaglio == 1
    comuni = (peso * naturale * vera).sum()
    totale = (peso * (naturale + vera)).sum()
    dice = (2 * comuni + 1) / (totale + 1)
    return (peso * entropia).sum() / peso.sum().clamp_min(1) + (1 - dice)


@contextmanager
def _ripetibile():
    prima = torch.get_deterministic_debug_mode()
    benchmark = torch.backends.cudnn.benchmark
    try:
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
        yield
    finally:
        torch.backends.cudnn.benchmark = benchmark
        torch.set_deterministic_debug_mode(prima)


class UNet:
    def __init__(
        self,
        occhi: Literal["terreno", "foto", "entrambi"],
        passi: int = 3000,
        larghezza: int = 24,
    ):
        self.nome = f"unet-{occhi}"
        self.occhi = occhi
        self.passi = passi
        self.larghezza = larghezza

    def _ingresso(self, e):
        controlla_posto(e.riquadro.ovest, e.riquadro.sud)
        if self.occhi != "terreno" and e.foto is None:
            raise ValueError(f"{e.riquadro.id}: manca la foto. Controlla il mosaico.")
        if self.occhi == "entrambi":
            dati = np.concatenate((e.terreno, e.foto))
        else:
            dati = e.terreno if self.occhi == "terreno" else e.foto
        return np.where(e.valido, dati, 0) if e.valido is not None else dati

    def _ritaglio(self, caso, dati, lato, vie):
        if vie:
            i = caso.choice(list(vie))
            y, x = np.unravel_index(caso.choice(vie[i]), dati[i].shape[-2:])
            y = np.clip(y - lato // 2, 0, dati[i].shape[1] - lato)
            x = np.clip(x - lato // 2, 0, dati[i].shape[2] - lato)
        else:
            i = caso.integers(len(dati))
            y, x = caso.integers(np.array(dati[i].shape[-2:]) - lato + 1)
        pezzo = dati[i][:, y : y + lato, x : x + lato]
        pezzo = torch.rot90(pezzo, int(caso.integers(4)), (1, 2))
        if caso.integers(2):
            pezzo = pezzo.flip(2)
        occhi = pezzo[:-2]
        if self.occhi != "terreno":
            occhi[-3:].mul_(caso.uniform(0.8, 1.2)).clamp_(0, 1)
        if self.occhi == "entrambi" and caso.random() < 0.2:
            n = len(TERRENO)
            spento = occhi[:n] if caso.integers(2) else occhi[n:]
            spento.zero_()
        return pezzo

    def impara(self, esempi: Sequence[Esempio], seme: int) -> None:
        caso = np.random.default_rng(seme)
        cuda = torch.cuda.is_available()
        self.dispositivo = "cuda" if cuda else "cpu"
        dati, vie = [], {}
        conteggi = np.ones(len(CLASSI))
        lato = 384
        for e in esempi:
            ingresso = self._ingresso(e)
            peso = np.where(e.valido, e.peso, 0) if e.valido is not None else e.peso
            if not peso.any():
                continue
            conteggi += np.bincount(e.bersaglio[peso > 0], minlength=len(CLASSI))
            lato = min(lato, *peso.shape)
            pixel = np.flatnonzero((e.bersaglio > 0) & (peso > 0))
            if pixel.size:
                vie[len(dati)] = pixel
            # Un solo trasferimento. Le stesse trasformazioni valgono per occhi, classi e pesi.
            pacco = np.concatenate((ingresso, e.bersaglio[None], peso[None]))
            dati.append(torch.as_tensor(pacco, device=self.dispositivo))
        if not dati:
            raise ValueError("Nessun pixel utile. Controlla le lezioni e il LiDAR.")
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(seme)
            self.rete = _Rete(dati[0].shape[0] - 2, self.larghezza)
        # Le vie sono rare. Un pixel in più per classe evita log(0) nelle lezioni vuote.
        with torch.no_grad():
            self.rete.uscita.bias.copy_(torch.from_numpy(np.log(conteggi / conteggi.sum())))
        self.rete.to(self.dispositivo, memory_format=torch.channels_last)
        ottimizzatore = torch.optim.AdamW(self.rete.parameters(), lr=1e-3, fused=cuda)
        discesa = torch.optim.lr_scheduler.CosineAnnealingLR(ottimizzatore, self.passi)
        bf16 = cuda and torch.cuda.is_bf16_supported()
        tipo = torch.bfloat16 if bf16 else torch.float16
        scala = torch.amp.GradScaler("cuda", enabled=cuda and not bf16)
        with _ripetibile():
            for _ in range(self.passi):
                parti = [self._ritaglio(caso, dati, lato, v) for v in (vie, None)]
                gruppo = torch.stack(parti)
                x = gruppo[:, :-2].contiguous(memory_format=torch.channels_last)
                ottimizzatore.zero_grad(set_to_none=True)
                with torch.autocast("cuda", enabled=cuda, dtype=tipo):
                    uscita = self.rete(x)
                perdita = _perdita(uscita.float(), gruppo[:, -2].long(), gruppo[:, -1])
                scala.scale(perdita).backward()
                scala.step(ottimizzatore)
                scala.update()
                discesa.step()
        self.rete.eval()

    @torch.inference_mode()
    @_ripetibile()
    def guarda(self, esempio: Esempio) -> np.ndarray:
        x = torch.as_tensor(self._ingresso(esempio), device=self.dispositivo)
        p = self.rete(x[None]).softmax(1)[0].cpu().numpy()
        if esempio.valido is not None:
            p[:, ~esempio.valido] = [[1], [0], [0]]
        return p
