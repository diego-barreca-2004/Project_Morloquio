"""DINOv2 ViT-S/14 fisso sulla foto, con una testa che vede anche il terreno."""

from collections.abc import Sequence

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from morloquio import muro
from morloquio.allievi.unet import _perdita, _ripetibile
from morloquio.esempi import CLASSI, TERRENO, Esempio
from morloquio.quaderno import controlla_posto


def _vit(foto, pesi):
    """Legge direttamente i tensori del modello, senza eseguire codice da Torch Hub."""

    def normalizza(x, nome):
        return F.layer_norm(x, (384,), pesi[nome + ".weight"], pesi[nome + ".bias"], 1e-6)

    def lineare(x, nome):
        return F.linear(x, pesi[nome + ".weight"], pesi[nome + ".bias"])

    media = foto.new_tensor([0.485, 0.456, 0.406])[:, None, None]
    scala = foto.new_tensor([0.229, 0.224, 0.225])[:, None, None]
    h, w = foto.shape[-2:]
    rgb = F.pad((foto - media) / scala, (0, -w % 14, 0, -h % 14))
    tasselli = F.conv2d(
        rgb[None], pesi["patch_embed.proj.weight"], pesi["patch_embed.proj.bias"], stride=14
    )
    righe, colonne = tasselli.shape[-2:]
    pos = pesi["pos_embed"]
    griglia = pos[:, 1:].transpose(1, 2).reshape(1, 384, 37, 37)
    if (righe, colonne) != (37, 37):
        # Lo scarto di 0,1 replica l'interpolazione del ViT-S/14 senza registri.
        griglia = F.interpolate(
            griglia, scale_factor=((righe + 0.1) / 37, (colonne + 0.1) / 37), mode="bicubic"
        )
    x = (tasselli + griglia).flatten(2).transpose(1, 2)
    x = torch.cat((pesi["cls_token"] + pos[:, :1], x), dim=1)
    for i in range(12):
        base = f"blocks.{i}."
        qkv = lineare(normalizza(x, base + "norm1"), base + "attn.qkv")
        q, k, v = qkv.reshape(1, -1, 3, 6, 64).permute(2, 0, 3, 1, 4)
        valori = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape_as(x)
        x = x + pesi[base + "ls1.gamma"] * lineare(valori, base + "attn.proj")
        y = F.gelu(lineare(normalizza(x, base + "norm2"), base + "mlp.fc1"))
        x = x + pesi[base + "ls2.gamma"] * lineare(y, base + "mlp.fc2")
    return normalizza(x[:, 1:], "norm").transpose(1, 2).reshape_as(tasselli)


class _Testa(nn.Module):
    def __init__(self):
        super().__init__()
        self.foto = nn.Conv2d(384, 16, 1)
        self.unione = nn.Sequential(
            nn.Conv2d(16 + len(TERRENO), 32, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, len(CLASSI), 3, padding=1),
        )

    def forward(self, tasselli, terreno):
        h, w = terreno.shape[-2:]
        foto = F.interpolate(self.foto(tasselli), scale_factor=14, mode="nearest")
        return self.unione(torch.cat((foto[..., :h, :w], terreno), dim=1))


class Dino:
    nome = "dino"

    def __init__(self, passi: int = 500):
        self.passi = passi
        self.dispositivo = "cuda" if torch.cuda.is_available() else "cpu"
        self.pesi = torch.load(muro.pesi_dino(), map_location=self.dispositivo, weights_only=True)

    @torch.no_grad()
    def _ingresso(self, e):
        controlla_posto(e.riquadro.ovest, e.riquadro.sud)
        if e.foto is None:
            raise ValueError(f"{e.riquadro.id}: manca la foto. Controlla il mosaico.")

        def canali(x):
            if e.valido is not None:
                x = np.where(e.valido, x, 0)
            return torch.as_tensor(x, device=self.dispositivo)

        return _vit(canali(e.foto), self.pesi), canali(e.terreno)[None]

    @_ripetibile()
    def impara(self, esempi: Sequence[Esempio], seme: int) -> None:
        dati = []
        for e in esempi:
            ingresso = self._ingresso(e)
            peso = np.where(e.valido, e.peso, 0) if e.valido is not None else e.peso
            if peso.any():
                classi = torch.as_tensor(e.bersaglio, device=self.dispositivo, dtype=torch.long)
                pesi = torch.as_tensor(peso, device=self.dispositivo)
                dati.append((ingresso, classi[None], pesi[None]))
        if not dati:
            raise ValueError("Nessun pixel utile. Controlla le lezioni e il LiDAR.")
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(seme)
            self.testa = _Testa().to(self.dispositivo)
        ottimizzatore = torch.optim.AdamW(self.testa.parameters(), lr=1e-3)
        caso = np.random.default_rng(seme)
        for i in caso.integers(len(dati), size=self.passi):
            ingresso, classi, pesi = dati[i]
            ottimizzatore.zero_grad(set_to_none=True)
            perdita = _perdita(self.testa(*ingresso), classi, pesi)
            perdita.backward()
            ottimizzatore.step()
        self.testa.eval()

    @torch.inference_mode()
    @_ripetibile()
    def guarda(self, esempio: Esempio) -> np.ndarray:
        p = self.testa(*self._ingresso(esempio)).softmax(1)[0].cpu().numpy()
        if esempio.valido is not None:
            p[:, ~esempio.valido] = [[1], [0], [0]]
        return p
