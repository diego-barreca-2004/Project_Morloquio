import hashlib
import io
import json
from contextlib import nullcontext
from dataclasses import replace
from http.client import IncompleteRead

import numpy as np
import pytest
from test_studio import RIQUADRI, versante

from morloquio import __main__, dati, esempi, muro, zona
from morloquio.quaderno import Quaderno

torch = pytest.importorskip("torch")
from morloquio.allievi import dino  # noqa: E402
from morloquio.allievi.dino import Dino  # noqa: E402


@pytest.fixture(autouse=True)
def cpu(monkeypatch, tmp_path):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(muro, "DATI", tmp_path / "data")
    prima = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(prima)


def test_dino_senza_pesi_dice_come_averli():
    with pytest.raises(FileNotFoundError, match="uv run morloquio scarica-dino"):
        Dino()


def test_scarica_dino_rifiuta_pesi_diversi(monkeypatch, capsys):
    monkeypatch.setattr(muro, "scarica", lambda *a, **k: b"incompleto")
    assert __main__.main(["scarica-dino"]) == 1
    assert "impronta" in capsys.readouterr().err
    with pytest.raises(FileNotFoundError):
        Dino()


def test_scarica_dino_interrotto(monkeypatch, capsys):
    def interrotto(*a, **k):
        raise IncompleteRead(b"inizio")

    monkeypatch.setattr(muro, "scarica", interrotto)
    assert __main__.main(["scarica-dino"]) == 1
    assert "Riprova" in capsys.readouterr().err
    with pytest.raises(FileNotFoundError):
        Dino()


@pytest.fixture
def pesi(monkeypatch):
    # Blocchi identità, con una sola risposta al canale rosso per controllare la griglia.
    p = {
        "patch_embed.proj.weight": torch.zeros(384, 3, 14, 14),
        "patch_embed.proj.bias": torch.zeros(384),
        "cls_token": torch.zeros(1, 1, 384),
        "mask_token": torch.zeros(1, 384),
        "pos_embed": torch.zeros(1, 1370, 384),
        "norm.weight": torch.ones(384),
        "norm.bias": torch.zeros(384),
    }
    p["patch_embed.proj.weight"][0, 0] = 1
    blocco = {}
    for nome, a, b in [
        ("attn.qkv", 384, 1152),
        ("attn.proj", 384, 384),
        ("mlp.fc1", 384, 1536),
        ("mlp.fc2", 1536, 384),
    ]:
        blocco[nome + ".weight"] = torch.zeros(b, a)
        blocco[nome + ".bias"] = torch.zeros(b)
    for n in (1, 2):
        blocco[f"norm{n}.weight"] = torch.ones(384)
        blocco[f"norm{n}.bias"] = torch.zeros(384)
        blocco[f"ls{n}.gamma"] = torch.ones(384)
    for i in range(12):
        p.update({f"blocks.{i}.{k}": v for k, v in blocco.items()})
    file = io.BytesIO()
    torch.save(p, file)
    contenuto = file.getvalue()
    monkeypatch.setitem(muro.fonti()["dinov2"], "sha256", hashlib.sha256(contenuto).hexdigest())
    monkeypatch.setattr(muro, "scarica", lambda *a, **k: contenuto)
    assert __main__.main(["scarica-dino"]) == 0
    return muro.pesi_dino()


def test_pesi_locali_alterati(pesi):
    with pesi.open("ab") as file:
        file.write(b"alterati")
    with pytest.raises(ValueError, match="impronta"):
        Dino()
    assert __main__.main(["scarica-dino"]) == 1
    assert pesi.read_bytes().endswith(b"alterati")


def test_il_primo_tassello_riceve_informazioni_dal_secondo(pesi):
    p = Dino().pesi
    p["patch_embed.proj.weight"].zero_()
    p["patch_embed.proj.weight"][0, 0, 0, 0] = 1
    p["patch_embed.proj.weight"][1, 0, 0, 0] = -1
    p["pos_embed"][0, 1:, 2] = 1
    p["pos_embed"][0, 1:, 3] = -1
    # Il primo blocco media i tre token, incluso quello di classe. Solo il secondo
    # tassello contribuisce al canale 0. Ogni blocco aggiunge GELU(1) al canale 5.
    p["blocks.0.attn.qkv.weight"] = p["blocks.0.attn.qkv.weight"].clone()
    p["blocks.0.attn.qkv.weight"][768, 0] = 1
    p["blocks.0.attn.proj.weight"][4, 0] = 1
    for i in range(12):
        p[f"blocks.{i}.mlp.fc1.bias"][0] = 1
        p[f"blocks.{i}.mlp.fc2.weight"][5, 0] = 1
    foto = torch.full((3, 14, 28), 0.485)
    foto[0, 0, 14] += 0.229
    atteso = np.zeros(384)
    atteso[2:6] = [1, -1, 1 / (3 * np.sqrt(4 / 384 + 1e-6)), 12 * 0.841344746]
    atteso = (atteso - atteso.mean()) / np.sqrt(atteso.var() + 1e-6)
    np.testing.assert_allclose(dino._vit(foto, p)[0, :, 0, 0], atteso, atol=1e-5)


@pytest.fixture
def esempio(pesi):
    e = versante(RIQUADRI[0])
    return replace(e, foto=e.terreno[:3].copy())


def test_dino_impara_solo_la_testa_con_entrambi_gli_occhi(esempio):
    rete = Dino(passi=8)
    prima = {k: v.clone() for k, v in rete.pesi.items()}
    rete.impara([esempio], seme=4)
    for k, v in rete.pesi.items():
        assert not v.requires_grad and torch.equal(prima[k], v)
    p = rete.guarda(esempio)
    assert p.shape == (3, 100, 160)
    np.testing.assert_allclose(p.sum(0), 1, atol=1e-5)
    assert not np.allclose(p, rete.guarda(replace(esempio, terreno=esempio.terreno * 0)))
    assert not np.allclose(p, rete.guarda(replace(esempio, foto=esempio.foto + 0.3)))
    rete.impara([replace(esempio, bersaglio=esempio.bersaglio * 0)], seme=4)
    assert not np.allclose(p, rete.guarda(esempio))


def test_contorno_escluso_e_stesso_seme(esempio):
    e = esempio
    e.valido = np.ones_like(e.peso, bool)
    e.valido[:, :50] = False
    rete = Dino(passi=2)
    rete.impara([e], seme=1)
    p = rete.guarda(e)
    assert (p[0, ~e.valido] == 1).all() and not p[1:, ~e.valido].any()
    e.foto[:, ~e.valido] = np.nan
    e.terreno[:, ~e.valido] = np.nan
    e.bersaglio[~e.valido] = 2
    rete.impara([e], seme=1)
    np.testing.assert_array_equal(p, rete.guarda(e))


def test_rifiuta_sigilli_foto_assente_e_lezioni_senza_peso(esempio):
    rete = Dino(passi=1)
    rete.impara([esempio], seme=1)
    for e, errore in [
        (replace(esempio, riquadro=zona.riquadro("C5-30")), "sigillata"),
        (replace(esempio, foto=None), esempio.riquadro.id),
    ]:
        with pytest.raises(ValueError, match=errore):
            rete.impara([e], seme=1)
        with pytest.raises(ValueError, match=errore):
            rete.guarda(e)
    with pytest.raises(ValueError, match="pixel"):
        rete.impara([replace(esempio, peso=esempio.peso * 0)], seme=1)


def test_studia_dino_usa_la_foto_e_scrive_la_pagella(pesi, tmp_path, monkeypatch):
    monkeypatch.setattr(dati, "RADICE", tmp_path)
    monkeypatch.setattr(dati, "PRONTI", tmp_path / "pronti")
    monkeypatch.setattr(__main__, "_riserva_gpu", nullcontext)
    q = Quaderno(tmp_path / "privato" / "quaderno.sqlite3")
    for r in RIQUADRI:
        q.completa(r.id, True, "sorteggiato")

    def prepara(r, tratti, completi, dtm, dsm, foto=None):
        assert foto == dati.PRONTI / "foto.tif"
        e = versante(r, colonne=70)
        return replace(e, foto=e.terreno[:3].copy())

    monkeypatch.setattr(esempi, "prepara", prepara)
    monkeypatch.setattr(dino, "Dino", lambda: Dino(passi=1))
    assert __main__.main(["studia", "--candidati", "dino", "--sessione", "foto"]) == 0
    p = json.loads((tmp_path / "runs/foto/pagella.json").read_text())
    voti = p["candidati"]["dino"]["voti_sorteggiati"]
    assert set(voti) == {r.id for r in RIQUADRI}
    assert all(v["disegnati"] == 25 for v in voti.values())
