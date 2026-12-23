import json
from contextlib import nullcontext
from dataclasses import replace
from subprocess import CompletedProcess

import numpy as np
import pytest
from test_studio import RIQUADRI, versante

from morloquio import __main__, dati, esempi, zona
from morloquio.pagella import vota
from morloquio.quaderno import Quaderno
from morloquio.vie import linee

torch = pytest.importorskip("torch")
from morloquio.allievi import unet  # noqa: E402
from morloquio.allievi.unet import UNet, _perdita  # noqa: E402


@pytest.fixture(autouse=True)
def cpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    prima = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(prima)


@pytest.fixture
def esempio():
    e = versante(RIQUADRI[0])
    return replace(e, foto=e.terreno[:3].copy())


def test_i_pixel_che_non_contano_non_insegnano():
    uscita = torch.tensor([[[[1.0, 0]], [[0, 2]], [[3, 0]]]], requires_grad=True)
    peso = torch.tensor([[[3.0, 0]]])
    perdita = _perdita(uscita, torch.tensor([[[0, 1]]]), peso)
    assert perdita == _perdita(uscita, torch.tensor([[[0, 2]]]), peso)
    perdita.backward()
    assert not uscita.grad[..., 1].any()


def test_gli_inganni_pesano_come_tre_pixel():
    uscita = torch.tensor([[[[1.0, 0]], [[0, 2]], [[3, 0]]]])
    bersaglio = torch.tensor([[[0, 1]]])
    pesata = _perdita(uscita, bersaglio, torch.tensor([[[3.0, 1]]]))
    indici = [0, 0, 0, 1]
    ripetuta = _perdita(uscita[..., indici], bersaglio[..., indici], torch.ones(1, 1, 4))
    torch.testing.assert_close(pesata, ripetuta)


def test_ritagli_allineati_anche_quando_si_spegne_un_occhio():
    rete = UNet("entrambi")
    caso = np.random.default_rng(7)
    dati = torch.zeros(10, 32, 32)
    dati[:9, 15, 15] = 1
    dati[-1] = 1
    spenti = set()
    for _ in range(100):
        x = rete._ritaglio(caso, [dati], 16, {0: [15 * 32 + 15]})
        assert x[-1].all() and x[-2].sum() == 1
        assert x[-2, 7:9, 7:9].sum() == 1
        terreno, foto = x[0], x[5]
        spenti.add((not terreno.any(), not foto.any()))
        assert torch.equal(terreno + foto > 0, x[-2] > 0)
    assert spenti == {(True, False), (False, True), (False, False)}
    assert (dati[:9, 15, 15] == 1).all()


def test_impara_un_solo_riquadro():
    e = versante(RIQUADRI[0], colonne=70)
    rete = UNet("terreno", passi=150, larghezza=8)
    rete.impara([e], seme=0)
    p = rete.guarda(e)
    assert vota(e.disegni, linee(p, e.griglia, 0.5), e.riquadro).f1 > 0.8


def test_probabilita_a_somma_uno_anche_senza_vie(esempio):
    rete = UNet("terreno", passi=2, larghezza=8)
    esempio.bersaglio.fill(0)
    rete.impara([esempio], seme=0)
    e = replace(
        esempio,
        terreno=np.zeros((5, 756, 756), np.float32),
        foto=None,
        bersaglio=np.zeros((756, 756), np.uint8),
        peso=np.ones((756, 756), np.float32),
    )
    p = rete.guarda(e)
    assert p.shape == (3, 756, 756)
    assert np.all((0 <= p) & (p <= 1))
    np.testing.assert_allclose(p.sum(0), 1, atol=1e-5)


@pytest.mark.parametrize("occhi,ignorato", [("terreno", "foto"), ("foto", "terreno")])
def test_un_occhio_ignora_l_altro(esempio, occhi, ignorato):
    rete = UNet(occhi, passi=2, larghezza=8)
    rete.impara([esempio], seme=3)
    prima = rete.guarda(esempio)
    getattr(esempio, ignorato).fill(np.nan)
    np.testing.assert_array_equal(prima, rete.guarda(esempio))


def test_stesso_seme_e_contorno_escluso(esempio):
    e = esempio
    e.valido = np.ones_like(e.peso, bool)
    e.valido[:, :50] = False
    rete = UNet("entrambi", passi=3, larghezza=8)
    rete.impara([e], seme=5)
    prima = rete.guarda(e)
    assert (prima[0, ~e.valido] == 1).all() and not prima[1:, ~e.valido].any()
    e.terreno[:, ~e.valido] = np.nan
    e.foto[:, ~e.valido] = np.nan
    e.bersaglio[~e.valido] = 2
    rete.impara([e], seme=5)
    np.testing.assert_array_equal(prima, rete.guarda(e))


def test_nessun_pixel_utile(esempio):
    esempio.peso.fill(0)
    with pytest.raises(ValueError, match="pixel"):
        UNet("terreno", passi=1).impara([esempio], seme=2)


def test_nessuna_lezione_o_previsione_sigillata(esempio):
    rete = UNet("terreno", passi=1, larghezza=8)
    rete.impara([esempio], seme=1)
    chiuso = replace(esempio, riquadro=zona.riquadro("C5-30"))
    with pytest.raises(ValueError, match="sigillata"):
        rete.guarda(chiuso)
    with pytest.raises(ValueError, match="sigillata"):
        rete.impara([chiuso], seme=1)


@pytest.mark.parametrize("occhi", ["foto", "entrambi"])
def test_foto_mancante(esempio, occhi):
    rete = UNet(occhi, passi=1, larghezza=8)
    with pytest.raises(ValueError, match=esempio.riquadro.id):
        rete.impara([replace(esempio, foto=None)], seme=0)


@pytest.mark.parametrize(
    "nomi,con_foto",
    [
        ("unet-terreno", False),
        ("unet-foto", True),
        ("unet-entrambi", True),
        ("semplice,unet-terreno,unet-foto,unet-entrambi", True),
    ],
)
def test_studia_prepara_gli_occhi_richiesti(tmp_path, monkeypatch, nomi, con_foto):
    monkeypatch.setattr(dati, "RADICE", tmp_path)
    monkeypatch.setattr(dati, "PRONTI", tmp_path / "pronti")
    monkeypatch.setattr(__main__, "_riserva_gpu", nullcontext)
    q = Quaderno(tmp_path / "privato" / "quaderno.sqlite3")
    for r in RIQUADRI:
        q.completa(r.id, True, "sorteggiato")

    def prepara(r, tratti, completi, dtm, dsm, foto=None):
        assert foto == (dati.PRONTI / "foto.tif" if con_foto else None)
        e = versante(r, colonne=70)
        return replace(e, foto=e.terreno[:3].copy()) if foto else e

    create = []

    def rete_piccola(occhi):
        rete = UNet(occhi, passi=1, larghezza=4)
        create.append(rete.nome)
        return rete

    monkeypatch.setattr(unet, "UNet", rete_piccola)
    monkeypatch.setattr(esempi, "prepara", prepara)
    assert __main__.main(["studia", "--candidati", nomi, "--sessione", "occhi"]) == 0
    assert list(dict.fromkeys(create)) == [n for n in nomi.split(",") if n != "semplice"]
    pagella = json.loads((tmp_path / "runs/occhi/pagella.json").read_text())
    assert list(pagella["candidati"]) == nomi.split(",")
    for dati_rete in pagella["candidati"].values():
        assert set(dati_rete["voti_sorteggiati"]) == {r.id for r in RIQUADRI}
        assert all(v["disegnati"] == 25 for v in dati_rete["voti_sorteggiati"].values())


def test_senza_cuda_la_rete_lascia_libera_la_scheda(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(dati, "RADICE", tmp_path)
    monkeypatch.setattr(
        __main__.subprocess, "run", lambda cmd, **kw: CompletedProcess(cmd, 0, stdout="")
    )
    assert __main__.main(["studia", "--candidati", "unet-foto"]) == 1
    assert "CUDA non disponibile" in capsys.readouterr().err
    assert not (tmp_path / "runs/gpu.lock").exists()
