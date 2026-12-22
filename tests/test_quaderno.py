import sqlite3
import uuid

import pytest

from morloquio import zona
from morloquio.quaderno import Quaderno, Rifiuto

RIQUADRO = zona.riquadro("C4-37")


def punti(*metri):
    return [
        list(p) for p in zona.in_gradi([(RIQUADRO.ovest + x, RIQUADRO.sud + y) for x, y in metri])
    ]


def tratto(**cambi):
    base = {
        "id": uuid.uuid4().hex,
        "tipo": "sentiero",
        "fonte": "visto",
        "quando": "",
        "percorribile": "non_so",
        "nota": "",
        "punti": punti((10, 10), (110, 10)),
    }
    return base | cambi


@pytest.fixture
def quaderno(tmp_path):
    return Quaderno(tmp_path / "quaderno.sqlite3")


def test_salva_misura_ed_esporta(quaderno):
    d = tratto()
    quaderno.salva(d)
    quaderno.salva(d)
    assert [t["id"] for t in quaderno.tratti()] == [d["id"]]
    assert quaderno.tratti()[0]["metri"] == pytest.approx(100, abs=0.1)
    linea = quaderno.esporta()["features"][0]
    assert linea["geometry"] == {"type": "LineString", "coordinates": d["punti"]}
    assert linea["properties"]["tipo"] == "sentiero"


def test_stesso_nome_dati_diversi(quaderno):
    d = tratto()
    quaderno.salva(d)
    with pytest.raises(Rifiuto, match="già salvato"):
        quaderno.salva(d | {"tipo": "fosso"})


def test_ritirato_non_si_esporta_ma_resta_nella_storia(quaderno, tmp_path):
    d = tratto()
    quaderno.salva(d)
    quaderno.ritira(d["id"])
    assert quaderno.tratti() == [] and quaderno.esporta()["features"] == []
    with sqlite3.connect(tmp_path / "quaderno.sqlite3") as db:
        assert db.execute("SELECT count(*) FROM tratti").fetchone() == (1,)


@pytest.mark.parametrize(
    "cambi",
    [
        {"id": "x"},
        {"tipo": "autostrada"},
        {"fonte": "strava"},
        {"percorribile": "forse"},
        {"nota": "x" * 501},
        {"nota": 3},
        {"punti": []},
        {"punti": punti((1, 1))},
        {"punti": [[15.6, float("nan")], [15.6, 38.0]]},
        {"punti": [[15.6, 38.0, 3], [15.6, 38.0]]},
        {"punti": [["15.6", 38.0], [15.6, 38.0]]},
        {"punti": punti((1, 1), (2, 2))},
        {"punti": punti((10, 10), (110, 10)) * 1001},
        {"fonte": "passato"},
        {"fonte": "passato", "quando": "2199-01"},
        {"fonte": "passato", "quando": "2026-13"},
        {"fonte": "visto", "quando": "2026-05"},
        {"fonte": "visto", "percorribile": "si"},
        {"tipo": "fosso", "fonte": "passato", "quando": "2026-05", "percorribile": "si"},
    ],
)
def test_rifiuti(quaderno, cambi):
    with pytest.raises(Rifiuto):
        quaderno.salva(tratto(**cambi))
    assert quaderno.tratti() == []


def test_passaggio_di_persona(quaderno):
    quaderno.salva(tratto(fonte="passato", quando="2026-05", percorribile="si"))
    assert quaderno.tratti()[0]["percorribile"] == "si"


def test_zona_d_esame_sigillata(quaderno):
    dentro = zona.riquadro(f"{sorted(zona.esame())[0]}-30")
    centro = dentro.ovest + 125, dentro.sud + 125
    linea = [list(p) for p in zona.in_gradi([centro, (centro[0] + 60, centro[1])])]
    with pytest.raises(Rifiuto, match="esame"):
        quaderno.salva(tratto(punti=linea))
    with pytest.raises(Rifiuto, match="esame"):
        quaderno.completa(dentro.id, True, "scelto")


def test_linea_che_scavalca_un_blocco_d_esame(quaderno):
    """Due estremi in riquadri di lezione, ma il segmento attraversa C5."""
    ovest, est = zona.riquadro("B5-31"), zona.riquadro("D5-27")
    assert not zona.sigillato(ovest.ovest, ovest.sud) and not zona.sigillato(est.ovest, est.sud)
    linea = [list(p) for p in zona.in_gradi([(ovest.ovest, ovest.sud), (est.ovest, est.sud)])]
    with pytest.raises(Rifiuto, match="esame"):
        quaderno.salva(tratto(punti=linea))


def test_riquadri_completi_e_riaperti(quaderno):
    quaderno.completa("C4-37", True, "scelto")
    quaderno.completa("C4-38", True, "sorteggiato")
    quaderno.completa("C4-37", False, "scelto")
    assert quaderno.completi() == {"C4-38": "sorteggiato"}
    assert quaderno.esporta()["riquadri_completi"] == {"C4-38": "sorteggiato"}
    for sbagliato in [("C4-99", True, "scelto"), ("C4-1", 1, "scelto"), ("C4-1", True, "boh")]:
        with pytest.raises(Rifiuto):
            quaderno.completa(*sbagliato)


def test_copie_di_sicurezza(tmp_path):
    q = Quaderno(tmp_path / "quaderno.sqlite3")
    q.salva(tratto())
    copia = q.copia()
    assert Quaderno(copia).tratti() == q.tratti()
    for _ in range(25):
        q.copia()
    assert len(list((tmp_path / "copie").iterdir())) == 20
