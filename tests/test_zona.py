import pytest

from morloquio import zona


def test_blocchi_esame_fissi():
    """Cambiare questo elenco rompe il sigillo: serve un nuovo seme e un esame nuovo."""
    assert zona.esame() == frozenset({"B4", "C5", "E2", "E3", "E5", "F2"})


def test_intorno_all_esame_nessuna_lezione():
    """Un riquadro di lezione non può nemmeno toccare un blocco d'esame."""
    lezioni = {(r.ovest, r.sud) for r in zona.lezioni()}
    for b in zona.esame():
        ovest, sud = zona.angolo(b)
        vicini = {
            (ovest + i * zona.LATO, sud + j * zona.LATO)
            for i in range(-1, zona.PER_LATO + 1)
            for j in range(-1, zona.PER_LATO + 1)
        }
        assert not lezioni & vicini
        assert zona.sigillato(ovest - 250, sud - 250)
    ovest, sud = zona.angolo("B4")
    assert not zona.sigillato(ovest - 251, sud) and not zona.sigillato(ovest, sud - 251)
    assert len(lezioni) == len(zona.lezioni()) > 700
    assert not zona.sigillato(*zona.BORGO)


def test_esame_due_per_fascia_di_quota_e_lontano_dal_borgo():
    per_quota = sorted(zona.BLOCCHI, key=lambda b: zona.BLOCCHI[b][1])
    fasce = per_quota[:7], per_quota[7:15], per_quota[15:]
    assert [len(zona.esame() & set(f)) for f in fasce] == [2, 2, 2]
    assert zona.distanza_dal_borgo("C4") == 0
    assert zona.distanza_dal_borgo("C3") == 420
    assert min(map(zona.distanza_dal_borgo, zona.esame())) > zona.RAGGIO_BORGO


def test_riquadri_numerati_da_nord_ovest():
    primo, ultimo = zona.riquadro("C4-1"), zona.riquadro("C4-64")
    assert (primo.ovest, primo.nord) == (558_000, 4_216_000)
    assert (ultimo.est, ultimo.sud) == (560_000, 4_214_000)
    assert len({r.id for r in zona.riquadri("C4")}) == 64


@pytest.mark.parametrize("sbagliato", ["C4-0", "C4-65", "A1-1", "Z9-3", "C4", "", "C4-x", "C4-01"])
def test_riquadro_sconosciuto(sbagliato):
    with pytest.raises(ValueError):
        zona.riquadro(sbagliato)


def test_riquadro_in_andata_e_ritorno():
    for r in zona.riquadri("E4"):
        assert zona.riquadro_in(r.ovest + 1, r.sud + 1) == r
        assert zona.riquadro_in(r.ovest, r.sud) == r
    assert zona.riquadro_in(500_000, 4_214_000) is None
    assert zona.riquadro_in(554_001, 4_208_001) is None


def test_coordinate_andata_e_ritorno():
    gradi = zona.in_gradi([zona.BORGO])
    assert gradi[0] == pytest.approx((15.6772, 38.0745), abs=2e-3)
    assert zona.in_metri(gradi)[0] == pytest.approx(zona.BORGO, abs=0.02)
