import pytest

from morloquio.gpx import leggi

GPX = """<?xml version="1.0" encoding="UTF-8"?>
<gpx version="1.1" xmlns="http://www.topografix.com/GPX/1/1"><trk><name>Giro al borgo</name>
<trkseg>
<trkpt lat="38.0756" lon="15.6777"><ele>130</ele><time>2026-05-03T07:10:00Z</time></trkpt>
<trkpt lat="38.0760" lon="15.6780"><time>2026-05-03T07:11:00Z</time></trkpt>
</trkseg><trkseg><trkpt lat="38.08" lon="15.68"/><trkpt lat="38.081" lon="15.681"/></trkseg>
<trkseg><trkpt lat="38.08" lon="15.68"/></trkseg></trk></gpx>"""


def test_legge_nome_data_e_tratti():
    nome, inizio, linee = leggi(GPX.encode(), "file.gpx")
    assert (nome, inizio) == ("Giro al borgo", "2026-05-03")
    assert linee == [[[15.6777, 38.0756], [15.678, 38.076]], [[15.68, 38.08], [15.681, 38.081]]]


def test_senza_nome_ne_data():
    testo = GPX.replace("<name>Giro al borgo</name>", "").replace("time>", "desc>")
    assert leggi(testo.encode(), "corsa.gpx")[:2] == ("corsa.gpx", "")


@pytest.mark.parametrize(
    "contenuto",
    [
        b"",
        b"non xml",
        b"<gpx/>",
        b'<!DOCTYPE gpx [<!ENTITY a "b">]><gpx>&a;</gpx>',
        b'<kml xmlns="http://www.opengis.net/kml/2.2"/>',
        GPX.replace("38.0760", "nord").encode(),
        GPX.replace("38.0760", "nan").encode(),
        GPX.replace("38.0760", "91").encode(),
        GPX.replace("38.0756", "", 1).encode(),
    ],
)
def test_file_sbagliati(contenuto):
    with pytest.raises(ValueError):
        leggi(contenuto, "x.gpx")


def test_una_traccia_fitta_si_alleggerisce():
    """Un punto al secondo pesa troppo per il sito: ne basta uno ogni 3 metri."""
    punti = "".join(f'<trkpt lat="{38 + i * 5e-6:.7f}" lon="15.6"/>' for i in range(201))
    testo = f"<gpx><trk><trkseg>{punti}</trkseg></trk></gpx>"
    ((linea,),) = [leggi(testo.encode(), "a.gpx")[2]]
    assert linea[0] == [15.6, 38.0] and linea[-1] == [15.6, 38.001]
    assert 30 <= len(linea) <= 40
