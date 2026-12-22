"""Quanti controlli sul posto servono? Simula l'esame con le stesse formule di `morloquio.esame`.

La zona finta è grande come quella vera: 328 riquadri, circa 26 km di sentieri e piste già su una
mappa rivale. Le altre cifre sono ipotesi: servono a scegliere quanti controlli fare.
"""

import random

from morloquio.esame import NOI, Tratto, confronta, confronta_a_occhio, estrai

GIRI = 400
RIVALE = "osm"
RIQUADRI = 328
GUARDATI = 200
# chilometri mostrati e quota percorribile: solo noi, solo loro, entrambi
IPOTESI = {
    "4 km in più": ((10, 0.85), (5, 0.90), (21, 0.96)),
    "2 km in più": ((7.6, 0.85), (5, 0.90), (21, 0.96)),
    "pari": ((5.3, 0.85), (5, 0.90), (21, 0.96)),
}


def zona(parti, caso):
    gruppi = ({NOI}, {RIVALE}, {NOI, RIVALE})
    for mappe, (km, quota) in zip(gruppi, parti, strict=True):
        for k in range(round(km * 10)):
            nome = f"{'+'.join(sorted(mappe))}-{k}"
            yield nome, frozenset(mappe), caso.random() < quota


def esame(parti, quanti, caso):
    elenco = list(zona(parti, caso))
    scelti = set(estrai([Tratto(n, 100, m) for n, m, _ in elenco], quanti, str(caso.random())))
    esiti = {True: "percorribile", False: "non_percorribile"}
    tratti = [Tratto(n, 100, m, esiti[b] if n in scelti else None) for n, m, b in elenco]
    reale = sum(b * ((NOI in m) - (RIVALE in m)) for _, m, b in elenco) / 10
    aperta = confronta(tratti, RIVALE).differenza

    mostra = {n: RIVALE in m for n, m, _ in elenco if n in scelti and NOI in m}
    metri = [0.0] * RIQUADRI
    for _, mappe, _ in elenco:
        if NOI not in mappe:
            metri[caso.randrange(RIQUADRI)] += 100
    guardati = caso.sample(metri, GUARDATI)
    chiusa = confronta_a_occhio(tratti, mostra, guardati, RIQUADRI).differenza
    piu_severo = (sum(NOI in m and RIVALE not in m and b for _, m, b in elenco)) / 10
    return aperta, reale, chiusa, piu_severo - sum(metri) / 1000


def main():
    print("ipotesi, controlli: vittorie, vittorie false, margine, intervalli con dentro il vero")
    print(f"a sinistra una mappa aperta, a destra una chiusa guardata in {GUARDATI} riquadri")
    for nome, parti in IPOTESI.items():
        for quanti in (60, 100, 150):
            caso = random.Random(f"{nome}{quanti}")
            prove = [esame(parti, quanti, caso) for _ in range(GIRI)]
            riga = []
            for i in (0, 2):
                vinte = sum(p[i].minimo > 0 for p in prove) / GIRI
                false = sum(p[i].minimo > 0 >= p[i + 1] for p in prove) / GIRI
                margine = sum(p[i].massimo - p[i].minimo for p in prove) / 2 / GIRI
                giusti = sum(p[i].minimo <= p[i + 1] <= p[i].massimo for p in prove) / GIRI
                riga.append(f"{vinte:4.0%} {false:4.1%} ±{margine:.1f} km {giusti:4.0%}")
            print(f"{nome:18} {quanti:4}: {' | '.join(riga)}")


if __name__ == "__main__":
    main()
