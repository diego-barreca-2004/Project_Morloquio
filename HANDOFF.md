# Handoff, 22 dicembre 2026

**Stato:** fase 1 di 6. Il tavolo delle lezioni è pronto, sul computer e su un sito protetto, e cinque riquadri già disegnati da un agente aspettano la conferma. Non c'è ancora nessuna lezione e nessuna rete.

**Prossimo passo dell'agente:** Task 1 di [docs/superpowers/plans/2026-12-22-primo-allievo.md](docs/superpowers/plans/2026-12-22-primo-allievo.md), poi in ordine fino al Task 5. Si costruiscono con dati finti e non aspettano nessuno.

**Prossimo passo di chi insegna, in parallelo:** aprire il link personale in `privato/sito.txt` e confermare i cinque riquadri proposti. È una prova: se il metodo va bene se ne preparano altri cinque a sorte. I 10 riquadri di posti che conosce li sceglie chi insegna. Le lezioni arrivano qui con `uv run morloquio ritira`.

## Che cosa funziona, provato

- **Pagina delle lezioni.** Disegno con mouse e tastiera, scheda, riquadri scelti e a sorte, tracce GPX, bozza ritrovata dopo una chiusura, esportazione, zona d'esame chiusa, telefono, ingrandimento al 200%.
- **Sito delle lezioni.** La stessa pagina online, provata dal vivo: ingresso con il link personale, sei salvataggi insieme senza perdite, risposta persa e ripetuta senza doppioni, disegno con le dita, ritiro sul computer.
- **Proposte da confermare.** Un tocco conferma il riquadro e porta al successivo. Ogni linea si può correggere o togliere, le vie che mancano si disegnano. Finché non sono confermate non contano. Come si preparano: [AGENTS.md](AGENTS.md).
- **Dati.** Mosaici LiDAR a 1 m per 1.168 riquadri. Foto 2024 mostrata a pezzi e tenuta in cache.
- **Muro.** Il programma scarica solo dalle fonti della rete e apre i rivali solo a mappa congelata.
- **Esame.** Sorteggio, stima e verdetto, con intervalli controllati da 500 esami simulati a ogni giro di prove.
- **Misure.** La cavità rispetto al pendio funziona se seguita lungo la linea. Numeri in [docs/DATI.md](docs/DATI.md).

## Decisioni già prese

| Decisione | Perché |
|---|---|
| Si ricomincia da zero, senza riusare reti o esempi precedenti | Avevano imparato da OpenStreetMap, che ora è un rivale |
| Si insegnano riquadri interi, non singoli sentieri | La rete deve sapere anche dove non c'è niente |
| Metà dei riquadri a sorte | Chi insegna sceglierebbe solo i posti che conosce |
| Due occhi, LiDAR e foto 2024 | Il LiDAR vede sotto gli alberi ma è del 2008-2016. La foto dice com'è adesso |
| La zona d'esame ha una fascia di 250 m intorno | La rete guarda anche accanto al punto che giudica |
| 100 tratti sul posto, estratti a sorte dove le mappe non sono d'accordo | Con riquadri a sorte ne servirebbero molti di più, e due su tre sarebbero vuoti |
| Nel dubbio il punto va al rivale | Così una vittoria regge anche davanti a chi non ci crede |
| Un agente disegna, chi insegna conferma | Disegnare dal telefono è scomodo. Ogni linea ricorda se è nata da una proposta, così si misura quanto influenza |
| Il modello linguistico locale fa lavori ripetuti, non decide | Decidono chi insegna, Claude e i modelli di OpenAI, e i voti li danno regole fisse |

## Che cosa manca

1. Le lezioni.
2. I GeoTIFF della foto 2024, da chiedere al geoportale (serve una persona, istruzioni in [docs/DATI.md](docs/DATI.md)). Servono dal Task 6.
3. Il ripasso alla cieca nella pagina (Task 2).
4. Tutto il resto delle fasi 2-6.

## Trappole già incontrate

- `GoogleMapsCompatible` nell'indirizzo delle foto AGEA è il nome della griglia, non un servizio di Google.
- Il sito del ministero blocca i browser automatici. Un client HTTP semplice funziona.
- Una cavità netta con due sponde è quasi sempre acqua. Va usata quella rispetto al pendio.
- Il primo sorteggio dell'esame aveva preso un blocco a 420 m dal borgo. Ora vale la distanza minima di 1 km. Il sorteggio non si rifà.
- Su Vercel rasterio non parte, perché manca `libexpat`. Le conversioni di `zona` usano pyproj, con gli stessi risultati.
- La pagina vieta `eval`: nelle prove con Playwright si usa `expect`, non `wait_for_function`.
- `tests/test_pagina.py` si salta da sola se manca il browser: `uv run playwright install chromium`.

## Da confermare con chi insegna, prima dell'esame

- La definizione di «percorribile» in [PIANO.md](PIANO.md).
- Quante giornate sul posto sono possibili: 100 tratti ne chiedono circa sei.
