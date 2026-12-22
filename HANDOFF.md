# Handoff, 22 dicembre 2026

**Stato.** Fase 1 di 6. Il tavolo delle lezioni è pronto, sul computer e su un sito protetto, e trenta riquadri già disegnati da un agente aspettano la conferma: venticinque a sorte e cinque scelti perché si vedono sentieri e piste. Del [piano del primo allievo](docs/superpowers/plans/2026-12-22-primo-allievo.md) sono pronti i Task 1, 3, 4 e 5. Il candidato `semplice` usa solo il LiDAR. Finora lo studio è stato provato su dati finti: non c'è ancora nessuna lezione confermata e nessun voto su sentieri reali.

**Prossimo passo dell'agente.** Task 2, il ripasso alla cieca. Si può sviluppare con un quaderno finto mentre arrivano le lezioni.

**Per chi insegna.** Aprire il link personale in `privato/sito.txt` e confermare i riquadri proposti, nell'ordine in cui il sito li mostra. I primi dieci sono a sorte e stanno in otto blocchi diversi: una volta confermati bastano per la prima pagella vera. I cinque dopo (E4-45, E4-46, D3-58, C2-62, D4-9) li ha scelti l'agente, non chi insegna: si possono scartare. Seguono altri quindici a sorte, che si confermano quando si vuole. Restano da disegnare cinque riquadri in posti che chi insegna conosce. Poi `uv run morloquio ritira` e `uv run morloquio studia --candidati semplice`. L'obiettivo della [fase 1](PIANO.md) resta di 20 riquadri, metà a sorte.

## Come provare il primo allievo

- **Dati finti.** `uv run pytest -q tests/test_pagella.py tests/test_esempi.py tests/test_vie.py tests/test_studio.py`. Le prove coprono riquadri vuoti, vie sul bordo, buchi nel LiDAR, incroci e ripetibilità della pagella. Per tutte le prove usa `uv run pytest -q`.
- **Lezioni vere.** `uv run morloquio studia --candidati semplice` richiede i mosaici in `data/pronti/` e almeno 10 riquadri finiti in almeno 5 blocchi nel quaderno locale. È il minimo tecnico del Task 5. Lo studio esclude i blocchi di prova e i riquadri adiacenti a quelli di prova, anche in diagonale. Maschera anche una fascia larga quanto il contorno lungo il confine dei blocchi esclusi. Le stesse regole valgono per la divisione interna usata per scegliere la soglia.
- **Risultati.** In `runs/AAAA-MM-GG-HHMM/`, leggi prima i riquadri sorteggiati di `pagella.md`. Gli intervalli al 95% derivano dal ricampionamento dei riquadri. `pagella.json` conserva anche le divisioni e le soglie. Entrambi riportano seme, versione del codice e impronta delle lezioni. Il voto misura l'accordo con i disegni. Per sapere dove si passa serve il controllo sul posto.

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

1. Completare la raccolta e valutare il primo candidato sulle lezioni vere.
2. I GeoTIFF della foto 2024, da chiedere al geoportale (serve una persona, istruzioni in [docs/DATI.md](docs/DATI.md)). Servono dal Task 6.
3. Il ripasso alla cieca nella pagina (Task 2).
4. Le reti, la curva di apprendimento e la scelta del candidato (Task 7 e 8), poi le fasi successive.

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
