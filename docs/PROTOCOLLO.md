# Protocollo dell'esame

Scritto il 22 dicembre 2026, prima di addestrare qualunque rete. Si può cambiare solo prima di congelare la mappa, con un commit che spiega il motivo. I conti sono in [`morloquio/esame.py`](../morloquio/esame.py).

## Domanda e verdetto

Per ogni rivale R si stima, nella zona d'esame:

> D = km percorribili mostrati da noi − km percorribili mostrati da R

Il conto riguarda sentieri e piste, cioè le vie non asfaltate. Le strade asfaltate si riportano a parte.

| Verdetto | Quando |
|---|---|
| vince | tutto l'intervallo al 95% di D è sopra zero **e** almeno il 90% dei nostri km è percorribile |
| più chilometri, ma troppi sbagliati | l'intervallo è sopra zero, ma la quota percorribile è sotto il 90% |
| perde | tutto l'intervallo è sotto zero |
| non si sa ancora | negli altri casi |

Il risultato si pubblica qualunque sia.

## Zona

I blocchi B4, C5, E2, E3, E5, F2: 6 quadrati di 2 km, 328 riquadri coperti dal LiDAR, 20,5 km². Li ha scelti un sorteggio con seme fisso, due per ogni fascia di quota, a più di 1 km dal borgo che chi insegna conosce meglio.

Sono sigillati insieme a una fascia di 250 m intorno: niente lezioni, niente addestramento, niente scelta del modello o delle soglie, nessuno sguardo alle proposte della rete. Un esame si fa una volta sola. La versione successiva della rete vuole una zona nuova.

## Ordine delle operazioni

1. La rete finale disegna la mappa di tutta la zona d'esame. Ogni linea dice se è asfaltata oppure no.
2. `muro.congela` ne scrive l'impronta in `esame/sigillo.json`. Il commit su GitHub ne prova la data.
3. Solo ora si scaricano i rivali aperti: OpenStreetMap, Meta (Rapid), Microsoft. Si annota la data di ogni file.
4. Si costruisce l'elenco dei tratti e si estraggono quelli da controllare con `esame.estrai`.
5. Si va sul posto.
6. Si guardano a occhio le mappe chiuse.
7. Si calcola il verdetto con `esame.confronta` e `esame.confronta_a_occhio`.

## Elenco dei tratti

- Si uniscono le linee di tutte le mappe aperte. Linee a meno di 10 m l'una dall'altra e con la stessa direzione sono la stessa via.
- Ogni via si taglia agli incroci e poi ogni 100 m. Un avanzo sotto i 30 m si unisce al tratto vicino.
- Una mappa mostra un tratto se almeno il 70% della sua lunghezza sta entro 10 m da una linea di quella mappa.
- Di OpenStreetMap si prendono tutte le `highway` percorribili a piedi, comprese quelle con accesso privato.
- Si tolgono prima del sorteggio i tratti asfaltati secondo OpenStreetMap o secondo la nostra rete. Un tratto che sul posto risulta asfaltato vale zero per tutti.

## Sorteggio

100 tratti, almeno 15 per ognuno dei tre gruppi: solo nostri, solo di altri, comuni. L'elenco per il campo riporta solo numero e coordinate, in ordine mescolato. Non dice chi mostra il tratto.

## Sul posto

- Si percorrono i 100 m registrando la traccia GPS, con almeno una foto e la data.
- Esiti: `percorribile`, `non_percorribile`, `non_raggiunto`. Si annotano a parte ostacoli, fondo, cancelli e divieti.
- Percorribile: un adulto con scarpe da trekking lo fa tutto a piedi, senza usare le mani e senza dover tagliare rami. Nel dubbio non lo è.
- Se avvicinarsi è pericoloso o vietato, il tratto è `non_raggiunto`. Conta come sbagliato se è nostro e come giusto se è di un rivale.
- Una seconda persona ripete 10 tratti senza conoscere il primo esito. Si pubblica quante volte sono d'accordo.

## Mappe chiuse

Google Maps, heatmap di Strava, Wikiloc e Komoot le guarda una persona nel proprio browser. Niente programmi, niente schermate, niente coordinate, niente ricalchi. Si annotano solo due cose:

1. per ogni nostro tratto controllato sul posto: la mappa lo mostra, sì o no;
2. per 200 riquadri d'esame estratti a sorte: quanti metri di sentieri e piste mostra che noi non mostriamo.

Quei metri si contano tutti come percorribili, e nel dubbio la risposta è a favore del rivale. A 30 secondi per riquadro è circa 1 ora e 40 per mappa. Per Strava conta una linea continua riconoscibile, non un punto isolato.

I numeri restano interni finché non c'è un permesso scritto o il parere di un legale.

## Il conto

Dentro ogni gruppo la quota percorribile viene dal campione, pesata sui metri, e si moltiplica per i chilometri del gruppo. Dove le due mappe mostrano lo stesso tratto la differenza è zero e non aggiunge incertezza. Un campione tutto giusto non diventa una certezza: la varianza ha un minimo alla Agresti-Coull. Su 500 esami simulati l'intervallo contiene il valore vero circa 95 volte su 100, e la prova automatica lo ricontrolla.

Quanto è probabile dimostrare un vantaggio vero, con le ipotesi scritte in [`ricerca/potenza_esame.py`](../ricerca/potenza_esame.py) (rivale con 26 km):

| Tratti controllati | 4 km in più, mappa aperta | 4 km in più, mappa chiusa | 2 km in più, mappa aperta | 2 km in più, mappa chiusa |
|---|---|---|---|---|
| 60 | 95% | 78% | 70% | 24% |
| 100 | 100% | 96% | 82% | 42% |
| 150 | 100% | 99% | 96% | 54% |

Quando le due mappe sono quasi alla pari, una vittoria falsa esce in circa 1 esame su 100. Il numero dei controlli si decide prima di uscire, 100 oppure 150, e non si allunga dopo aver visto gli esiti.
