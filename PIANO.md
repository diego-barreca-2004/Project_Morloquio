# Piano di ricerca

## La domanda

Una rete a cui una persona ha spiegato che cos'è un sentiero può trovare, in una zona che non ha mai visto, più chilometri percorribili a piedi di ogni mappa esistente?

La risposta esce da un esame con regole scritte adesso, prima di avere risultati. Può essere «vince», «perde», «non si sa ancora» oppure «più chilometri, ma troppi sbagliati».

## Che cosa conta come risultato

**Percorribile** vuol dire che un adulto con scarpe da trekking fa a piedi tutto il tratto, senza usare le mani e senza dover tagliare rami. Cancelli, divieti e proprietà private si annotano a parte: un tratto può essere percorribile ma vietato.

Avere più linee dei rivali non vale niente. Contano questi numeri, misurati sul posto in tratti estratti a sorte:

| Misura | Obiettivo |
|---|---|
| Chilometri percorribili di sentieri e piste, nostri meno quelli del rivale | sopra zero, compreso tutto il margine d'errore al 95% |
| Quota dei nostri chilometri che è davvero percorribile | almeno 90% |
| Chilometri percorribili che nessun'altra mappa mostra | si pubblica il numero |
| Chilometri percorribili che mancano a noi | si pubblica il numero |
| Ore di lavoro umano per ogni km² | si pubblica il numero, deve scendere a ogni giro |

Si vince contro un rivale solo se valgono insieme le prime due righe. Il confronto si fa con ogni rivale separatamente: OpenStreetMap, strade di Meta (Rapid), Microsoft, Google Maps, heatmap di Strava, Wikiloc, Komoot. Google Earth è una foto, non un elenco di sentieri, quindi il suo posto lo prende Google Maps.

## L'idea di partenza, controllata

| Idea | Esito |
|---|---|
| La rete non sa che cos'è un sentiero dall'alto: glielo spiega prima una persona | **Tenuta.** È la fase 1. Servono anche gli inganni e i riquadri vuoti, altrimenti la rete segna ogni solco |
| Nel LiDAR un sentiero è una linea curva con una cavità rispetto al terreno | **Confermata, con una precisazione.** La cavità va misurata rispetto al pendio e seguita lungo la linea: su 100 metri distingue una pista nota da una linea a caso 80 volte su 100, contro 69 se se ne guardano solo 6. Una cavità netta, con due sponde, di solito è un ruscello |
| Se la mappa non combacia con le altre, la rete ha sbagliato | **Cambiata.** Un sentiero in più è proprio quello che cerchiamo. Chi si corregge copiando i rivali non può batterli, e non può usarne i dati. La correzione viene dai disegni, dalle tracce GPS di chi le ha registrate e dai controlli sul posto |
| Le mappe dei rivali servono solo per il confronto | **Tenuta, e resa obbligatoria.** Il codice non le apre finché la nostra mappa non è congelata |
| Andare in un posto che si conosce prova poco | **Vero.** Per questo i posti li decide il sorteggio, in sei blocchi di 2 km sigillati dal primo giorno |
| Tutto in locale | **Tenuta.** Internet serve solo a scaricare LiDAR e foto |
| Come si controlla che i sentieri esistano su larga scala? | **Con un campione.** Nessuno può camminare tutto. Un centinaio di tratti a sorte per regione dice quanti chilometri sono veri, con il margine d'errore |

Limite da ricordare: i voli LiDAR sono del periodo 2008-2016. Mostrano com'è fatto il terreno, anche sotto gli alberi, ma non se oggi si passa. Per questo gli occhi della rete sono due, e il secondo è la foto del 2024.

## Le sei fasi

### Fase 1. Le lezioni (adesso)

Chi insegna disegna 20 riquadri: 10 dove conosce i sentieri, 10 decisi dal sorteggio. Sono circa 5 minuti a riquadro, quindi 1 ora e 40 in tutto. In ogni riquadro segna tutte le vie e tutto ciò che inganna. Un riquadro senza vie va bene: insegna dove non c'è niente.

Disegnare dal telefono è scomodo. Per questo, dove è possibile, un agente prepara le linee guardando solo la foto e il LiDAR, e chi insegna le conferma, le corregge o le toglie. Il prezzo è che chi conferma si fa influenzare: può accettare una linea che da solo non avrebbe disegnato, o non accorgersi di una che manca. Per misurarlo ogni linea ricorda se è nata da una proposta.

Almeno un giorno dopo ne ridisegna 4 da zero, senza rivedere né i vecchi disegni né le proposte. Così sappiamo quanto va d'accordo con sé stesso, che è il massimo che si può chiedere alla rete, e quanto pesano i suggerimenti.

**Si passa avanti quando** ci sono 20 riquadri finiti, con almeno 3 km di sentieri e piste e almeno 20 inganni. Se mancano, si aggiungono riquadri a 5 per volta.

### Fase 2. Il primo allievo

Tre candidati studiano le stesse lezioni e fanno la stessa prova, sempre su blocchi mai visti:

1. un metodo semplice che usa la cavità lungo la linea, senza rete neurale;
2. una rete piccola addestrata da zero, prima con un occhio e poi con due;
3. una rete aperta già addestrata su immagini generiche, a cui si insegna solo l'ultimo pezzo.

La regola del [Task 8](docs/superpowers/plans/2026-12-22-primo-allievo.md) parte da `semplice` e valuta nell'ordine `unet-terreno`, `unet-entrambi` e `dino`. Si cambia solo se il candidato supera quello in testa di almeno 3 punti di F1 medio sui tre semi e l'intervallo al 95% dello scarto è tutto sopra zero. Si ricampionano gli stessi riquadri a sorte per entrambi. La rete `unet-foto` serve solo a misurare quanto si perde dove manca il LiDAR.

**Si passa avanti quando** c'è una pagella che dice quanti chilometri trova ogni candidato, quanti sono giusti, quali errori fa e se con altre lezioni migliorerebbe ancora.

### Fase 3. Il ciclo automatico

A ogni giro il programma fa da solo: la rete sceglie i riquadri in cui è più incerta, chi insegna li disegna, poi vede che cosa avrebbe segnato la rete e corregge i propri errori, la rete ristudia e riceve una nuova pagella. Qui si disegna prima di vedere la proposta, perché la proposta viene dalla rete stessa: confermarla le insegnerebbe i suoi errori.

In questa fase si insegna anche la seconda domanda, «ci si passa ancora?». Le risposte vengono dai tratti percorsi di persona, dalle tracce GPS e da una prova generale dell'esame: 30 tratti a sorte da controllare sul posto nella zona delle lezioni, in una o due uscite.

Il modello linguistico locale serve solo a raggruppare e raccontare gli errori. I voti li danno regole fisse e numeri, le scelte le fanno chi insegna, Claude e i modelli di OpenAI.

**Si passa avanti quando** la rete va d'accordo con chi insegna quanto chi insegna va d'accordo con sé stesso, oppure quando due giri di fila migliorano meno di un punto. In più, nella prova generale almeno il 90% dei tratti proposti deve essere percorribile.

### Fase 4. L'esame

La mappa si congela, poi si aprono i rivali. Un centinaio di tratti di 100 metri, estratti a sorte, si controllano a piedi senza sapere chi li mostra. La stima è di sei giornate, una per blocco. Le regole complete sono in [docs/PROTOCOLLO.md](docs/PROTOCOLLO.md).

Cento controlli bastano: nelle simulazioni, un vantaggio vero di 4 km su 26 viene dimostrato quasi sempre, uno di 2 km circa 8 volte su 10.

**Si passa avanti quando** la mappa vince contro OpenStreetMap, Meta e Microsoft. Se perde o non si sa, si pubblica lo stesso, si torna alla fase 3 e il prossimo esame si fa in una zona nuova.

### Fase 5. L'Italia

Una regione per volta, partendo da paesaggi diversi: Appennino calabrese, un tratto di Alpi, una zona agricola di pianura. La foto AGEA copre tutto il Paese, il LiDAR no. La pagella della fase 2 dice quanto si perde con la sola foto, quindi dove la mappa può andare e dove deve tacere.

Ogni regione ha il suo piccolo esame: circa 100 tratti a sorte, anche con l'aiuto di chi cammina lì. Ogni via pubblicata porta la sua prova più forte:

1. proposta dalla rete;
2. visibile nella foto più recente;
3. percorsa da una traccia GPS con data, data con il consenso di chi l'ha registrata;
4. controllata sul posto, con data e foto.

**Si passa avanti quando** in tre regioni diverse almeno il 90% dei chilometri è percorribile.

### Fase 6. Il mondo

Si comincia dai Paesi che pubblicano LiDAR e foto aeree con licenza aperta. Candidati: Francia, Svizzera, Spagna, Inghilterra, Stati Uniti. Licenze e coperture si ricontrollano quando ci si arriva. Ogni Paese ripete la fase 5.

## Che cosa può andare storto

| Rischio | Che cosa facciamo |
|---|---|
| Il LiDAR mostra sentieri abbandonati | Decide la foto del 2024, poi il controllo sul posto |
| Gli alberi coprono i sentieri nella foto | Decide il LiDAR. La pagella separa bosco e terreno aperto |
| Troppo poche lezioni | La curva di apprendimento dice se altre lezioni aiutano, prima di chiederle |
| Chi insegna conosce solo certi posti | Metà dei riquadri è a sorte, e il voto onesto si legge su quelli |
| Il vantaggio è troppo piccolo per dimostrarlo | Il verdetto è «non si sa ancora», non «vince» |

## Decisioni ancora aperte

- La definizione di «percorribile» è una proposta: va confermata prima dell'esame.
- Google, Strava, Wikiloc e Komoot hanno regole d'uso severe. Il confronto a occhio resta interno. Prima di pubblicare quei numeri serve un permesso scritto o il parere di un legale.
