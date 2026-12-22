"use strict";

const VIE = ["sentiero", "sterrata", "asfalto"];
const TIPI = {
  sentiero: { nome: "Sentiero", spiega: "ci passa una persona", colore: "#ff7d1f", spessore: 4, tratteggio: "9 7" },
  sterrata: { nome: "Pista o strada sterrata", spiega: "ci passa un trattore", colore: "#ff7d1f", spessore: 5 },
  asfalto: { nome: "Strada asfaltata", spiega: "", colore: "#ffe9d6", spessore: 6 },
  fosso: { nome: "Fosso o ruscello", spiega: "inganna: è un solco d'acqua", colore: "#5fd3f3", spessore: 4 },
  muretto: { nome: "Muretto o terrazza", spiega: "inganna: è un bordo di campo", colore: "#5fd3f3", spessore: 4, tratteggio: "2 7" },
  altro: { nome: "Altro che inganna", spiega: "aratura, taglio, cavo elettrico", colore: "#5fd3f3", spessore: 4, tratteggio: "12 6 2 6" },
  incerto: { nome: "Non so", spiega: "", colore: "#ffffff", spessore: 4, tratteggio: "4 7" },
};
const TOLTA = { colore: "#ffffff", spessore: 2, tratteggio: "1 7" };
const FONTI = { visto: "visto sulla mappa", passato: "percorso di persona", riferito: "riferito da chi lo conosce" };
const PASSA = { si: "Ci si passa a piedi.", no: "Non ci si passa a piedi.", non_so: "" };
const BOZZA = "morloquio-bozza", CORREZIONI = "morloquio-correzioni";
const NON_RISPONDE = ["127.0.0.1", "localhost"].includes(location.hostname)
  ? "Il programma non risponde. Riapri le lezioni dal terminale: il disegno resta qui."
  : "Il sito non risponde. Controlla la connessione e riprova: il disegno resta qui.";

const ui = Object.fromEntries([...document.querySelectorAll("[id]")].map((el) => [el.id, el]));
const metri = (m) => (m < 1000 ? `${Math.round(m)} m` : `${(m / 1000).toFixed(2).replace(".", ",")} km`);
const ricordo = (che) => {
  try { return JSON.parse(localStorage.getItem(che)) ?? {}; } catch { return {}; }
};
const ricorda = (che, dati) => {
  try {
    if (dati) localStorage.setItem(che, JSON.stringify(dati));
    else localStorage.removeItem(che);
  } catch { /* senza memoria del browser tutto vive solo in questa pagina */ }
};

// Il disegno ha un nome suo da quando nasce: se la risposta si perde e si salva di nuovo, resta uno solo.
let zona, stato, modo = "guarda", nome = null, punti = [], scelta = null, nascoste = false;
const corrette = ricordo(CORREZIONI); // linea proposta: tipo scelto qui, oppure null se va tolta

const mappa = L.map("mappa", { zoomControl: false, doubleClickZoom: false, minZoom: 12, maxZoom: 20,
  zoomSnap: 0.5, renderer: L.canvas({ tolerance: 10 }) }); // un dito non prende una linea di 4 punti
L.control.zoom({ zoomInTitle: "Ingrandisci", zoomOutTitle: "Rimpicciolisci" }).addTo(mappa);
L.control.scale({ imperial: false, position: "topright" }).addTo(mappa);
mappa.attributionControl.setPrefix(false);
// La foto arriva direttamente da AGEA. Il velo sulla mappa non basta a evitare il download.
const Foto = L.TileLayer.extend({
  _isValidTile(posto) {
    if (!L.TileLayer.prototype._isValidTile.call(this, posto)) return false;
    const bordo = this._tileCoordsToBounds(posto);
    return !zona.esame.some((b) => bordo.intersects(L.latLngBounds(b.bordo)));
  }
});
const foto = new Foto("", { maxNativeZoom: 18, maxZoom: 20, attribution: "Foto © AGEA 2024, CC BY 4.0" });
const rilievo = L.tileLayer("", { maxNativeZoom: 17, maxZoom: 20, opacity: 0, attribution: "Rilievo LiDAR © MASE, CC BY 4.0" });
foto.on("tileerror", () => dici("La foto non arriva dal geoportale AGEA. Controlla la connessione, poi sposta la mappa.", true));

const griglia = L.layerGroup(), finiti = L.layerGroup().addTo(mappa), tracce = L.layerGroup().addTo(mappa);
const linee = L.layerGroup().addTo(mappa), proposte = L.layerGroup().addTo(mappa), evidenza = L.layerGroup().addTo(mappa), disegno = L.layerGroup().addTo(mappa);

function dici(testo, errore = false) {
  ui.messaggio.textContent = testo;
  ui.messaggio.classList.toggle("errore", errore);
}

async function chiedi(indirizzo, dati, testate) {
  const opzioni = dati ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(dati) } : { headers: testate };
  let risposta;
  try {
    risposta = await fetch(indirizzo, opzioni);
  } catch {
    throw Error(NON_RISPONDE);
  }
  const corpo = await risposta.json().catch(() => null);
  if (risposta.status === 413) throw Error(corpo?.errore ?? "Il file è troppo grande.");
  if (!risposta.ok || !corpo) throw Error(corpo?.errore ?? NON_RISPONDE);
  return corpo;
}

async function aggiorna(indirizzo, dati) {
  const prima = stato?.ripasso;
  stato = await chiedi(indirizzo, dati);
  if (prima !== stato.ripasso) scelta = null;
  mostraStato();
  if (stato.ripasso && prima !== stato.ripasso) inquadra(daRipassare().bordo, 18);
}

function tratta(coordinate, tipo, gruppo) {
  const { colore, spessore, tratteggio } = TIPI[tipo] ?? TOLTA;
  L.polyline(coordinate, { color: "#17211c", weight: spessore + 3, opacity: 0.75, interactive: false }).addTo(gruppo);
  return L.polyline(coordinate, { color: colore, weight: spessore, dashArray: tratteggio, bubblingMouseEvents: false }).addTo(gruppo);
}

// Una via nuova spesso parte da una già segnata: mentre si disegna, quella sotto non ferma il punto.
const tocca = (linea, nuova) => linea.on("click", (e) => (modo === "disegna" ? aggiungi(e.latlng) : modo === "guarda" && scegli(nuova))).on("dblclick", finisci);

const girate = (lista) => lista.map(([a, b]) => [b, a]);
const quante = (n) => (n === 1 ? "1 linea" : `${n} linee`);
const daControllare = (riquadro) => stato.proposte.filter((p) => p.riquadro === riquadro);
const tipoDi = (p) => (p.id in corrette ? corrette[p.id] : p.tipo);
const daRipassare = () => zona.riquadri.find((r) => r.id === stato.ripasso);
const bozzaDelGiro = () => stato.ripasso ? BOZZA + "-" + stato.ripasso : BOZZA;
const giro = () => stato.ripasso ? { giro: 2, riquadro: stato.ripasso } : {};

function mostraStato() {
  for (const gruppo of [linee, finiti, tracce]) gruppo.clearLayers();
  for (const t of stato.tracce) for (const linea of t.linee) L.polyline(girate(linea), { color: "#ffffff", weight: 2, dashArray: "1 6", interactive: false }).addTo(tracce);
  for (const r of zona.riquadri) {
    if (stato.ripasso) {
      if (r.id === stato.ripasso) L.polygon(r.bordo, { color: "#ff7d1f", weight: 3, fill: false, interactive: false }).addTo(finiti);
      continue;
    }
    if (!(r.id in stato.completi)) continue;
    L.polygon(r.bordo, { color: "#ffffff", weight: 2, fill: false, interactive: false })
      .bindTooltip(`${r.id} finito`, { permanent: true, direction: "center", className: "nome" }).addTo(finiti);
  }
  for (const t of stato.tratti) {
    tocca(tratta(girate(t.punti), t.tipo, linee), { tratto: t.id });
  }
  mostraProposte();
  const modi = Object.values(stato.completi), conta = (m) => modi.filter((x) => x === m).length;
  ui.avanzamento.textContent = `Riquadri finiti: ${conta("scelto")} di ${zona.obiettivo.scelto} scelti da te, ${conta("sorteggiato")} di ${zona.obiettivo.sorteggiato} a caso.`;
  ui.acaso.disabled = !stato.prossimo;
  ui.acaso.hidden = ui.gpx.parentElement.hidden = ui.esporta.hidden = !!stato.ripasso;
  ui.ripassa.hidden = !stato.da_ripassare;
  ui.ripasso.hidden = ui["fine-ripasso"].hidden = !stato.ripasso;
  ui["nome-ripasso"].textContent = stato.ripasso ? `Ripasso di ${stato.ripasso}` : "";
  ui.tracce.replaceChildren(...stato.tracce.map((t) => {
    const riga = document.createElement("li"), nome = document.createElement("span"), togli = document.createElement("button");
    nome.textContent = [t.nome, t.inizio].filter(Boolean).join(", ");
    togli.type = "button"; togli.className = "tenue"; togli.textContent = "Togli";
    togli.setAttribute("aria-label", `Togli la traccia ${t.nome}`);
    togli.onclick = () => aggiorna("/traccia/togli", { id: t.id }).catch((e) => dici(e.message, true));
    riga.append(nome, togli);
    return riga;
  }));
  mostraScelta();
}

function mostraProposte() {
  proposte.clearLayers();
  for (const p of stato.proposte) tocca(tratta(girate(p.punti), tipoDi(p), proposte), { riquadro: p.riquadro, proposta: p.id });
  const pronti = new Set(stato.proposte.map((p) => p.riquadro));
  ui.controlla.textContent = pronti.size === 1 ? "Controlla l'ultimo riquadro" : `Controlla i riquadri pronti (${pronti.size})`;
  ui.disegna.classList.toggle("primo", !pronti.size);
}

function nascondi(si) {
  nascoste = si;
  for (const gruppo of [linee, proposte, evidenza]) si ? gruppo.remove() : gruppo.addTo(mappa);
  ui.nascondi.textContent = si ? "Mostra le linee" : "Nascondi le linee";
}

function inquadra(coordinate, maxZoom) {
  const spazio = stato.ripasso ? { paddingTopLeft: [12, 16], paddingBottomRight: [12, 116] } : { paddingBottomRight: [0, 100] };
  mappa.fitBounds(coordinate, { maxZoom, ...spazio }); // sotto c'è il cursore della foto
}

function controlla() {
  const [prima] = stato.proposte;
  if (!prima) return;
  inquadra(zona.riquadri.find((r) => r.id === prima.riquadro).bordo, 18);
  scegli({ riquadro: prima.riquadro });
}

async function conferma(riquadro) {
  const mie = daControllare(riquadro);
  ui["azione-scelto"].disabled = true;
  try {
    await aggiorna("/proposte/conferma", { riquadro, tipi: Object.fromEntries(mie.map((p) => [p.id, tipoDi(p)])) });
    for (const p of mie) delete corrette[p.id];
    ricorda(CORREZIONI, Object.keys(corrette).length ? corrette : null);
    controlla();
    dici(`Riquadro ${riquadro} finito.${stato.proposte.length ? "" : " Non ce ne sono altri da controllare."}`);
  } catch (e) {
    dici(e.message, true);
  } finally {
    ui["azione-scelto"].disabled = false;
  }
}

function mostraRiquadroProposto(riquadro, mie) {
  const tolte = mie.filter((p) => tipoDi(p) === null).length, incerte = mie.filter((p) => tipoDi(p) === "incerto").length;
  L.polygon(riquadro.bordo, { color: "#ff7d1f", weight: 3, fill: false, interactive: false }).addTo(evidenza);
  ui["nome-scelto"].textContent = `Riquadro ${riquadro.id}`;
  ui["testo-scelto"].textContent = ["Arancione: sentieri e piste. Azzurro: inganni.",
    incerte && `Bianco a tratti: non so, ${quante(incerte)}.`,
    "Tocca una linea per correggerla, disegna le vie che mancano, poi conferma."].filter(Boolean).join(" ");
  ui["azione-scelto"].textContent = `Conferma ${quante(mie.length - tolte)}${tolte ? `, togline ${tolte}` : ""}`;
  ui["azione-scelto"].onclick = () => conferma(riquadro.id);
  ui.passo.textContent = "Una per una";
  ui.passo.onclick = () => guarda(mie[0]);
}

function guarda(p) {
  inquadra(girate(p.punti), 19);
  scegli({ riquadro: p.riquadro, proposta: p.id });
}

function mostraProposta(riquadro, mie, p) {
  const quale = mie.indexOf(p), dopo = mie[quale + 1];
  const torna = () => { inquadra(riquadro.bordo, 18); scegli({ riquadro: riquadro.id }); };
  L.polyline(girate(p.punti), { color: "#ffffff", weight: 13, opacity: 0.55, interactive: false }).addTo(evidenza);
  ui["nome-scelto"].textContent = `Linea ${quale + 1} di ${mie.length}`;
  ui["testo-scelto"].textContent = "Se la risposta qui sotto è sbagliata, cambiala.";
  ui["tipo-proposta"].value = tipoDi(p) ?? "";
  ui["tipo-proposta"].onchange = () => {
    corrette[p.id] = ui["tipo-proposta"].value || null;
    ricorda(CORREZIONI, corrette);
    mostraProposte();
  };
  ui["azione-scelto"].textContent = dopo ? "Avanti" : "Fatto";
  ui["azione-scelto"].onclick = dopo ? () => guarda(dopo) : torna;
  ui.passo.textContent = "Torna al riquadro";
  ui.passo.onclick = torna;
}

function dentro(bordo, { lat, lng }) {
  let esito = false;
  for (let i = 0, j = 3; i < 4; j = i++) {
    const [ay, ax] = bordo[i], [by, bx] = bordo[j];
    if (ay > lat !== by > lat && lng < ((bx - ax) * (lat - ay)) / (by - ay) + ax) esito = !esito;
  }
  return esito;
}

function scegli(nuova) {
  scelta = nuova;
  dici("");
  mostraScelta();
}

function mostraScelta() {
  evidenza.clearLayers();
  const tratto = scelta?.tratto && stato.tratti.find((t) => t.id === scelta.tratto);
  const riquadro = scelta?.riquadro && zona.riquadri.find((r) => r.id === scelta.riquadro);
  const mie = riquadro ? daControllare(riquadro.id) : [], proposta = mie.find((p) => p.id === scelta.proposta);
  ui.scelto.hidden = modo !== "guarda" || !(tratto || riquadro);
  ui.correggi.hidden = !proposta;
  ui.giro.hidden = !mie.length;
  ui.controlla.hidden = mie.length > 0 || !stato.proposte.length;
  ui["azione-scelto"].classList.toggle("primo", mie.length > 0);
  if (nascoste && !mie.length) nascondi(false);
  if (proposta) return mostraProposta(riquadro, mie, proposta);
  if (mie.length) return mostraRiquadroProposto(riquadro, mie);
  if (tratto) {
    L.polyline(girate(tratto.punti), { color: "#ffffff", weight: 13, opacity: 0.55, interactive: false }).addTo(evidenza);
    ui["nome-scelto"].textContent = TIPI[tratto.tipo].nome;
    ui["testo-scelto"].textContent = [`${metri(tratto.metri)}, ${FONTI[tratto.fonte]}${tratto.quando && ` (${tratto.quando})`}.`, PASSA[tratto.percorribile], tratto.nota].filter(Boolean).join(" ");
    ui["azione-scelto"].textContent = "Togli questo tratto";
    ui["azione-scelto"].onclick = () => fai("/tratto/ritira", { id: tratto.id, ...giro() }, "Tratto tolto.");
  } else if (riquadro) {
    const finito = riquadro.id in stato.completi;
    L.polygon(riquadro.bordo, { color: "#ff7d1f", weight: 3, fill: false, interactive: false }).addTo(evidenza);
    ui["nome-scelto"].textContent = `Riquadro ${riquadro.id}`;
    ui["testo-scelto"].textContent = finito
      ? "È finito: la rete lo userà per intero."
      : "Hai segnato tutte le vie e gli inganni che vedi qui dentro? Se non c'è niente, è finito lo stesso.";
    ui["azione-scelto"].textContent = finito ? "Riapri il riquadro" : "È finito";
    ui["azione-scelto"].onclick = () => fai("/riquadro", { id: riquadro.id, completo: !finito }, finito ? "Riquadro riaperto." : `Riquadro ${riquadro.id} finito.`);
  }
}

async function fai(indirizzo, dati, messaggio) {
  try {
    await aggiorna(indirizzo, dati);
    dici(messaggio);
  } catch (e) {
    dici(e.message, true);
  }
}

function passa(nuovo) {
  modo = nuovo;
  ui.guarda.hidden = modo !== "guarda";
  ui.disegno.hidden = ui.mirino.hidden = modo !== "disegna";
  ui.scheda.hidden = modo !== "descrivi";
  ui.mappa.classList.toggle("disegna", modo === "disegna");
  mostraDisegno();
  mostraScelta();
}

const lunghezza = () => punti.slice(1).reduce((m, p, i) => m + mappa.distance(punti[i], p), 0);

function mostraDisegno() {
  disegno.clearLayers();
  if (punti.length > 1) tratta(punti, ui.scheda.elements.tipo?.value || "sentiero", disegno);
  if (modo === "disegna") for (const p of punti) L.circleMarker(p, { radius: 4, color: "#17211c", weight: 1.5, fillColor: "#fff", fillOpacity: 1, interactive: false }).addTo(disegno);
  ui.metri.textContent = metri(lunghezza());
  ui.fine.disabled = lunghezza() < 5;
  ui.indietro.disabled = !punti.length;
  ricorda(bozzaDelGiro(), punti.length ? { nome, punti } : null);
}

function aggiungi(posto) {
  const p = [Number(posto.lat.toFixed(7)), Number(posto.lng.toFixed(7))];
  if (zona.esame.some((b) => dentro(b.bordo, posto))) return dici("Questa zona è sigillata per l'esame. Ferma la linea al bordo.", true);
  if (stato.ripasso && !dentro(daRipassare().bordo, posto)) return dici("Disegna dentro il riquadro arancione.", true);
  if (!zona.riquadri.some((r) => dentro(r.bordo, posto))) return dici("Sei fuori dalla zona di lavoro.", true);
  if (punti.length && mappa.distance(punti.at(-1), p) < 0.5) return;
  dici("");
  punti.push(p);
  mostraDisegno();
}

function finisci() {
  if (modo !== "disegna" || lunghezza() < 5) return;
  ui.scheda.reset();
  regola();
  passa("descrivi");
  ui.scheda.elements.tipo[0].focus();
}

function annulla() {
  punti = [];
  dici("");
  passa("guarda");
}

function regola() {
  const { tipo, fonte } = ui.scheda.elements, saputo = fonte.value !== "visto";
  ui.data.hidden = fonte.value !== "passato";
  ui.passaggio.hidden = !(saputo && VIE.includes(tipo.value));
  mostraDisegno();
}

async function salva(evento) {
  evento.preventDefault();
  const campi = ui.scheda.elements;
  if (!campi.tipo.value) return dici("Scegli che cos'è.", true);
  ui.salva.disabled = true;
  try {
    await aggiorna("/tratto", {
      id: nome,
      ...giro(),
      tipo: campi.tipo.value,
      fonte: campi.fonte.value,
      quando: ui.data.hidden ? "" : campi.quando.value,
      percorribile: ui.passaggio.hidden ? "non_so" : campi.percorribile.value,
      nota: campi.nota.value.trim(),
      punti: girate(punti),
    });
    punti = [];
    passa("guarda");
    dici("Salvato.");
    ui.disegna.focus();
  } catch (e) {
    dici(e.message, true);
  } finally {
    ui.salva.disabled = false;
  }
}

// Battito, cadenza e altri dati del corpo: non servono e non devono uscire dal telefono.
const senzaExtra = (testo) => testo.replace(/<extensions>[^]*?<\/extensions>/g, "");

function mescola(valore) {
  ui.misto.value = valore;
  rilievo.setOpacity(valore / 100);
  ui.foto.setAttribute("aria-pressed", valore < 50);
  ui.rilievo.setAttribute("aria-pressed", valore >= 50);
}

function mostraGriglia() {
  if (mappa.getZoom() >= 15) griglia.addTo(mappa);
  else griglia.remove();
}

for (const [valore, t] of Object.entries(TIPI)) {
  const riga = document.createElement("label");
  riga.innerHTML = `<input type="radio" name="tipo" value="${valore}"><svg viewBox="0 0 54 26" aria-hidden="true"><path d="M5 19C17 19 17 7 27 7S38 17 50 12" fill="none" stroke="${t.colore}" stroke-width="${t.spessore}" stroke-dasharray="${t.tratteggio ?? ""}"/></svg><span></span>`;
  riga.lastChild.textContent = t.nome;
  if (t.spiega) riga.lastChild.append(Object.assign(document.createElement("small"), { textContent: t.spiega }));
  ui.tipi.append(riga);
  ui["tipo-proposta"].append(new Option(t.nome, valore));
}
ui["tipo-proposta"].append(new Option("Niente, toglila", ""));

ui.disegna.onclick = () => { nome = crypto.randomUUID().replaceAll("-", ""); scelta = scelta?.riquadro ? { riquadro: scelta.riquadro } : null; nascondi(false); dici(""); passa("disegna"); };
ui.controlla.onclick = controlla;
async function ripassa(completo) {
  const id = completo ? stato.ripasso : stato.da_ripassare;
  ui.guarda.inert = true;
  try {
    await aggiorna("/riquadro", { id, modo: "ripasso", completo });
    dici(completo ? "Ripasso finito." : "");
  } catch (e) {
    dici(e.message, true);
  } finally {
    ui.guarda.inert = false;
    ui.disegna.focus();
  }
}
ui.ripassa.onclick = () => ripassa(false);
ui["fine-ripasso"].onclick = () => ripassa(true);
ui.nascondi.onclick = () => nascondi(!nascoste);
ui.fine.onclick = finisci;
ui.annulla.onclick = annulla;
ui.riprendi.onclick = () => passa("disegna");
ui.indietro.onclick = () => { punti.pop(); mostraDisegno(); };
ui.centro.onclick = () => aggiungi(mappa.getCenter());
ui.scheda.onchange = regola;
ui.scheda.onsubmit = salva;
ui.misto.oninput = () => mescola(ui.misto.value);
ui.foto.onclick = () => mescola(0);
ui.rilievo.onclick = () => mescola(100);
ui.acaso.onclick = () => {
  const r = zona.riquadri.find((x) => x.id === stato.prossimo);
  inquadra(r.bordo, 18);
  scegli({ riquadro: r.id });
};
ui.gpx.onchange = async () => {
  const [file] = ui.gpx.files;
  if (!file) return;
  await fai("/traccia", { nome: file.name, contenuto: senzaExtra(await file.text()), mia: true }, "Traccia caricata: è la linea bianca a puntini. Usala come guida per disegnare.");
  ui.gpx.value = "";
};
mappa.on("zoomend", mostraGriglia);
mappa.on("click", ({ latlng }) => {
  if (modo === "disegna") return aggiungi(latlng);
  if (modo !== "guarda") return;
  if (stato.ripasso) return scegli(null);
  const r = zona.riquadri.find((x) => dentro(x.bordo, latlng));
  if (r) return scegli({ riquadro: r.id });
  scegli(null);
  if (zona.esame.some((b) => dentro(b.bordo, latlng))) dici("Questa zona è sigillata: serve per l'esame finale della rete.");
});
mappa.on("dblclick", finisci);
document.addEventListener("keydown", (e) => {
  if (e.ctrlKey || e.metaKey || e.altKey || !stato || /^(TEXTAREA|SELECT)$/.test(e.target.tagName) || e.target.type === "month") return;
  const suComando = /^(BUTTON|A|SUMMARY|INPUT)$/.test(e.target.tagName);
  if (e.key === "Escape" && modo !== "guarda") annulla();
  else if (e.key.toLowerCase() === "r") mescola(ui.misto.value < 50 ? 100 : 0);
  else if (e.key.toLowerCase() === "d" && modo === "guarda") { ui.disegna.click(); ui.mappa.focus(); }
  else if (modo === "disegna" && e.key.toLowerCase() === "f") finisci();
  else if (modo === "disegna" && e.key === "Backspace") ui.indietro.click();
  else if (modo === "disegna" && e.key === "Enter" && !suComando) aggiungi(mappa.getCenter());
  else return;
  e.preventDefault();
});

// Sul sito il link personale serve una volta: poi il browser ricorda e la chiave sparisce dall'indirizzo.
async function entra() {
  const chiave = location.hash.match(/^#chiave=(.+)$/)?.[1];
  if (!chiave) return;
  await chiedi("/entra", null, { Authorization: `Bearer ${chiave}` });
  history.replaceState(null, "", "/");
}
window.addEventListener("hashchange", () => location.reload());

nascondi(false);
(async () => {
  try {
    zona = await chiedi("/zona");
    mappa.setView(zona.centro, 17);
    for (const [vista, livello] of Object.entries({ foto, rilievo })) {
      livello.options.bounds = L.latLngBounds(zona.limiti);
      livello.setUrl(zona.viste[vista]).addTo(mappa);
    }
    for (const r of zona.riquadri) L.polygon(r.bordo, { color: "#ffffff", weight: 1, opacity: 0.45, fill: false, interactive: false }).addTo(griglia);
    // Un solo poligono, così dove due zone si sovrappongono il velo non raddoppia.
    L.polygon(zona.esame.map((b) => [b.bordo]), { stroke: false, fillColor: "#17211c", fillOpacity: 0.78, fillRule: "nonzero", interactive: false }).addTo(mappa);
    for (const b of zona.esame) {
      L.polygon(b.bordo, { stroke: false, fill: false, interactive: false })
        .bindTooltip("Sigillato per l'esame", { permanent: true, direction: "center", className: "nome" }).addTo(mappa);
    }
    mostraGriglia();
    await entra();
    await aggiorna("/stato");
    const bozza = ricordo(bozzaDelGiro());
    if (bozza.nome && !stato.tratti.some((t) => t.id === bozza.nome)) ({ nome, punti } = bozza);
    passa(punti.length ? "disegna" : "guarda");
    if (punti.length) { mappa.fitBounds(punti, { maxZoom: 18 }); dici("Ho ritrovato un disegno non salvato."); }
    else controlla();
  } catch (e) {
    ui.avanzamento.textContent = "";
    dici(e.message, true);
  }
})();
