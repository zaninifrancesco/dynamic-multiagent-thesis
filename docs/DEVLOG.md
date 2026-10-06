# Diario di sviluppo

Registro cronologico di cosa è stato fatto, cosa si è scoperto e perché sono state prese certe decisioni. Serve
come fonte per i capitoli "Implementazione" e "Discussione" della tesi. Le voci più recenti sono in fondo.

---

## 1. Analisi del materiale (5 ott 2026)

- **Slide del docente** (Gasparetti, Roma Tre): tema Ia.2 *Generazione automatica di agenti* (ruoli, prompt,
  strategie dal task). Paper di riferimento: AutoAgents (arXiv:2309.17288), clonato in `references/AutoAgents`.
- **Il codice di AutoAgents** è costruito su MetaGPT, pensato per GPT-4, con modalità CLI e WebSocket.
  Valutato per fork: **scartato** (difficile strumentare costi/tracce, nessun controllo su budget, tool o
  ablation; dipendenze pesanti e datate).
- **Ambiente**: Apple M3 con **8 GB di RAM**, Python 3.13, `uv`; **Unsloth Studio** installato in
  `~/.unsloth` (CLI `unsloth`, `llama-server` di llama.cpp già compilato con Metal); modello in cache
  **Qwen3.5-4B** (`UD-Q4_K_XL`).

**Decisioni di partenza** (concordate con l'utente): runtime nuovo da zero, benchmark misti (codice + ragionamento),
LLM locale tramite endpoint OpenAI-compatibile.

## 2. Costruzione del runtime

Ordine di implementazione (ogni blocco con test prima di passare al successivo):

1. `llm/` – interfaccia `LLMClient`, `OpenAICompatClient` (retry/backoff, semaforo di concorrenza, rimozione
   `<think>`), `MeteredClient` + `Budget`, `MockLLM`.
2. `core/` – `TaskGraph` (Kahn per i livelli, validazione di cicli e riferimenti, sanificazione di id/dipendenze),
   `AgentSpec`, `TaskInput`.
3. `tools/` – sandbox a sottoprocesso, `calculator` AST-whitelist, `ToolPolicy`.
4. `agent.py` – 4 strategie, protocollo ReAct a tag.
5. `planner.py`, `factory.py`, `supervisor.py`, `orchestrator.py`.
6. `bench/` – valutatori con **esecuzione reale** del codice; dataset incorporati.
7. `baselines/`, `solvers.py`, `runner.py`, `stats.py`, `report.py`, `cli.py`.

**Validazione dei dataset incorporati**: i test eseguono per ogni problema di codice una soluzione di riferimento
(deve passare) e una funzione che ritorna `None` (deve fallire). Garantisce che i test del benchmark non siano né
banali né sbagliati.

## 3. Scoperte e correzioni

### 3.1 Bug trovato dai test: collisione di nome nel tracing
`Trace.emit(kind, **data)` riceveva `kind="retry"` per gli eventi di backtracking → `TypeError`. Il test
dell'orchestratore l'ha intercettato al primo run. Fix: il campo è ora `action` (`retry` | `respawn`).
*Lezione*: i test con LLM mock scriptato sono valsi il costo di scriverli.

### 3.2 Sovra-decomposizione (risultato per la tesi)
Primo run reale (`dynamic`, Qwen3.5-4B) su un word problem di 3 righe:

| Versione | Nodi | Chiamate LLM | Token | Tempo | Risposta |
|---|---:|---:|---:|---:|---|
| v1 (prompt "usa il minimo di nodi", max 5) | **5** (uno per ogni passaggio aritmetico, tutti in sequenza) | 22 | 9605 | 138 s | corretta (124) |
| v2 (max 4, regole esplicite + 2 esempi nel prompt, design batch) | **2** | 11 | 5521 | 62 s | corretta (124) |

Il modello da 4B **ignora l'istruzione "non gonfiare il piano"** quando è espressa solo in astratto: ha prodotto un
nodo per ogni operazione. Contromisure introdotte: (a) tetto `max_nodes=4` (piano più grande → `GraphError` →
retry con messaggio d'errore); (b) nel prompt: "mai un nodo per ogni passaggio aritmetico" + esempio a 1 nodo e a
3 nodi; (c) progettazione degli agenti in **una sola chiamata** (`create_many`, come fa il Planner di AutoAgents) e
prompt di sistema degli agenti limitati a 2–4 frasi. Resta un problema aperto: non c'è ancora un "gate di
complessità" che decida se il task merita il MAS; è una direzione di ricerca interessante (vedi Roadmap).
Questo è un esempio concreto del failure mode *amplificazione di errori / over-engineering* citato nella slide 17.

### 3.3 Vincoli hardware
Con 8 GB di RAM e 2 slot paralleli la generazione scende a ~5 tok/s per richiesta (13–16 con una sola). Effetti:
un CoT di 1200 token può richiedere >3 minuti; un problema su 5 sistemi ~11 minuti. Misure prese: run
**riprendibili**, `--limit` per i pilot, `Budget` per problema, `DMAS_MAX_TOKENS` configurabile, documentazione in
`docs/LOCAL_LLM.md`. Per l'esperimento principale (N ≥ 100) servirà più hardware o un modello/quantizzazione più
leggeri, oppure un'API remota usata solo per la fase sperimentale (il runtime è provider-agnostico).

## 4. Pilot sperimentale (builtin-code + builtin-math, 5+5 problemi, Qwen3.5-4B)

Run: `results/pilot_builtin_qwen35-4b/` (config in `config.json`, report in `REPORT.md`).

**Prime osservazioni** (problema `bc/0`, palindromo alfanumerico — tutti i sistemi corretti):

| Sistema | Chiamate | Token | Tempo |
|---|---:|---:|---:|
| direct | 1 | 304 | 27 s |
| react | 4 | 2866 | 101 s |
| dynamic | 6 | 4163 | 181 s |
| cot | 1 | 1273 | 211 s* |
| static_mas | 3 | 2904 | 270 s |

\* tempi inflazionati dalla concorrenza sul modello (2 richieste parallele su un'unica GPU con 8 GB).

Sul problema facile la risposta è la stessa per tutti, ma i sistemi multi-agente costano **10–14× i token** del
modello singolo: coerente con H4 (il beneficio, se c'è, va cercato su problemi più difficili del 4B-single).

**Stato del pilot: parziale.** Dopo ~35 minuti erano stati eseguiti 8 job su 50 (2 problemi di codice,
`bc/0` e `bc/2`, tutti i sistemi corretti); il run è stato interrotto con SIGINT perché il completamento
richiederebbe ~4 ore. I record sono append-only: rilanciare lo stesso comando (README → Risultati) riprende dai job
mancanti. Il report parziale (`results/pilot_builtin_qwen35-4b/REPORT.md`) ha comunque validato la pipeline di
reporting su dati reali. Nota: con `n=1–2` gli intervalli di Wilson sono enormi (es. [34%, 100%]): **nessuna
conclusione statistica è possibile**, e il pilot (≤10 problemi per benchmark) non l'avrebbe consentita nemmeno
completo; serve a validare il sistema, non a confermare H1–H3.

## 5. Stato e prossimi passi

Vedi README → Roadmap. In sintesi: esperimento principale su HumanEval/GSM8K con più seed, ablation completa,
analisi dei failure mode sulle tracce, gate di complessità (decidere *quando* usare il MAS), dynamic memory e
riuso di agenti, confronto tra taglie di modello.
