# Metodologia sperimentale

Come si valutano le ipotesi H1–H4 (README) in modo rigoroso e riproducibile.

**Obiettivo dello studio:** capire *quando* il MAS dinamico aiuta rispetto a `direct` / `cot` / `react` /
`static_mas` (e a che costo), non “vincere una leaderboard”. I run piccoli (pilot, smoke) validano la
pipeline; le conclusioni su H1–H4 richiedono N adeguato e più seed.

## 1. Disegno

**Confronto A/B appaiato.** Ogni sistema risolve **gli stessi problemi** con lo **stesso modello**, lo stesso
`Budget`, lo stesso parsing e lo stesso valutatore. Il campione è scelto da `Benchmark.load(limit, seed)`
(deterministico): stesso `seed` → stesso sottoinsieme per tutti i sistemi.

| Fattore | Livelli |
|---|---|
| Sistema | `direct`, `cot`, `react`, `static_mas`, `dynamic` (+ ablation `dynamic_*`) |
| Benchmark | codice (`humaneval`, `mbpp`), matematica (`gsm8k`); offline: `builtin-*` |
| Seed | ≥ 3 per i risultati finali (campioni diversi + temperatura) |

**Variabili dipendenti**: accuratezza (pass@1 / exact numeric match), chiamate LLM, token, tempo, nodi, replan,
tasso di fallimenti (`failed` + `budget_exceeded`).

## 2. Protocollo consigliato

1. **Smoke test** (offline): `.venv/bin/python -m pytest`, poi
   `.venv/bin/dmas bench --mock --limit 1` per verificare la pipeline.
2. **Pilot locale** (`builtin-*`, 5+5): bug e failure mode, **non** conclusioni.
   Stato: `results/pilot_builtin_qwen35-4b/` ancora **parziale** (8/50 job).
3. **Smoke remoto / mini A/B** (opzionale, stesso disegno con N piccolo): es.
   `results/groq_smoke_ab/` — Groq `openai/gpt-oss-120b`, builtin-code+math, limit 3, seed 0, 5 solver
   (28 nov 2026). Headline: singles 100%, `dynamic`/`static_mas` 66.7% aggregato; su code i MAS
   soffrono anche di **HTTP 429 TPM** (~8k tok/min) e codice non-ASCII. Vedi README → Risultati.
4. **Esperimento principale**: `humaneval` + `gsm8k`, N ≥ 100 per benchmark, 5 sistemi, ≥ 3 seed.
   ```bash
   .venv/bin/dmas bench --benchmarks humaneval,gsm8k --limit 100 --seed 0 --concurrency 2 --out results/main_s0
   .venv/bin/dmas bench --benchmarks humaneval,gsm8k --limit 100 --seed 1 --concurrency 2 --out results/main_s1
   ```
5. **Ablation** sugli stessi problemi:
   ```bash
   .venv/bin/dmas bench --benchmarks humaneval,gsm8k --limit 100 --seed 0 --out results/ablation \
       --solvers dynamic,dynamic_nocritic,dynamic_nodag,dynamic_static_agents,dynamic_planreview
   ```
6. **Analisi qualitativa** delle tracce (§5) su un campione stratificato di successi e fallimenti.

I run sono riprendibili: se il server cade (o un 429 esaurisce i retry), rilancia lo stesso comando.

## 3. Statistica

Implementata in [`stats.py`](../src/dmas/stats.py) con sola libreria standard.

- **Accuratezza per sistema**: proporzione con **intervallo di Wilson** al 95% (corretto per proporzioni e campioni
  piccoli; l'intervallo normale non lo è).
- **Confronto tra due sistemi (appaiato)**: sui soli problemi *discordanti* (corretto solo per A / solo per B):
  - **test di McNemar esatto** bilaterale (binomiale, nessuna approssimazione);
  - **bootstrap appaiato** (5000 ricampionamenti dei problemi) per l'IC al 95% della differenza di accuratezza.
- **Costo**: media di chiamate/token/tempo per sistema; la curva *accuratezza vs. costo* è il risultato di H4.

**Cautele**: (i) i confronti multipli (5 sistemi × benchmark) aumentano i falsi positivi: riportare i p-value come
descrittivi o applicare Holm–Bonferroni; (ii) con N piccolo gli IC sono larghi: dirlo esplicitamente;
(iii) più seed ≠ più problemi indipendenti: aggregare per seed, non gonfiare N.

## 4. Minacce alla validità

| Minaccia | Mitigazione |
|---|---|
| **Contaminazione**: HumanEval/GSM8K possono essere nel training del modello | dichiararlo; confrontare i sistemi *tra loro* (stesso bias); aggiungere problemi non pubblici (dataset incorporati, o nuovi) |
| **Critic = stesso modello degli agenti** | dichiarare; misurare quante volte il critic convalida errori (`correct=False` con `node_review.accept=True`) |
| **Prompt sub-ottimali per baseline** | usare prompt standard e semplici, uguali nel formato richiesto; non "truccare" i baseline |
| **Varianza della temperatura** | seed multipli; temperatura bassa (0.2) |
| **Troncamento del codice** (`max_tokens`) | `status`/`detail` nei record; controllare i casi `detail=SyntaxError` |
| **Estrazione risposta** | `extract_code` prende l'ultimo blocco; `extract_number` preferisce `####`: testati in `tests/` |
| **Equità del budget** | lo stesso `Budget` per tutti; i `budget_exceeded` contano come errore e sono riportati |
| **Sandbox non sicura** | eseguire solo benchmark noti; per codice non fidato usare container |
| **Un solo modello** | ripetere con modelli di taglia diversa (roadmap) |
| **Rate limit provider remoto** (es. Groq TPM/RPM → HTTP 429) | concurrency bassa; backoff; trattare i fallimenti 429 come artefatto di infrastruttura, non come “il modello sbaglia” |

## 5. Analisi qualitativa dei failure mode

Per ogni run esiste `results/<run>/traces/<sistema>/<id>.json` con piano, specifiche degli agenti, tool call,
verdetti del critic e backtracking. Categorie proposte:

1. **Sovra-decomposizione** – piano con più nodi del necessario (`n_nodes` alto, accuratezza non migliore).
2. **Errore a cascata** – un nodo sbaglia e il successivo lo eredita (cercare nodi `degraded`/`failed` upstream).
3. **Critic che convalida un errore** (falso accept) o **che rifiuta un risultato corretto** (falso revise).
4. **Loop / assenza di progresso** – eventi `backtrack` con `reason=no_progress`, `node_abort`.
5. **Violazione di formato** – risposta giusta ma non estraibile (`detail`: "nessun numero", SyntaxError).
6. **Fallimento del design degli agenti** – `agent_spec_fallback`, `batch_incomplete`, tool negati.
7. **Esaurimento del budget** – `budget_exceeded`.

Snippet per contare eventi su tutte le tracce:

```python
import json, pathlib, collections
c = collections.Counter()
for p in pathlib.Path("results/RUN/traces/dynamic").glob("*.json"):
    for e in json.loads(p.read_text())["events"]:
        c[e["kind"]] += 1
print(c)
```

## 6. Riproducibilità

`results/<run>/config.json` registra versione di `dmas`, Python, benchmark, sistemi, limit, seed, budget e
configurazione del modello (senza API key). Per citare un risultato: riportare il commit/versione,
e per locale il GGUF esatto + parametri di `llama-server`, oppure per remoto `base_url` + `model` (es. Groq
`openai/gpt-oss-120b`).
