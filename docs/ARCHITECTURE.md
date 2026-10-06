# Architettura del runtime

Questo documento descrive **come funziona** il sistema e **perché** è fatto così. È pensato per diventare la base del
capitolo "Progettazione" della tesi. I riferimenti a file puntano a `src/dmas/`.

## 1. Panoramica

```
            ┌─────────────────────────── CONTROL PLANE ───────────────────────────┐
            │  Budget (chiamate/token/s) · LoopGuard · Critic · Plan Observer ·    │
            │  ToolPolicy (minimo privilegio) · Backtracking · Replan              │
            └───────────────▲───────────────────────────────▲─────────────────────┘
                            │ osserva / decide              │ vincola
 Task ─► Planner ─► DAG ─► AgentFactory ─► Agent(s) ─► output per nodo ─► nodo finale ─► Risposta
         (decompone) (livelli)  (genera ruolo,    (direct/cot/reflect/react,
                                 prompt, tool)       tool in sandbox)
```

Il sistema distingue due piani:

- **Data plane**: chi *fa* il lavoro (Planner → Factory → Agent). Sono LLM con prompt specifici.
- **Control plane**: chi *osserva e limita* (Critic, LoopGuard, Budget, ToolPolicy). Decide accept / retry /
  respawn / replan / abort. Non produce soluzioni.

La separazione è la tesi di fondo del progetto: un MAS dinamico è potente ma instabile (loop, cascate d'errore,
over-engineering); il control plane è ciò che lo rende **usabile** e **misurabile**.

## 2. Il ciclo di vita di un task

Implementato in [`orchestrator.py`](../src/dmas/orchestrator.py) (`Orchestrator.run`).

1. **Plan** – `TaskDecomposer.decompose` chiede al LLM un JSON `{"nodes": [...]}`. Il risultato è validato da
   `TaskGraph.from_dict` (id univoci, dipendenze esistenti, aciclicità, ≤ `max_nodes`). Se non valido, 1 retry con
   il messaggio d'errore nel prompt; poi **fallback a un grafo a nodo singolo** (il sistema degrada a un singolo
   agente, mai si blocca). Se ci sono più sink, viene aggiunto un nodo `final` di sintesi.
2. **(Opzionale) Plan Review** – `Supervisor.review_plan` (Plan Observer) segnala passi mancanti/ridondanti; al
   più una ripianificazione.
3. **Design degli agenti** – `AgentFactory.create_many` progetta **tutti** gli agenti del piano in **una** chiamata
   (nodi mancanti/non validi → `create` singola → template). Per i grafi a nodo singolo si usa `create`.
4. **Esecuzione a livelli** – `TaskGraph.levels()` (ordinamento topologico di Kahn): i nodi dello stesso livello
   sono indipendenti e vengono eseguiti in parallelo (`asyncio.gather`, limite `max_parallel`).
5. **Per ogni nodo** (`_run_node`): `Agent.run` → `Supervisor.review_node` → accept oppure backtracking (§4).
6. **Risposta** = output del sink. Se non accettato (o respinto da `critic="final"`) → **replan globale** (max
   `max_replans`), passando al Planner il piano precedente e il motivo del fallimento.
7. **Esito**: `ok` (accettato) · `degraded` (risposta presente ma non convalidata) · `failed` (nessuna risposta) ·
   `budget_exceeded`. In tutti i casi si restituisce la **miglior risposta disponibile** e la traccia completa.

### Passaggio dei risultati e anti-cascata

Il nodo *B* che dipende da *A* riceve l'output di *A* (troncato a `max_node_output_chars`). Se *A* è:

- `failed` → *B* riceve `[WARNING: this upstream sub-task FAILED ... Solve what you can independently]`;
- `degraded` → *B* riceve l'output **più** un avviso con il feedback irrisolto del critic;
- `accepted` → output pulito.

Così un errore **non si propaga silenziosamente**: il nodo a valle sa di non potersi fidare e (con il contesto del
task globale sempre presente) può risolvere in autonomia. Questo è il meccanismo contro l'*error cascade*.

## 3. Generazione dinamica degli agenti

[`factory.py`](../src/dmas/factory.py). Un `AgentSpec` ([`core/spec.py`](../src/dmas/core/spec.py)) contiene:

| Campo | Significato |
|---|---|
| `role`, `system_prompt` | competenza e metodo, **scritti dal LLM per quel sotto-task** (2–4 frasi) |
| `strategy` | `direct` · `cot` · `reflect` (bozza → autocritica → revisione) · `react` (loop con tool) |
| `tools` | tool **concessi** (dopo la policy) |
| `denied_tools` | tool richiesti ma **negati** (conservati per analisi) |
| `temperature` | clampata in [0, 0.7] |
| `origin` | `generated` · `respawned` · `template` (fallback) |

**Minimo privilegio** ([`tools/registry.py`](../src/dmas/tools/registry.py), `ToolPolicy`): la factory può solo
*richiedere* tool; la policy per dominio decide cosa concedere (`code`→`python_exec`; `math`→`calculator`,
`python_exec`; `general`→`calculator`), con un massimo di 2 tool per agente. Un modello confuso (o manipolato da
prompt injection nel task) non può auto-assegnarsi capacità fuori dominio — e il tentativo resta tracciato in
`denied_tools`. Se l'agente ha tool la strategia diventa `react`; se `react` è richiesta senza tool, degrada a `cot`.

**Robustezza**: JSON non valido o `system_prompt` mancante → `template_spec` (agente generico). Il nome è
sanificato, il prompt troncato a 2000 caratteri.

## 4. Control plane

### 4.1 Critic / Observer ([`supervisor.py`](../src/dmas/supervisor.py))

Dopo ogni nodo, un LLM (temperatura 0) emette `{"verdict": accept|revise, "score": 0-10, "feedback": "..."}`.
Scelte di design:

- **Fail-open**: se il verdetto non è JSON valido il nodo è accettato (`parsed=False`, evento `critic_unparsed`).
  Un critic rotto non deve bloccare il sistema; il costo è qualche errore non intercettato (misurabile).
- **"revise" solo per difetti reali**: il prompt vieta di criticare lo stile e di risolvere il task al posto
  dell'agente.
- Per il nodo finale il critic vede il **task intero e il formato richiesto**.
- Modalità `critic`: `off` · `nodes` (ogni nodo, default) · `final` (solo risposta finale).

### 4.2 Backtracking a due livelli

Se il critic dice `revise` (max `max_node_retries`, default 2):

| Tentativo | Azione | Perché |
|---|---|---|
| 1 | **retry** con lo stesso agente + feedback + suo output precedente | correzione locale economica |
| 2 (o output identico) | **respawn**: la factory progetta un agente *diverso*, conoscendo ruolo/strategia falliti e il feedback | se l'approccio è sbagliato, ripetere non serve |
| esauriti | nodo `degraded`, si prosegue con avviso ai dipendenti | evita loop infiniti |
| nodo sink degradato | **replan** globale (≤ `max_replans`) | il piano stesso potrebbe essere sbagliato |

### 4.3 LoopGuard

- `visit(nid)`: tetto alle visite per nodo (default 4) – interrompe nodi che ciclano.
- `is_repeat(nid, output)`: impronta SHA-1 dell'output normalizzato (case + whitespace). Un retry che produce
  **lo stesso output** è senza progresso → forza il respawn invece di un altro retry inutile.
- Azzerato a ogni replan (nuovi nodi).

### 4.4 Budget ([`llm/base.py`](../src/dmas/llm/base.py))

`MeteredClient` avvolge il client con un `Budget(max_calls, max_total_tokens, max_seconds)` **per run**. Superato →
`BudgetExceeded` → `RunResult.status="budget_exceeded"` con la miglior risposta parziale. È l'ultima difesa contro
costi fuori controllo ed è applicata **uniformemente a tutti i sistemi** (baseline incluse), per un confronto equo.

### 4.5 Esecuzione sicura dei tool

`python_exec` esegue codice in un sottoprocesso (`python -I`, directory temporanea, env minimale, `RLIMIT_CPU`,
`RLIMIT_FSIZE`, `RLIMIT_AS` su Linux, nuova sessione di processo e `killpg` al timeout). `calculator` usa un
interprete AST con whitelist (niente `eval`). Vedi i limiti in README → *Limiti noti*.

## 5. Runtime dell'agente ([`agent.py`](../src/dmas/agent.py))

| Strategia | Chiamate | Descrizione |
|---|---:|---|
| `direct` | 1 | risposta diretta |
| `cot` | 1 | "ragiona passo passo" |
| `reflect` | 2 | bozza, poi revisione critica dello stesso agente (self-refinement) |
| `react` | 1..k | loop con tool |

**Protocollo ReAct a tag** (scelto al posto del JSON perché i modelli piccoli sbagliano meno con i tag):

```
<tool name="python_exec">
print(2+2)
</tool>          ← il modello si ferma (stop=["<observation>"])
<observation>…</observation>   ← risposta del sistema
<final>risultato</final>
```

Protezioni: tool non concesso → osservazione d'errore; stessa chiamata ripetuta → avviso; dopo 2 ripetizioni o al
raggiungimento di `max_steps` → il sistema impone `<final>`. L'osservazione e l'ordine di chiusura stanno nello
**stesso** messaggio `user` (alcuni chat template richiedono ruoli alternati).

## 6. Il sistema come oggetto sperimentale

Tutti i sistemi implementano `Solver.solve(TaskInput) -> SolveResult` ([`baselines/base.py`](../src/dmas/baselines/base.py))
e sono eseguiti con lo **stesso** `MeteredClient`/`Budget`, lo stesso parsing e lo stesso valutatore. Le
varianti `dynamic_*` sono la stessa classe con `OrchestratorConfig` diversa ([`solvers.py`](../src/dmas/solvers.py)):
l'ablation è un cambio di configurazione, non di codice, quindi **l'unica differenza è il componente rimosso**.

| Flag di `OrchestratorConfig` | Default | Effetto |
|---|---|---|
| `max_nodes` | 4 | massimo nodi del DAG (anti sovra-decomposizione) |
| `batch_agents` | True | progetta tutti gli agenti in 1 chiamata |
| `critic` | `nodes` | `off` / `nodes` / `final` |
| `review_plan` | False | Plan Observer |
| `max_node_retries` | 2 | retry + respawn per nodo |
| `max_replans` | 1 | replan globali |
| `dynamic_agents` | True | False → agenti template (ablation) |
| `use_dag` | True | False → 1 nodo (ablation) |
| `max_parallel` | 3 | nodi concorrenti per livello |

## 7. Tracing

Ogni decisione è un evento in [`trace.py`](../src/dmas/trace.py): `plan`, `plan_invalid`, `plan_fallback`,
`agent_spec`, `batch_incomplete`, `tool_call`, `node_result`, `node_review`, `backtrack` (`action`: retry|respawn,
`reason`), `node_degraded`, `node_error`, `replan`, `final_review`, `budget_exceeded`. Il runner li salva per ogni
run: sono la materia prima dell'analisi dei failure mode.

## 8. Decisioni di design e alternative scartate

| Decisione | Alternativa | Motivo |
|---|---|---|
| Runtime da zero, dipendenza solo `httpx` | fork di AutoAgents/MetaGPT | codice 2023 legato a GPT-4, difficile da strumentare; serve controllo totale su budget, tracing, ablation |
| DAG validato + fallback a 1 nodo | chat libera tra agenti | dipendenze formali = esecuzione parallela, tracciabilità, errori localizzabili |
| Critic fail-open | fail-closed | un critic rotto bloccherebbe tutto; meglio degradare e misurare |
| Policy tool *fuori* dal LLM | lasciare decidere il LLM | sicurezza e riproducibilità |
| Tag ReAct | function calling JSON | robusto con modelli piccoli, indipendente dal chat template |
| Batch design degli agenti | 1 chiamata per agente | meno latenza; è ciò che fa il Planner di AutoAgents (vedi DEVLOG) |
| `max_nodes=4` + esempi nel prompt | lasciare libero | il 4B sovra-decompone (vedi DEVLOG, voce 3) |
| Valutazione con esecuzione reale del codice | giudizio LLM | oggettivo e riproducibile |
