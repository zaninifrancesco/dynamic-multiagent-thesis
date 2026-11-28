# Dynamic Multi-Agent AI System

Runtime di **orchestrazione dinamica** per sistemi multi-agente basati su LLM: dato un task, il sistema lo
scompone in un DAG di sotto-problemi, **genera al volo gli agenti** necessari (ruolo, prompt, strategia, tool a
minimo privilegio), li esegue sotto la supervisione di un **control plane** (critic, loop guard, backtracking) e
viene **valutato in A/B** contro modelli singoli (Direct / CoT / ReAct) e contro un sistema multi-agente a ruoli
statici.

Di default gira **in locale** su un modello servito da Unsloth / llama.cpp. Lo stesso client
OpenAI-compatibile funziona anche con provider remoti (es. **Groq**): vedi
[`docs/LOCAL_LLM.md`](docs/LOCAL_LLM.md#provider-remoto--groq).

> **Stato attuale:** runtime completo, **48 test** automatici, client OpenAI-compat verificato in locale
> (Qwen3.5-4B) e remoto (**Groq** `openai/gpt-oss-120b` via `DMAS_BASE_URL` / `DMAS_API_KEY` / `DMAS_MODEL`).
> Obiettivo dello studio: **misurare quando** il MAS dinamico aiuta rispetto a direct/cot/react/static_mas
> (ipotesi H1–H4), non “vincere una leaderboard”. Pilot locale ancora **parziale**; mini A/B su Groq in
> `results/groq_smoke_ab/` (vedi [Risultati](#-risultati-sperimentali) e [`docs/DEVLOG.md`](docs/DEVLOG.md)).
> Esperimenti di scala (HumanEval / MBPP / GSM8K): [Roadmap](#-roadmap).

---

## 📚 Indice

1. [Idea e contributo](#-idea-e-contributo)
2. [Architettura in breve](#-architettura-in-breve)
3. [Quick start](#-quick-start)
4. [Uso (CLI e API Python)](#-uso)
5. [Valutazione](#-valutazione)
6. [Risultati sperimentali](#-risultati-sperimentali)
7. [Struttura del repository](#-struttura-del-repository)
8. [Relazione con AutoAgents](#-relazione-con-autoagents)
9. [Limiti noti](#-limiti-noti)
10. [Roadmap](#-roadmap)

Documentazione di dettaglio: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) ·
[`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md) · [`docs/LOCAL_LLM.md`](docs/LOCAL_LLM.md) ·
[`docs/DEVLOG.md`](docs/DEVLOG.md) (diario di sviluppo e scelte progettuali).

---

## 💡 Idea e contributo

Il progetto affronta la **generazione automatica di agenti** (ruoli, prompt, strategie) a partire dal task,
con quattro componenti principali:

| # | Obiettivo | Dove vive nel codice |
|---|---|---|
| 1 | **Decomposizione del task** in un DAG di sotto-problemi con dipendenze formali | [`planner.py`](src/dmas/planner.py), [`core/graph.py`](src/dmas/core/graph.py) |
| 2 | **Generazione dinamica di agenti**: ruoli, prompt, strategie e tool a minimo privilegio, on demand | [`factory.py`](src/dmas/factory.py), [`tools/registry.py`](src/dmas/tools/registry.py) (`ToolPolicy`) |
| 3 | **Control plane**: Observer/Critic con backtracking ed esecuzione sicura contro loop ed error cascade | [`supervisor.py`](src/dmas/supervisor.py), [`orchestrator.py`](src/dmas/orchestrator.py), `Budget` in [`llm/base.py`](src/dmas/llm/base.py) |
| 4 | **Valutazione comparativa (A/B)** contro modelli singoli (CoT/ReAct) e MAS a ruoli statici | [`baselines/`](src/dmas/baselines), [`runner.py`](src/dmas/runner.py), [`stats.py`](src/dmas/stats.py) |

Le aspettative misurabili (**H1–H4**) e il protocollo di confronto sono in [Valutazione](#-valutazione).
Le prime evidenze (pilot locale e smoke Groq) sono in [Risultati](#-risultati-sperimentali).

---

## 🏗 Architettura in breve

```mermaid
flowchart TD
    T[Task + formato risposta + dominio] --> P[Planner<br/>decompone in DAG]
    P --> PR{Plan Observer?}
    PR -->|opzionale| P
    PR --> F[Agent Designer<br/>progetta tutti gli agenti del piano]
    F --> L

    subgraph L[Esecuzione per livelli del DAG - nodi indipendenti in parallelo]
        direction TB
        A[Agent<br/>direct / cot / reflect / react+tool] --> C[Critic / Observer]
        C -->|accept| OK[output del nodo]
        C -->|revise| B{Backtracking}
        B -->|1: retry + feedback| A
        B -->|2: respawn agente diverso<br/>o output ripetuto| F2[Agent Designer] --> A
    end

    L --> S[Nodo finale = risposta]
    S -->|non accettata| RP[Replan globale<br/>max_replans]
    RP --> P
    S -->|accettata| R[Risposta]

    BUD[Budget: chiamate / token / secondi] -.-> L
    LG[Loop Guard] -.-> L
    POL[Tool Policy: minimo privilegio] -.-> F
```

Dettaglio completo (protocolli, prompt, decisioni di design, garanzie) in
[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

---

## 🚀 Quick start

Prerequisiti: macOS/Linux, Python ≥ 3.10, [`uv`](https://docs.astral.sh/uv/) (o `pip`), e un endpoint
OpenAI-compatibile (modello locale Unsloth/`llama-server`, oppure remoto es. Groq).

```bash
cd dynamic-multiagent-thesis

# 1) ambiente + installazione (con dipendenze di sviluppo e dataset HF opzionali)
uv venv --python 3.13 .venv
uv pip install -e ".[dev,datasets]"
source .venv/bin/activate

# 2) configurazione
cp .env.example .env            # poi modifica DMAS_BASE_URL / DMAS_API_KEY / DMAS_MODEL

# 3a) modello locale (scegli UNA delle due vie)
unsloth run -hf unsloth/Qwen3.5-4B-MTP-GGUF --gguf-variant UD-Q4_K_XL --parallel 4   # Unsloth Studio, porta 8888
scripts/start_llama_server.sh 8080                                                    # llama-server diretto, porta 8080

# 3b) oppure Groq remoto (nessun server locale): in .env imposta
#     DMAS_BASE_URL=https://api.groq.com/openai/v1
#     DMAS_API_KEY=<chiave da https://console.groq.com/keys>
#     DMAS_MODEL=openai/gpt-oss-120b
#     DMAS_EXTRA_BODY=

# 4) verifica (usa il binario del venv se `dmas` non è sul PATH)
.venv/bin/dmas doctor
.venv/bin/python -m pytest      # 48 test, non richiedono il modello
```

Se dopo uno spostamento della cartella `source .venv/bin/activate` non trova `dmas`, gli script
`activate*` devono puntare al path **attuale** del repo (oppure usa direttamente `.venv/bin/dmas`).
Dettagli (Unsloth, llama-server, Groq, parametri): [`docs/LOCAL_LLM.md`](docs/LOCAL_LLM.md).

---

## 🕹 Uso

### CLI

```bash
# Prefisso consigliato: .venv/bin/dmas  (equivalente a `dmas` dopo `source .venv/bin/activate`)
.venv/bin/dmas list
.venv/bin/dmas solve "Scrivi una funzione che ..." --domain code --trace
.venv/bin/dmas solve "Quanto fa ... ?" --domain math --solver cot
.venv/bin/dmas bench --benchmarks builtin-code,builtin-math --limit 5 --concurrency 2 --out results/mio_run
.venv/bin/dmas bench --benchmarks humaneval,gsm8k --limit 40 --solvers direct,cot,react,static_mas,dynamic
.venv/bin/dmas report results/mio_run           # rigenera REPORT.md e summary.csv
```

- Gli esperimenti sono **riprendibili**: rilanciando lo stesso comando con la stessa `--out` si eseguono solo i
  job mancanti (`records.jsonl` è append-only).
- Per ogni run viene salvata la **traccia completa** (piano, specifiche degli agenti, tool call, verdetti del
  critic, backtracking) in `results/<run>/traces/<solver>/<problema>.json`.
- `--mock` esegue il flusso con un LLM finto (solo per provare la pipeline).

### API Python

```python
import asyncio
from dmas.config import LLMConfig
from dmas.core.spec import TaskInput
from dmas.llm import MeteredClient, OpenAICompatClient
from dmas.orchestrator import Orchestrator, OrchestratorConfig

async def main():
    llm = MeteredClient(OpenAICompatClient(LLMConfig.from_env()))
    orch = Orchestrator(llm, config=OrchestratorConfig(critic="nodes", max_replans=1))
    res = await orch.run(TaskInput(text="...", answer_format="...", domain="code"))
    print(res.status, res.answer, llm.usage.to_dict())
    print(res.graph.to_dict(), {k: v.to_dict() for k, v in res.specs.items()})

asyncio.run(main())
```

---

## 📐 Valutazione

Obiettivo: capire **quando** il MAS dinamico aiuta rispetto ai baseline (e a che costo), non vincere una
leaderboard. Dettaglio metodologico: [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md).

### Cosa misuriamo

Per ogni coppia (sistema, problema):

| Famiglia | Metriche |
|---|---|
| **Accuratezza** | pass@1 (codice) / exact numeric match (math); stato `ok / degraded / failed / budget_exceeded` |
| **Costo** | chiamate LLM, token (prompt + completion), tempo wall-clock |
| **Struttura** | nodi del DAG, replan, eventi di backtracking (nelle tracce) |

### Cosa ci aspettiamo (H1–H4)

Aspettative da **misurare**, non da assumere:

| | Aspettativa |
|---|---|
| **H1** | A parità di modello, `dynamic` migliora l'accuratezza vs `direct` / `cot` / `react` sui task multi-step |
| **H2** | Generazione dinamica degli agenti batte `static_mas` (ruoli hardcoded) |
| **H3** | Control plane (critic + backtracking + budget) riduce cascade error e loop → ablation `dynamic_nocritic` peggiora |
| **H4** | Il guadagno costa di più (chiamate / token / latenza): curva accuratezza–costo |

### Come funziona la valutazione finale

**Disegno A/B appaiato:** stesso modello, stessi problemi (`Benchmark.load(limit, seed)`), stesso `Budget`,
stesso parsing e stesso valutatore. Campione deterministico: stesso `seed` → stesso sottoinsieme per tutti.

**Sistemi** (in ogni run principale):

| Nome | Ruolo | Chiamate tipiche |
|---|---|---:|
| `direct` | baseline: risposta diretta | 1 |
| `cot` | baseline: chain-of-thought | 1 |
| `react` | baseline: ReAct + tool di dominio | 2–6 |
| `static_mas` | baseline: MAS a ruoli statici | 3 |
| **`dynamic`** | proposto: DAG + agenti generati + critic + backtracking + replan | 6–25 |
| `dynamic_nocritic` / `dynamic_nodag` / `dynamic_static_agents` / `dynamic_planreview` | ablation: isolano critic, DAG, generazione agenti, Plan Observer | — |

**Benchmark e scoring:**

| Benchmark | Dominio | Come si decide “corretto” |
|---|---|---|
| `builtin-code`, `humaneval`, `mbpp` | codice | harness in sandbox (`check()` / `assert` / test incorporati) |
| `builtin-math`, `gsm8k` | math | confronto numerico sulla risposta estratta |

**Protocollo tipico:** smoke (`pytest` + `--mock`) → pilot `builtin-*` → esperimento principale
`humaneval` + `gsm8k` (N ≥ 100, ≥ 3 seed) → ablation `dynamic_*` sugli stessi problemi → analisi tracce.
Esempio:

```bash
.venv/bin/dmas bench --benchmarks humaneval,gsm8k --limit 100 --seed 0 \
    --solvers direct,cot,react,static_mas,dynamic --out results/main_s0
.venv/bin/dmas report results/main_s0   # REPORT.md + summary.csv
```

**Report e statistica** ([`stats.py`](src/dmas/stats.py), stdlib only): Wilson 95% sull'accuratezza;
McNemar esatto + bootstrap appaiato sulle differenze tra sistemi; medie di costo per sistema.
I run sono riprendibili sulla stessa `--out`.

---

## 🧪 Risultati sperimentali

Nessuno di questi run è conclusivo per H1–H4: N piccolo, task facili, e (su Groq) rate limit. Servono a
validare la pipeline e a indicare dove approfondire.

### Pilot locale (Qwen3.5-4B) — parziale

**8 job su 50** (`results/pilot_builtin_qwen35-4b/`). Interrotto dopo 2 problemi di codice (~4 ore stimate su
M3 8 GB). Riprendibile:

```bash
scripts/start_llama_server.sh 8080 &
.venv/bin/dmas bench --benchmarks builtin-code,builtin-math --solvers direct,cot,react,static_mas,dynamic \
    --limit 5 --seed 0 --concurrency 2 --max-seconds 600 --out results/pilot_builtin_qwen35-4b
```

Su `bc/0` (palindromo) tutti i sistemi corretti; MAS ~10–14× i token del singolo. Prove manuali: il 4B
**sovra-decompone** (5 nodi → contromisure a 2 nodi). Dettagli: [`docs/DEVLOG.md`](docs/DEVLOG.md) §3.2–4.

### Mini A/B su Groq (`openai/gpt-oss-120b`) — 28 nov 2026

Run completo: `builtin-code` + `builtin-math`, **limit 3**, seed 0, 5 solver, concurrency 1 →
`results/groq_smoke_ab/` ([`REPORT.md`](results/groq_smoke_ab/REPORT.md)). Headline (aggregato, n=6):

| Sistema | Accuratezza | Chiamate medie | Token medi | Tempo medio | Fallimenti |
|---|---:|---:|---:|---:|---:|
| direct / cot / react | **100%** (6/6) | 1.0 | ~440–580 | ~3–5 s | 0 |
| static_mas | **66.7%** (4/6) | 2.3 | 2559 | 14 s | 2 |
| dynamic | **66.7%** (4/6) | 6.2 | 5603 | 50 s | 2 |

- Su **math** tutti al 100%; su **code** i singoli restano al 100%, mentre `dynamic` e `static_mas` scendono a 1/3
  (fallimenti legati anche a **HTTP 429 TPM** Groq ~8k tok/min e a codice con caratteri non-ASCII).
- Costo: `dynamic` ≈ **10×** i token dei singoli su task già risolti da direct/cot/react → coerente con H4,
  non con un “vantaggio” su problemi facili.

---

## 📁 Struttura del repository

```
dynamic-multiagent-thesis/
├── README.md                    # questo file
├── pyproject.toml  .env.example  .gitignore
├── docs/
│   ├── ARCHITECTURE.md          # design del runtime, protocolli, decisioni
│   ├── EXPERIMENTS.md           # metodologia sperimentale e statistica
│   ├── LOCAL_LLM.md             # setup Unsloth / llama.cpp / Groq remoto
│   └── DEVLOG.md                # diario: cosa è stato fatto, cosa si è scoperto, perché
├── src/dmas/
│   ├── config.py                # LLMConfig da env/.env
│   ├── llm/                     # client OpenAI-compat, MeteredClient+Budget, MockLLM
│   ├── core/                    # TaskGraph (DAG), AgentSpec, TaskInput
│   ├── planner.py               # decomposizione in DAG (+ fallback)
│   ├── factory.py               # generazione agenti (singola e batch) + policy tool
│   ├── agent.py                 # runtime agente: direct / cot / reflect / react
│   ├── supervisor.py            # Critic, Plan Observer, LoopGuard
│   ├── orchestrator.py          # il runtime: livelli DAG, backtracking, replan
│   ├── tools/                   # python_exec (sandbox), calculator (AST), ToolPolicy
│   ├── baselines/               # direct, cot, react, static_mas, dynamic
│   ├── solvers.py               # registro sistemi + varianti ablation
│   ├── bench/                   # benchmark, valutatori, dataset incorporati
│   ├── runner.py  stats.py  report.py  cli.py  parsing.py  trace.py
├── tests/                       # 48 test (LLM mock): grafo, tool, sandbox, orchestratore, stats, runner
├── scripts/start_llama_server.sh
├── results/                     # output degli esperimenti (git-ignored tranne .gitkeep)
├── papers/                      # AutoAgents (PDF, git-ignored — locale)
└── references/                  # clone di riferimento (git-ignored — locale)
```

---

## 🔗 Relazione con AutoAgents

Il paper di riferimento è [AutoAgents (arXiv:2309.17288)](https://arxiv.org/abs/2309.17288): un framework che
genera dinamicamente un team di agenti specializzati e un piano di esecuzione, con osservatori che li rifiniscono.
Questo progetto **non è un fork**: è un runtime nuovo e leggero (Python puro, ~3k righe, dipendenza solo da `httpx`)
che usa AutoAgents come riferimento concettuale e baseline di confronto.

| AutoAgents | Questo progetto | Differenza |
|---|---|---|
| Planner genera team + piano in un passo | `TaskDecomposer` + `AgentFactory.create_many` | piano come **DAG tipizzato e validato** (cicli, riferimenti), con fallback |
| Agent Observer / Plan Observer | `Supervisor.review_plan` (opzionale) | l'osservatore del piano è un'ablation misurabile |
| Self-refinement | strategia `reflect` + retry del critic | critic a livello di **nodo** con verdetto strutturato |
| Collaborative refinement | passaggio dei risultati lungo gli archi del DAG | dipendenze formali invece di chat condivisa |
| Dynamic memory | *non ancora implementata* | in roadmap |
| — | `ToolPolicy` (minimo privilegio), `Budget`, `LoopGuard`, replan, respawn | **control plane** esplicito: contributo originale |
| MetaGPT / GPT-4 | LLM via API OpenAI-compat (locale 4B o remoto es. Groq) | i risultati dipendono dal modello: confrontare sistemi *a parità di modello* |

---

## ⚠️ Limiti noti

- Il **sandbox** (`python -I`, rlimits, timeout, directory temporanea) protegge da loop e consumo di risorse, **non**
  è un confine di sicurezza: per codice ostile serve un container/VM.
- I dataset incorporati sono **piccoli** (18 problemi): servono a validare il sistema, **non** a trarre conclusioni
  statistiche. Per quelle servono HumanEval/MBPP/GSM8K con N ≥ 100 e più seed.
- Il critic è lo stesso LLM degli agenti (nessun verificatore indipendente): può convalidare errori. Per il codice
  non ha accesso ai test nascosti (sarebbe leakage).
- I risultati dipendono da modello e quantizzazione; non vanno generalizzati a modelli di classe diversa senza
  ripetere gli esperimenti.

---

## 🗺 Roadmap

Fatto:
- [x] Runtime completo (planner DAG, factory singola+batch, agenti 4 strategie, critic, loop guard, backtracking a 2 livelli, replan, budget, policy tool)
- [x] 4 baseline + 4 ablation, runner riprendibile, statistica appaiata, report automatico
- [x] 48 test automatici; E2E locale (Qwen3.5-4B) e remoto (Groq `openai/gpt-oss-120b`)
- [x] Mini A/B Groq su builtin (limit 3) in `results/groq_smoke_ab/`
- [ ] Pilot locale completo (8/50 job, riprendibile)

**Priorità: esperimenti + analisi** (non feature nuove):
1. Esperimento principale HumanEval + GSM8K (N ≥ 100, ≥ 3 seed) e/o pilot locale completato.
2. Ablation `dynamic_*` sugli stessi problemi.
3. Analisi failure mode sulle tracce (sovra-decomposizione, 429, codice non eseguibile, critic).
4. Modelli di taglia diversa: quando il dinamico aiuta rispetto ai baseline.
5. Documentazione consolidata ← `docs/ARCHITECTURE.md`, `docs/EXPERIMENTS.md`, `docs/DEVLOG.md`.

Opzionale (hardening, se blocca i run): backoff 429 più aggressivo / rispetto TPM-RPM Groq; sanificazione
caratteri non-ASCII nel codice generato.
Futuro: **dynamic memory** / riuso di spec tra task simili.
