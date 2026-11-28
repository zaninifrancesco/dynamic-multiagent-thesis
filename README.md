# Dynamic Multi-Agent AI System (Tesi di Laurea)

Runtime di **orchestrazione dinamica** per sistemi multi-agente basati su LLM: dato un task, il sistema lo
scompone in un DAG di sotto-problemi, **genera al volo gli agenti** necessari (ruolo, prompt, strategia, tool a
minimo privilegio), li esegue sotto la supervisione di un **control plane** (critic, loop guard, backtracking) e
viene **valutato in A/B** contro modelli singoli (Direct / CoT / ReAct) e contro un sistema multi-agente a ruoli
statici.

Di default gira **in locale** su un modello servito da Unsloth / llama.cpp. Lo stesso client
OpenAI-compatibile funziona anche con provider remoti (es. **Groq**): vedi
[`docs/LOCAL_LLM.md`](docs/LOCAL_LLM.md#provider-remoto--groq).

> **Stato attuale:** runtime completo e funzionante, 48 test automatici, verificato end-to-end su un modello reale
> (Qwen3.5-4B in locale). Il pilot sperimentale è **parziale** (vedi [Risultati](#-risultati-del-pilot) e
> [`docs/DEVLOG.md`](docs/DEVLOG.md)); gli esperimenti di scala (HumanEval / MBPP / GSM8K) sono pronti da lanciare:
> vedi [Roadmap](#-roadmap).

---

## 📚 Indice

1. [Contesto: slide del docente e scelta del tema](#-riferimento-slide-docente)
2. [Idea e contributo](#-idea-e-contributo)
3. [Architettura in breve](#-architettura-in-breve)
4. [Quick start](#-quick-start)
5. [Uso (CLI e API Python)](#-uso)
6. [Sistemi confrontati e ablation](#-sistemi-confrontati-e-ablation)
7. [Benchmark e metriche](#-benchmark-e-metriche)
8. [Risultati del pilot](#-risultati-del-pilot)
9. [Struttura del repository](#-struttura-del-repository)
10. [Relazione con AutoAgents](#-relazione-con-autoagents)
11. [Limiti noti](#-limiti-noti)
12. [Roadmap](#-roadmap)

Documentazione di dettaglio: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) ·
[`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md) · [`docs/LOCAL_LLM.md`](docs/LOCAL_LLM.md) ·
[`docs/DEVLOG.md`](docs/DEVLOG.md) (diario di sviluppo e scelte progettuali).

---

## 📋 Riferimento Slide Docente

*Prof. Fabio Gasparetti – AI Lab @ Roma Tre.* Testo integrale delle slide di riferimento della proposta di tesi.
(Le slide originali sono in `slides/`.)

### Slide 15 – Inquadramento del Tema
> **I) Multi-Agent AI Systems: nuove frontiere della progettazione dei sistemi intelligenti**
>
> I recenti sviluppi nei sistemi basati su LLM stanno mostrando un passaggio da modelli singoli a ecosistemi di agenti specializzati, in cui ogni agente contribuisce con competenze, ruoli e comportamenti distinti.
>
> Framework come Agency Agents dimostrano come sia possibile costruire vere e proprie “organizzazioni artificiali”, capaci di affrontare task complessi attraverso collaborazione, revisione e iterazione.
>
> Questo apre una nuova area di ricerca: progettare, comprendere e valutare sistemi multi-agente basati su LLM, andando oltre l’uso tradizionale di modelli generalisti.
>
> Le tesi proposte si collocano in questo contesto, con particolare attenzione allo sviluppo del software, e mirano a esplorare approcci innovativi, con potenziale per risultati sperimentali.
>
> **Link citati nella slide:**
> - [An AI system to help scientists write expert-level empirical software](https://www.nature.com/articles/s41586-026-10658-6)
> - [Agency Agents](https://github.com/msitarzewski/agency-agents)
> - [Gitreverse.com](https://gitreverse.com)
> - [The NASDAQ for AI Agents: Meet Agent Exchange](https://github.com/open-experiments/agent-exchange)
> - [ProgramBench: Can Language Models Rebuild Programs From Scratch?](https://github.com/facebookresearch/programbench)
> - [ATLAS Agents](https://github.com/chrisworsey55/atlas-gic)
> - [Karpathy's autoresearch](https://github.com/karpathy/autoresearch)
> - [Science Earth](http://scienceearth.org/)

### Slide 16 – Profilo e Competenze
> **Perché è importante oggi:** I sistemi basati su agenti rappresentano una delle principali evoluzioni degli LLM. Sempre più applicazioni utilizzano agenti specializzati che collaborano per svolgere attività complesse come sviluppo software, ricerca scientifica e automazione di processi.
>
> - **Adatta a:** Interessato a LLM, sviluppo software, architetture AI e progettazione di sistemi complessi.
> - **Difficoltà:** Alta (tesi magistrale) – Media (progetti mirati).
> - **Competenze richieste:** Python, LLM, prompting, API, Git, basi di architetture software.
> - **Possibilità di pubblicazione:** Elevata. Il settore è in rapidissima evoluzione e offre numerosi problemi di ricerca ancora aperti.
> - **Applicazioni industriali:** AI assistants, software engineering, automazione aziendale, ricerca scientifica, customer support, coding assistants.

### Slide 17 – Proposte di Tesi e Argomento Scelto
> **Ia) Multi-Agent AI Systems: nuove frontiere della progettazione dei sistemi intelligenti**
>
> 1. *Progettazione e valutazione di sistemi multi-agente LLM:* Sviluppare e analizzare architetture in cui più agenti collaborano per risolvere task complessi (es. sviluppo software), confrontando le prestazioni rispetto a un singolo modello.
>
> 🎯 **2. Generazione automatica di agenti (Scelta effettuata):**
> **Progettare sistemi in grado di creare dinamicamente nuovi agenti (ruoli, prompt, strategie) a partire dal task.**
> Paper di riferimento: [https://arxiv.org/abs/2309.17288](https://arxiv.org/abs/2309.17288) (*AutoAgents*)
>
> 3. *Personality engineering negli LLM:* Studiare l’impatto della personalità degli agenti (es. critico, creativo) su qualità, robustezza e bias delle soluzioni generate.
> 4. *Analisi dei failure modes nei sistemi multi-agente:* Individuare e modellare errori emergenti nelle interazioni tra agenti (loop, conflitti, amplificazione di errori) [https://arxiv.org/abs/2309.07870](https://arxiv.org/abs/2309.07870).
> 5. *Interazioni avversarie tra agenti LLM:* Studiare scenari in cui agenti manipolano o attaccano altri agenti (prompt injection, deception), con applicazioni alla sicurezza degli LLM.

---

## 💡 Idea e contributo

Il tema scelto è il n. 2 della slide 17: **generazione automatica di agenti**. La tesi lo declina in quattro punti:

| # | Obiettivo (dal progetto) | Dove vive nel codice |
|---|---|---|
| 1 | **Decomposizione del task** in un DAG di sotto-problemi con dipendenze formali | [`planner.py`](src/dmas/planner.py), [`core/graph.py`](src/dmas/core/graph.py) |
| 2 | **Generazione dinamica di agenti**: ruoli, prompt, strategie e tool a minimo privilegio, on demand | [`factory.py`](src/dmas/factory.py), [`tools/registry.py`](src/dmas/tools/registry.py) (`ToolPolicy`) |
| 3 | **Control plane**: Observer/Critic con backtracking ed esecuzione sicura contro loop ed error cascade | [`supervisor.py`](src/dmas/supervisor.py), [`orchestrator.py`](src/dmas/orchestrator.py), `Budget` in [`llm/base.py`](src/dmas/llm/base.py) |
| 4 | **Valutazione comparativa (A/B)** contro modelli singoli (CoT/ReAct) e MAS a ruoli statici | [`baselines/`](src/dmas/baselines), [`runner.py`](src/dmas/runner.py), [`stats.py`](src/dmas/stats.py) |

**Ipotesi di ricerca** (da verificare, non da assumere):

- **H1** – A parità di modello, un MAS con decomposizione + agenti generati migliora l'accuratezza rispetto a un
  singolo modello (CoT/ReAct) sui task multi-step.
- **H2** – La generazione dinamica degli agenti batte un MAS a ruoli statici hardcoded.
- **H3** – Il control plane (critic + backtracking + budget) riduce gli errori a cascata e i fallimenti per loop.
- **H4** – Il guadagno ha un costo: più chiamate/token/latenza. Quanto? È accettabile? (curva costo/accuratezza)

Con un modello piccolo e locale (4B) le ipotesi sono **tutt'altro che scontate**: le prime evidenze (vedi
[Risultati](#-risultati-del-pilot)) mostrano proprio i failure mode di cui parla la slide 17, punto 4.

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

# 4) verifica
dmas doctor
pytest                          # 48 test, non richiedono il modello
```

Dettagli (Unsloth, llama-server, Groq, parametri): [`docs/LOCAL_LLM.md`](docs/LOCAL_LLM.md).

---

## 🕹 Uso

### CLI

```bash
dmas list                                       # benchmark e sistemi disponibili
dmas solve "Scrivi una funzione che ..." --domain code --trace
dmas solve "Quanto fa ... ?" --domain math --solver cot
dmas bench --benchmarks builtin-code,builtin-math --limit 5 --concurrency 2 --out results/mio_run
dmas bench --benchmarks humaneval,gsm8k --limit 40 --solvers direct,cot,react,static_mas,dynamic
dmas report results/mio_run                     # rigenera REPORT.md e summary.csv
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

## ⚖️ Sistemi confrontati e ablation

| Nome | Descrizione | Chiamate tipiche |
|---|---|---:|
| `direct` | baseline: 1 chiamata, risposta diretta | 1 |
| `cot` | baseline: 1 chiamata, chain-of-thought | 1 |
| `react` | baseline: singolo agente ReAct con tool concessi dalla policy del dominio | 2–6 |
| `static_mas` | baseline: MAS a **ruoli statici** hardcoded (analista → esecutore → revisore) | 3 |
| **`dynamic`** | **proposto**: DAG + agenti generati + critic + backtracking + replan | 6–25 |
| `dynamic_nocritic` | ablation: senza critic / backtracking / replan | 4–10 |
| `dynamic_nodag` | ablation: nessuna decomposizione (1 nodo), agente comunque generato | 3–8 |
| `dynamic_static_agents` | ablation: DAG + critic ma agenti **template generici** (nessuna generazione) | 5–20 |
| `dynamic_planreview` | variante: con Plan Observer prima dell'esecuzione | +1 |

Ogni ablation isola un componente: confrontandola con `dynamic` si misura il suo contributo marginale.

---

## 📊 Benchmark e metriche

| Benchmark | Tipo | Valutazione | Note |
|---|---|---|---|
| `builtin-code` | codice (8 problemi) | esecuzione di test in sandbox | offline, inclusi nel repo, **validati** dai test |
| `builtin-math` | matematica (10 problemi) | confronto numerico | offline, word problem multi-step |
| `humaneval` | codice (164) | `check()` ufficiale in sandbox | richiede `.[datasets]` |
| `mbpp` | codice (sanitized) | `assert` in sandbox | richiede `.[datasets]` |
| `gsm8k` | matematica (test) | confronto numerico | richiede `.[datasets]` |

**Metriche** per ogni (sistema, problema): correttezza, chiamate LLM, token (prompt/completion), tempo, numero di
nodi, replan, stato (`ok / degraded / failed / budget_exceeded`).
**Statistica** (solo libreria standard, vedi [`stats.py`](src/dmas/stats.py)): intervallo di Wilson per
l'accuratezza; **McNemar esatto** e **bootstrap appaiato** per le differenze tra sistemi (stessi problemi per tutti).
Metodologia completa, minacce alla validità e protocollo consigliato: [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md).

---

## 🧪 Risultati del pilot

**Stato: parziale (8 job su 50) – serve solo a validare il sistema end-to-end, NON a trarre conclusioni.**

Il pilot (`builtin-code` + `builtin-math`, 5+5 problemi, 5 sistemi, Qwen3.5-4B Q4 su Apple M3 8 GB) è stato
interrotto dopo 2 problemi di codice perché su questo hardware richiede ~4 ore (≈11 min per problema su 5 sistemi).
Il run è **riprendibile**: i record già calcolati non vengono rifatti.

```bash
scripts/start_llama_server.sh 8080 &            # oppure: unsloth run ...
dmas bench --benchmarks builtin-code,builtin-math --solvers direct,cot,react,static_mas,dynamic \
    --limit 5 --seed 0 --concurrency 2 --max-seconds 600 --out results/pilot_builtin_qwen35-4b
```

Dati raccolti finora (`results/pilot_builtin_qwen35-4b/REPORT.md`), problema `bc/0` (palindromo alfanumerico):

| Sistema | Corretto | Chiamate LLM | Token | Tempo |
|---|:---:|---:|---:|---:|
| direct | ✅ | 1 | 304 | 27 s |
| react | ✅ | 4 | 2 866 | 101 s |
| dynamic | ✅ (piano a 1 nodo scelto dal planner) | 6 | 4 163 | 181 s |
| static_mas | ✅ | 3 | 2 904 | 270 s |
| cot | ✅ | 1 | 1 273 | 211 s |

Tutti i sistemi risolvono i problemi facili: i sistemi multi-agente costano però **~10–14× i token** del modello
singolo (spunto per H4). Una scoperta più interessante è emersa dalle prove manuali: il modello da 4B tende a
**sovra-decomporre** (un word problem di 3 righe → 5 nodi sequenziali, 22 chiamate, 138 s); le contromisure
introdotte (tetto sui nodi, esempi nel prompt, design batch) hanno dimezzato il costo (→ 2 nodi, 11 chiamate, 62 s).
Dettagli in [`docs/DEVLOG.md`](docs/DEVLOG.md) §3.2.

---

## 📁 Struttura del repository

```
dynamic-multiagent-thesis/
├── README.md                    # questo file
├── pyproject.toml  .env.example  .gitignore
├── docs/
│   ├── ARCHITECTURE.md          # design del runtime, protocolli, decisioni
│   ├── EXPERIMENTS.md           # metodologia sperimentale e statistica
│   ├── LOCAL_LLM.md             # setup Unsloth / llama.cpp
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
├── papers/                      # AutoAgents (PDF)
├── references/AutoAgents/       # implementazione di riferimento (clone, git-ignored)
└── slides/                      # slide del docente
```

---

## 🔗 Relazione con AutoAgents

Il paper di riferimento è [AutoAgents (arXiv:2309.17288)](https://arxiv.org/abs/2309.17288): un framework che
genera dinamicamente un team di agenti specializzati e un piano di esecuzione, con osservatori che li rifiniscono.
Questa tesi **non è un fork**: è un runtime nuovo e leggero (Python puro, ~3k righe, dipendenza solo da `httpx`)
che usa AutoAgents come riferimento concettuale e baseline di confronto.

| AutoAgents | Questo progetto | Differenza |
|---|---|---|
| Planner genera team + piano in un passo | `TaskDecomposer` + `AgentFactory.create_many` | piano come **DAG tipizzato e validato** (cicli, riferimenti), con fallback |
| Agent Observer / Plan Observer | `Supervisor.review_plan` (opzionale) | l'osservatore del piano è un'ablation misurabile |
| Self-refinement | strategia `reflect` + retry del critic | critic a livello di **nodo** con verdetto strutturato |
| Collaborative refinement | passaggio dei risultati lungo gli archi del DAG | dipendenze formali invece di chat condivisa |
| Dynamic memory | *non ancora implementata* | in roadmap |
| — | `ToolPolicy` (minimo privilegio), `Budget`, `LoopGuard`, replan, respawn | **control plane** esplicito: contributo originale |
| MetaGPT / GPT-4 | LLM locale piccolo (4B) via API OpenAI-compat | i risultati valgono per modelli piccoli: è parte della domanda di ricerca |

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
- [x] 48 test automatici, dataset incorporati validati, verifica end-to-end su Qwen3.5-4B
- [ ] Pilot completo (8/50 job eseguiti, riprendibile: comando nella sezione Risultati)

Prossimi passi (in ordine):
0. **Completare il pilot** (~4 ore su M3 8 GB, in background) e leggere `REPORT.md`.
1. **Esperimento principale**: HumanEval + GSM8K (N ≥ 100 per benchmark), tutti i sistemi, ≥ 3 seed → tabelle finali.
2. **Ablation study** completo (`dynamic_*`) sugli stessi problemi.
3. **Analisi dei failure mode** sulle tracce (sovra-decomposizione, critic che convalida errori, cascate): categorizzazione manuale di un campione.
4. **Dynamic memory** / riuso di agenti tra task simili (libreria di spec) e confronto.
5. **Modelli diversi** (es. 4B vs 9B/14B) per studiare come cambia il beneficio con la capacità del modello.
6. Stesura della tesi: capitoli ← `docs/ARCHITECTURE.md`, `docs/EXPERIMENTS.md`, `docs/DEVLOG.md`.
