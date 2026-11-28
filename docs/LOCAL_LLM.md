# Endpoint LLM (locale Unsloth / llama.cpp, o remoto OpenAI-compat)

Il runtime parla con **qualsiasi endpoint OpenAI-compatibile** (`POST {DMAS_BASE_URL}/chat/completions`).
Variabili usate dal client (`src/dmas/config.py` → `LLMConfig.from_env()`):

| Variabile | Ruolo |
|---|---|
| `DMAS_BASE_URL` | base URL OpenAI-compat (senza slash finale; il client aggiunge `/chat/completions`) |
| `DMAS_API_KEY` | Bearer token (API key del provider) |
| `DMAS_MODEL` | id modello |
| `DMAS_EXTRA_BODY` | JSON opzionale mergeato nel body (solo se il provider lo supporta) |

Non ci sono alias `OPENAI_*` / `GROQ_*`: la chiave va sempre in `DMAS_API_KEY`.

## Provider remoto – Groq

Groq espone un'API OpenAI-compatibile. Nessuna modifica al codice: basta il `.env`.

```bash
# .env (copia da .env.example e adatta)
DMAS_BASE_URL=https://api.groq.com/openai/v1
DMAS_API_KEY=gsk_xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx   # da https://console.groq.com/keys
DMAS_MODEL=openai/gpt-oss-120b
DMAS_EXTRA_BODY=          # lascia vuoto: non inviare chat_template_kwargs di Qwen
DMAS_MAX_CONCURRENCY=4
DMAS_TIMEOUT=120
```

Smoke-test (preferisci il binario del venv):

```bash
.venv/bin/dmas doctor
.venv/bin/dmas solve "Quanto fa 17*19?" --domain math --solver cot
```

**Rate limit Groq:** sui run multi-agente (molte chiamate/token) compaiono HTTP **429 TPM/RPM**
(es. ~8000 tok/min sul tier on_demand osservato nel mini A/B). Usa `--concurrency 1`, riduci
`DMAS_MAX_CONCURRENCY`, e tratta i fallimenti 429 come vincolo di quota, non come accuratezza del modello.
Il client già ritenta su 429; un backoff più aggressivo è hardening opzionale (roadmap).

## Modello locale (Unsloth / llama.cpp)

In locale ci sono due modi equivalenti per servire un modello GGUF; entrambi usano `llama-server` di llama.cpp.

## Opzione A – Unsloth Studio

```bash
unsloth run -hf unsloth/Qwen3.5-4B-MTP-GGUF --gguf-variant UD-Q4_K_XL --parallel 4
```

- Porta di default **8888** → `DMAS_BASE_URL=http://127.0.0.1:8888/v1`.
- `--parallel N` = slot di decodifica paralleli (il default di `unsloth run` è 4).
- `--max-seq-length` = contesto in token (0 = default del modello).
- Unsloth genera una **API key** all'avvio (etichetta `--api-key-name`, default `cli`): copiala in `DMAS_API_KEY`.
  Verifica con `dmas doctor`.

> Nota: durante lo sviluppo l'endpoint è stato validato direttamente con `llama-server` (opzione B). Se con
> Unsloth Studio `dmas doctor` fallisce, controlla porta e API key.

## Opzione B – `llama-server` diretto (usata per gli esperimenti del pilot)

```bash
scripts/start_llama_server.sh 8080     # usa ~/.unsloth/llama.cpp/build/bin/llama-server e il GGUF in cache
```

Variabili: `DMAS_GGUF` (percorso modello), `DMAS_PARALLEL` (slot, default 2), `DMAS_CTX_PER_SLOT` (default 8192),
`LLAMA_SERVER_BIN`. Poi in `.env`: `DMAS_BASE_URL=http://127.0.0.1:8080/v1`, `DMAS_API_KEY=none`.

Il server deve restare in esecuzione in un terminale separato (o in background). Per fermarlo: `Ctrl+C`
oppure `pkill llama-server`.

## Parametri che contano

| Parametro | Dove | Consiglio |
|---|---|---|
| Slot paralleli | `--parallel` | ≥ `DMAS_MAX_CONCURRENCY` del client. Su macchine con poca RAM tieni 1–2 |
| Contesto per slot | `--ctx-size / parallel` | ≥ 8192: i prompt del critic e dei nodi a valle sono lunghi |
| `DMAS_MAX_CONCURRENCY` | `.env` | richieste HTTP in volo (≤ slot) |
| `--concurrency` di `dmas bench` | CLI | problemi in parallelo; con modello locale 1–2 |
| `DMAS_EXTRA_BODY` | `.env` | `{"chat_template_kwargs": {"enable_thinking": false}}` disattiva il *thinking* di Qwen3.x |
| `DMAS_MAX_TOKENS` | `.env` | tetto per risposta (2048). Riducilo (es. 1024) per limitare i CoT fuori controllo |

### Thinking mode

Qwen3.x può emettere un blocco di ragionamento (`<think>…</think>`) prima della risposta. Con un modello da 4B su
hardware modesto allunga i tempi di molto. `DMAS_EXTRA_BODY` lo disattiva; in ogni caso il client **rimuove** i
blocchi `<think>` dall'output (`strip_thinking`) e il parsing è tollerante.

## Prestazioni osservate (macchina di sviluppo)

| | |
|---|---|
| Hardware | Apple M3, **8 GB RAM**, macOS |
| Modello | Qwen3.5-4B, quantizzazione `UD-Q4_K_XL` (GGUF) |
| Velocità di generazione | ~13–16 tok/s con 1 richiesta; **~5–6 tok/s per richiesta** con 2 in parallelo |
| Prompt processing | ~70–125 tok/s |

Con 8 GB di RAM il modello compete con il resto del sistema: chiudere le applicazioni pesanti migliora molto i
tempi. **Implicazione per gli esperimenti**: ogni chiamata LLM costa secondi; il sistema `dynamic` fa 6–25
chiamate per problema, quindi un esperimento da 100 problemi × 5 sistemi richiede **ore**. Pianifica i run in
background (sono riprendibili) e usa `--limit` per i pilot. Vedi `docs/EXPERIMENTS.md`.

## CLI e virtualenv

Dopo `uv pip install -e .` il comando è `.venv/bin/dmas`. Se sposti la cartella del repo, gli script
`activate*` possono restare con un `VIRTUAL_ENV` vecchio: `source .venv/bin/activate` allora non mette
il `bin/` giusto sul `PATH`. Correggi il path negli `activate*` oppure ricrea il venv
(`uv venv --clear && uv pip install -e ".[dev]"`), oppure invoca sempre `.venv/bin/dmas` /
`.venv/bin/python -m pytest`.

## Risoluzione dei problemi

| Sintomo | Causa probabile | Rimedio |
|---|---|---|
| `dmas`: command not found | venv non attivo / `VIRTUAL_ENV` stale | `.venv/bin/dmas` o fix `activate*` (path attuale) |
| `dmas doctor`: endpoint non raggiungibile | server spento / porta errata | avvia il server, controlla `DMAS_BASE_URL` |
| HTTP 401 | API key sbagliata | `DMAS_API_KEY` |
| HTTP 429 (Groq TPM/RPM) | troppe chiamate/token al minuto | `--concurrency 1`, attendi, riprendi il run |
| HTTP 503 `Loading model` | il modello si sta ancora caricando | attendi ~30–60 s |
| Risposte vuote o con `<think>` | thinking attivo | imposta `DMAS_EXTRA_BODY` (solo locale Qwen) |
| Molti `failed` nel report | timeout / sovraccarico / 429 | riduci concurrency, alza `DMAS_TIMEOUT` |
| Run lentissime (locale) | RAM insufficiente / swap | chiudi app, riduci `--parallel` e il contesto |
