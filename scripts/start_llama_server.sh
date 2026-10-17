#!/usr/bin/env bash
# Avvia direttamente il llama-server installato da Unsloth, con il GGUF gia' in cache.
# Alternativa leggera a `unsloth run` (che espone la stessa API OpenAI-compatibile).
#
# Uso:   scripts/start_llama_server.sh [porta]        (default 8080)
# Poi:   DMAS_BASE_URL=http://127.0.0.1:8080/v1 dmas doctor
set -euo pipefail

PORT="${1:-8080}"
BIN="${LLAMA_SERVER_BIN:-$HOME/.unsloth/llama.cpp/build/bin/llama-server}"
GGUF="${DMAS_GGUF:-$(ls "$HOME"/.cache/huggingface/hub/models--unsloth--Qwen3.5-4B-MTP-GGUF/snapshots/*/Qwen3.5-4B-UD-Q4_K_XL.gguf | head -n1)}"
PARALLEL="${DMAS_PARALLEL:-2}"
CTX_PER_SLOT="${DMAS_CTX_PER_SLOT:-8192}"

[ -x "$BIN" ] || { echo "llama-server non trovato in $BIN (imposta LLAMA_SERVER_BIN)"; exit 1; }
[ -f "$GGUF" ] || { echo "GGUF non trovato (imposta DMAS_GGUF=/percorso/modello.gguf)"; exit 1; }

echo "llama-server: $BIN"
echo "modello     : $GGUF"
echo "porta $PORT | slot paralleli $PARALLEL | contesto/slot $CTX_PER_SLOT"
exec "$BIN" -m "$GGUF" --host 127.0.0.1 --port "$PORT" \
  --parallel "$PARALLEL" --ctx-size "$((PARALLEL * CTX_PER_SLOT))" \
  --n-gpu-layers 99 --jinja
