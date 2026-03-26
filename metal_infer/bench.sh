#!/bin/bash
# bench.sh — Flash-MoE inference benchmark
# Run from the metal_infer/ directory: ./bench.sh
#
# Defaults match your setup. Override any arg on the command line:
#   ./bench.sh                        # use all defaults
#   ./bench.sh /path/to/other/model   # different model snapshot
#   ./bench.sh "" "" "" "" 8001 300   # different port / token count

MODEL=${1:-/Users/sbaruwal/.cache/huggingface/hub/models--mlx-community--Qwen3.5-9B-MLX-4bit/snapshots/938d8919941c6e7efd3c7150eff7fe9d12afa631}
WEIGHTS=${2:-out_35b/model_weights.bin}
MANIFEST=${3:-out_35b/model_weights.json}
VOCAB=${4:-vocab.bin}
PORT=${5:-8000}
TOKENS=${6:-200}
LOGFILE="/tmp/infer_bench_$$.log"

# ---- Cleanup on exit -----------------------------------------------
cleanup() {
    if [ -n "$INFER_PID" ] && kill -0 "$INFER_PID" 2>/dev/null; then
        kill "$INFER_PID" 2>/dev/null
        wait "$INFER_PID" 2>/dev/null
    fi
    rm -f "$LOGFILE"
}
trap cleanup EXIT

echo "=================================================="
echo "  Flash-MoE Benchmark"
echo "  tokens : $TOKENS   port : $PORT"
echo "  model  : $(basename $(dirname $MODEL))"
echo "=================================================="

# ---- Build ---------------------------------------------------------
echo "[1/3] Building infer..."
if ! make infer -s 2>&1; then
    echo "ERROR: Build failed."
    exit 1
fi
echo "      OK."

# ---- Start server --------------------------------------------------
echo "[2/3] Starting server..."
./infer \
    --model   "$MODEL"    \
    --weights "$WEIGHTS"  \
    --manifest "$MANIFEST" \
    --vocab   "$VOCAB"    \
    --serve   "$PORT"     \
    2>"$LOGFILE" &
INFER_PID=$!

# Wait until system prompt is cached (model fully loaded)
WAIT=0
while true; do
    if ! kill -0 "$INFER_PID" 2>/dev/null; then
        echo "ERROR: Server crashed on startup. Log:"
        cat "$LOGFILE"
        exit 1
    fi
    grep -q "System prompt cached" "$LOGFILE" 2>/dev/null && break
    sleep 0.5
    WAIT=$((WAIT + 1))
    if [ $WAIT -gt 180 ]; then
        echo "ERROR: Server did not start within 90s. Log:"
        tail -20 "$LOGFILE"
        exit 1
    fi
done

STARTUP=$(grep "System prompt cached" "$LOGFILE" | grep -oE '[0-9]+ms' | head -1)
echo "      Ready. System prompt cached in ${STARTUP:-?}."

# ---- Warm-up (not measured) ----------------------------------------
curl -s --max-time 30 \
    -X POST "http://localhost:${PORT}/v1/chat/completions" \
    -H "Content-Type: application/json" \
    -d '{"messages":[{"role":"user","content":"Hi"}],"max_tokens":10,"stream":true}' \
    > /dev/null
sleep 1

# ---- Timed benchmark run -------------------------------------------
echo "[3/3] Running ${TOKENS}-token generation..."

# Snapshot log position so we only parse the benchmark request
LOG_OFFSET=$(wc -c < "$LOGFILE")

RESPONSE=$(curl -s --max-time 180 \
    -X POST "http://localhost:${PORT}/v1/chat/completions" \
    -H "Content-Type: application/json" \
    -d "{\"messages\":[{\"role\":\"user\",\"content\":\"Write a short story about a robot learning to paint.\"}],\"max_tokens\":${TOKENS},\"stream\":true}")

# Count SSE token chunks received
TOK_COUNT=$(echo "$RESPONSE" | grep -o '"content":"' | wc -l | tr -d ' ')

# Parse server log from the benchmark request onwards
BENCH_LOG=$(tail -c +$((LOG_OFFSET + 1)) "$LOGFILE" 2>/dev/null || tail -50 "$LOGFILE")

# Extract timing from server log lines:
#   [serve] <id> first token streamed at <N>ms
#   [serve] <id> first-token logits ready in <N>ms total (prefill <N>ms)
#   [serve] <id> generated=<N> tokens in <N>ms (<N.NN> tok/s)
TTFT_LINE=$(echo   "$BENCH_LOG" | grep "first token streamed" | tail -1)
FIRST_LINE=$(echo  "$BENCH_LOG" | grep "first-token logits"   | tail -1)
GEN_LINE=$(echo    "$BENCH_LOG" | grep "generated="           | tail -1)

TTFT_MS=$(echo     "$TTFT_LINE"  | grep -oE 'at [0-9]+ms'       | grep -oE '[0-9]+')
PREFILL_MS=$(echo  "$FIRST_LINE" | grep -oE 'prefill [0-9]+ms'  | grep -oE '[0-9]+')
TOK_S=$(echo       "$GEN_LINE"   | grep -oE '[0-9]+\.[0-9]+ tok/s' | grep -oE '[0-9]+\.[0-9]+')
GEN_TOKENS=$(echo  "$GEN_LINE"   | grep -oE 'generated=[0-9]+' | grep -oE '[0-9]+')

# ---- Print results -------------------------------------------------
echo ""
echo "=================================================="
echo "  RESULTS"
echo "=================================================="

if [ -n "$TOK_S" ]; then
    printf "  Throughput       : %s tok/s\n" "$TOK_S"
else
    echo "  Throughput       : (not found in log)"
fi
if [ -n "$TTFT_MS" ]; then
    printf "  TTFT             : %.2f s\n" "$(echo "scale=3; $TTFT_MS/1000" | bc)"
else
    echo "  TTFT             : (not found in log)"
fi
if [ -n "$PREFILL_MS" ]; then
    printf "  Prefill time     : %s ms\n" "$PREFILL_MS"
fi
if [ -n "$GEN_TOKENS" ]; then
    printf "  Tokens generated : %s\n" "$GEN_TOKENS"
fi
echo "  Token chunks rx  : $TOK_COUNT"

echo ""
echo "  Server timing log (this request):"
echo "$BENCH_LOG" \
    | grep -E "first.token|prefill|generated=" \
    | sed 's/^/    /'

echo ""
echo "  Full server log (last 40 lines):"
echo "  ----------------------------------"
tail -40 "$LOGFILE" | sed 's/^/  /'

echo ""
echo "=================================================="
echo "  Paste everything between ==== lines to Claude."
echo "=================================================="
