#!/usr/bin/env bash
# Orchestrates per-service cleanup analysis across remaining mccully-construction-suite services.
# Runs sequentially so Ollama isn't fighting itself for GPU.
# Expects ollama serve to be up and all models present.

set -u

REPO="/Users/mccully/projects/mccully-construction-suite"
ANALYZER="/Users/mccully/projects/joist-llm/scripts/cleanup_analyzer.py"
CLEANUP_DIR="$REPO/.cleanup"
TOP_LOG="$CLEANUP_DIR/orchestrator.log"

# Order matters: foundational first, largest last.
SERVICES=(
  "shared-libraries"
  "bid-tracking"
  "analytics-intelligence"
  "web-application"
)

log() {
  printf '[%s] %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$*" | tee -a "$TOP_LOG"
}

mkdir -p "$CLEANUP_DIR"
: > "$TOP_LOG"

log "Orchestrator start. Services: ${SERVICES[*]}"

# Sanity: ollama reachable
if ! curl -sf http://localhost:11434/api/tags >/dev/null 2>&1; then
  log "FATAL: ollama not reachable at localhost:11434"
  exit 2
fi
log "Ollama reachable."

for svc in "${SERVICES[@]}"; do
  svc_out="$CLEANUP_DIR/$svc"
  if [ -f "$svc_out/SUMMARY.md" ]; then
    log "$svc: SUMMARY.md already exists, skipping (delete to re-run)."
    continue
  fi
  mkdir -p "$svc_out"
  log "$svc: starting."
  start=$(date +%s)
  python3 "$ANALYZER" \
    --repo "$REPO" \
    --target "$svc" \
    --exclude "archive,__pycache__,node_modules,static,templates" \
    --out ".cleanup/$svc" \
    --tracks 1,2,3,4,5,6,7 \
    >> "$svc_out/orchestrator.out" 2>&1
  rc=$?
  dur=$(( $(date +%s) - start ))
  if [ $rc -eq 0 ]; then
    log "$svc: done (${dur}s, rc=0)."
  else
    log "$svc: FAILED (${dur}s, rc=$rc). Check $svc_out/orchestrator.out"
  fi
done

log "Orchestrator complete. See per-service SUMMARY.md files."
