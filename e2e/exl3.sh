#!/usr/bin/env bash
# e2e for localhostctl (exl3) — runs on the machine that owns the server.
# Destructive: switches the live model several times. Final state: the
# quality build, i.e. what was serving before the run.
set -u
cd "$(cd "$(dirname "$0")/.." && pwd)"
CLI=(bun src/cli/index.ts)
MODELS_DIR=~/.config/opencode/providers/exl3/models
PASS=0; FAIL=0

pass() { PASS=$((PASS+1)); echo "PASS  $1"; }
fail() { FAIL=$((FAIL+1)); echo "FAIL  $1 — $2"; }

json_ok() { # stdin: exactly one JSON object with ok:true
  bun -e 'let d="";process.stdin.on("data",c=>d+=c);process.stdin.on("end",()=>{try{const v=JSON.parse(d);if(!v||v.ok!==true)process.exit(1)}catch(e){process.exit(1)}})'
}
json_id() { # stdin: envelope → .data.id or ""
  bun -e 'let d="";process.stdin.on("data",c=>d+=c);process.stdin.on("end",()=>{try{const v=JSON.parse(d);process.stdout.write(v&&v.data&&v.data.id?v.data.id:"")}catch(e){process.exit(1)}})'
}
loaded_id() { "${CLI[@]}" loaded exl3 --json 2>/dev/null | json_id; }
served_of() { grep -E '^\s*model_name:' "$MODELS_DIR/$1.yml" | head -1 | awk '{print $2}'; }

GEMMA_ID=gemma-4-31b-exl3-6.00bpw
QUALITY_ID=Qwen3.8-27B-exl3-6.00bpw-quality
GEMMA_SERVED=$(served_of "$GEMMA_ID")
QUALITY_SERVED=$(served_of "$QUALITY_ID")
echo "plan: gemma serves as '$GEMMA_SERVED', quality serves as '$QUALITY_SERVED'"
echo "starting state: $(loaded_id)"
echo

# T1 status (human)
out=$("${CLI[@]}" status 2>&1); rc=$?
[ $rc -eq 0 ] && echo "$out" | grep -q "exl3" && pass "T1 status (human)" || fail "T1 status" "exit $rc: $out"

# T2 status --json
out=$("${CLI[@]}" status --json 2>/dev/null); rc=$?
[ $rc -eq 0 ] && echo "$out" | json_ok && pass "T2 status --json" || fail "T2 status --json" "exit $rc"

# T3 models
out=$("${CLI[@]}" models exl3 2>&1); rc=$?
[ $rc -eq 0 ] && echo "$out" | grep -q "$GEMMA_ID" && pass "T3 models exl3" || fail "T3 models" "exit $rc: $out"

# T4 loaded --json
out=$("${CLI[@]}" loaded exl3 --json 2>/dev/null); rc=$?
[ $rc -eq 0 ] && echo "$out" | json_ok && pass "T4 loaded --json" || fail "T4 loaded --json" "exit $rc"

# T5 switch to gemma
t0=$(date +%s)
out=$("${CLI[@]}" ensure exl3 "$GEMMA_ID" 2>e2e-err.log); rc=$?
t1=$(date +%s)
now=$(loaded_id)
[ $rc -eq 0 ] && [ "$now" = "$GEMMA_SERVED" ] \
  && pass "T5 ensure→gemma (switch in $((t1-t0))s)" \
  || fail "T5 ensure→gemma" "exit $rc, serving '$now', stderr: $(tail -1 e2e-err.log)"

# T6 idempotent no-op
t0=$(date +%s)
out=$("${CLI[@]}" ensure exl3 "$GEMMA_ID" 2>/dev/null); rc=$?
t1=$(date +%s)
now=$(loaded_id)
[ $rc -eq 0 ] && [ $((t1-t0)) -lt 20 ] && [ "$now" = "$GEMMA_SERVED" ] \
  && pass "T6 ensure gemma again (no-op in $((t1-t0))s)" \
  || fail "T6 idempotent" "exit $rc, $((t1-t0))s, serving '$now'"

# T7 unknown model: refused, server untouched
out=$("${CLI[@]}" ensure exl3 no-such-model 2>/dev/null); rc=$?
now=$(loaded_id)
[ $rc -eq 1 ] && [ "$now" = "$GEMMA_SERVED" ] \
  && pass "T7 ensure bogus (exit 1, server untouched)" \
  || fail "T7 ensure bogus" "exit $rc, serving '$now'"

# T8 switch back to quality
t0=$(date +%s)
out=$("${CLI[@]}" ensure exl3 "$QUALITY_ID" 2>e2e-err.log); rc=$?
t1=$(date +%s)
now=$(loaded_id)
[ $rc -eq 0 ] && [ "$now" = "$QUALITY_SERVED" ] \
  && pass "T8 ensure→quality (switch in $((t1-t0))s)" \
  || fail "T8 ensure→quality" "exit $rc, serving '$now', stderr: $(tail -1 e2e-err.log)"

# T9 stop
out=$("${CLI[@]}" stop exl3 2>e2e-err.log); rc=$?
sleep 2
state=$("${CLI[@]}" status exl3 2>/dev/null | awk '{print $2}')
now=$(loaded_id)
[ $rc -eq 0 ] && [ "$state" = "stopped" ] && [ -z "$now" ] \
  && pass "T9 stop" \
  || fail "T9 stop" "exit $rc, state '$state', loaded '$now', stderr: $(tail -1 e2e-err.log)"

# T10 stop again: already stopped is still success
out=$("${CLI[@]}" stop exl3 2>/dev/null); rc=$?
[ $rc -eq 0 ] && pass "T10 stop when stopped (exit 0)" || fail "T10 stop twice" "exit $rc"

# T11 start resumes the last-served model
t0=$(date +%s)
out=$("${CLI[@]}" start exl3 2>e2e-err.log); rc=$?
t1=$(date +%s)
now=$(loaded_id)
[ $rc -eq 0 ] && [ "$now" = "$QUALITY_SERVED" ] \
  && pass "T11 start resumes quality ($((t1-t0))s)" \
  || fail "T11 start" "exit $rc, serving '$now', stderr: $(tail -1 e2e-err.log)"

# T12 stop, then ensure from stopped state
"${CLI[@]}" stop exl3 >/dev/null 2>&1
t0=$(date +%s)
out=$("${CLI[@]}" ensure exl3 "$GEMMA_ID" 2>e2e-err.log); rc=$?
t1=$(date +%s)
now=$(loaded_id)
[ $rc -eq 0 ] && [ "$now" = "$GEMMA_SERVED" ] \
  && pass "T12 ensure from stopped ($((t1-t0))s)" \
  || fail "T12 ensure from stopped" "exit $rc, serving '$now', stderr: $(tail -1 e2e-err.log)"

# T13 concurrent ensures: second must wait on the lock, both succeed
"${CLI[@]}" ensure exl3 "$QUALITY_ID" >/tmp/e2e-a.log 2>&1 &
pid_a=$!
sleep 5
t0=$(date +%s)
"${CLI[@]}" ensure exl3 "$QUALITY_ID" >/tmp/e2e-b.log 2>&1
rc_b=$?
t1=$(date +%s)
wait $pid_a; rc_a=$?
now=$(loaded_id)
[ $rc_a -eq 0 ] && [ $rc_b -eq 0 ] && [ "$now" = "$QUALITY_SERVED" ] \
  && pass "T13 concurrent ensure (B waited $((t1-t0))s on lock)" \
  || fail "T13 concurrent" "a=$rc_a b=$rc_b serving '$now' (b: $(tail -1 /tmp/e2e-b.log))"

# T14 usage and unsupported operations
"${CLI[@]}" >/dev/null 2>&1; r1=$?
"${CLI[@]}" frobnicate >/dev/null 2>&1; r2=$?
"${CLI[@]}" status bogus >/dev/null 2>&1; r3=$?
"${CLI[@]}" ensure exl3 >/dev/null 2>&1; r4=$?
"${CLI[@]}" ensure llamacpp some-model >/dev/null 2>&1; r5=$?
"${CLI[@]}" models comfyui >/dev/null 2>&1; r6=$?
[ "$r1$r2$r3$r4$r5$r6" = "222222" ] \
  && pass "T14 usage/unsupported (all exit 2)" \
  || fail "T14 usage" "exits: $r1 $r2 $r3 $r4 $r5 $r6"

# T15 ensure --json (idempotent), machine-parseable
out=$("${CLI[@]}" ensure exl3 "$QUALITY_ID" --json 2>/dev/null); rc=$?
[ $rc -eq 0 ] && echo "$out" | json_ok && pass "T15 ensure --json" || fail "T15 ensure --json" "exit $rc: $out"

echo
echo "final state: $(loaded_id)"
echo "RESULT: $PASS passed, $FAIL failed"
[ $FAIL -eq 0 ]