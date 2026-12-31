# Runs one recorded example against a generated shell file. cwd: the case folder. Runs under bash 3.2+ and zsh 5.9, with jq.
# Files in the folder: tool.sh params.json settings.json routes.json adapters.sh, store/ (before), and the flags no_store, store_fail.json,
# fake_clock, stream, env.json (variables to export), today (the pinned date). It writes result.json: the same shape as the Python replay (json or fail, flags, notes, log, store_after, elapsed).
[ -z "${ZSH_VERSION:-}" ] || emulate -R ksh
C=${1:-$PWD}; LOG=$C/log.jsonl; SB=$C/store
export TOOLDEF_NO_MAIN=1
. "$C/tool.sh"
: > "$LOG"; mkdir -p "$C/cnt" "$SB"; echo 0 > "$C/clock"
[ ! -f "$C/adapters.sh" ] || . "$C/adapters.sh"
tooldef_http() {             # replays the exchanges of the example: the k-th request to a route gets its k-th reply
  jq -nc --arg m "$1" --arg p "$3" --arg q "$4" --arg b "$5" '{method: $m, path: $p} + (if $q != "" then {query: ($q | fromjson)} else {} end) + (if $b != "" then {json: ($b | fromjson)} else {} end)' >> "$LOG"
  r_i=$(jq -r --arg m "$1" --arg p "$3" 'map(.method == $m and .path == $p) | index(true) // empty' "$C/routes.json")
  if [ -z "$r_i" ]; then echo "S 404"; echo '{"error":"no route"}'; return 0; fi
  r_n=$(( $(cat "$C/cnt/$r_i" 2>/dev/null || echo 0) + 1 )); echo $r_n > "$C/cnt/$r_i"
  jq -r --argjson i "$r_i" --argjson n "$r_n" --arg mode "${7-}" '.[$i].replies as $rs | $rs[([$n, ($rs | length)] | min) - 1] as $r
    | if $r.error then "E " + $r.error + (if $r.message then " " + $r.message else "" end)
      else "S \($r.status)", (if ($r.body | type) == "array" and $mode != "" then
        ($r.body[] | if $mode == "sse" then "data: " + (if type == "string" then . else tojson end) else tojson end) else ($r.body | tojson) end) end' "$C/routes.json"
}
if [ -f "$C/fake_clock" ]; then
  tooldef_clock() { cat "$C/clock"; }
  tooldef_sleep() { echo $(( $(cat "$C/clock") + $1 )) > "$C/clock"; }
fi
td_hookfail() {              # op name: the failures that the example asks of the store binding
  if [ -f "$C/no_store" ]; then tooldef_fail store "no store binding was given for '$2'"; return 1; fi
  if [ -f "$C/store_fail.json" ] && jq -e --arg o "$1" '.ops | index($o)' "$C/store_fail.json" > /dev/null; then
    tooldef_fail "$(jq -r .kind "$C/store_fail.json")" "$2: $(jq -r '.message // "down"' "$C/store_fail.json")"; return 1
  fi
}
tooldef_store_get() { td_hookfail get "$1" || return 1; if [ -f "$SB/$1" ]; then TD_BODY=$(cat "$SB/$1"); else TD_BODY=; fi; }
tooldef_store_set() { td_hookfail set "$1" || return 1; printf '%s' "$4" > "$SB/$1"; }
tooldef_store_append() {
  td_hookfail append "$1" || return 1
  [ -f "$SB/$1" ] || echo '[]' > "$SB/$1"
  jq -c --argjson i "$3" '. + [$i]' "$SB/$1" > "$SB/$1.tmp" && mv "$SB/$1.tmp" "$SB/$1"
}
if [ -f "$C/today" ]; then tooldef_today() { cat "$C/today"; }; fi
if [ -f "$C/env.json" ]; then for k in $(jq -r 'keys[]' "$C/env.json"); do export "$k=$(jq -r --arg k "$k" '.[$k]' "$C/env.json")"; done; fi
TOOLDEF_SETTINGS=$(cat "$C/settings.json"); export TOOLDEF_SETTINGS
tooldef_main "$(cat "$C/params.json")" > "$C/stdout" 2> "$C/stderr"; echo $? > "$C/rc"
unset TD_JQ_FAIL_MATCH TD_JQ_FAIL_MODE      # the failing-jq stub (test_shell_large_values.py) acts only inside the tool
STORE=$(for f in "$SB"/*; do [ -f "$f" ] || continue; jq -c --arg n "${f##*/}" '{($n): .}' "$f"; done | jq -sc 'add // {}')
jq -n --slurpfile out "$C/stdout" --slurpfile err "$C/stderr" --argjson log "$(jq -sc . "$LOG")" --argjson store "$STORE" \
  --argjson el "$(cat "$C/clock")" --arg stream "$([ -f "$C/stream" ] && echo 1)" '
  ($err | map(select(type == "object" and has("fail"))) | .[0].fail) as $fail
  | ($err | map(select(type == "object" and has("flags"))) | .[0]) as $fl
  | {log: $log, store_after: $store, elapsed: $el}
  + (if $fail then {fail: $fail}
     elif $stream == "1" then {json: $out, flags: $fl.flags, notes: $fl.notes}
     else {json: $out[0].json, flags: $out[0].flags, notes: $out[0].notes} end)' > "$C/result.json"
