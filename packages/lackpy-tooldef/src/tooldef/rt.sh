# tooldef shell runtime. Pasted at the top of each generated file. bash 3.2 or later, and zsh 5.9 in ksh mode.
# No namerefs, no associative arrays, no eval. A value from outside reaches jq through --arg, never through the program text.
[ -z "${ZSH_VERSION:-}" ] || emulate -R ksh
LC_COLLATE=C; export LC_COLLATE
TD_US=$'\037'
TD_VAL='@value@'                 # marks a decode message that is kind value, not protocol (an argument beyond 2**53 - 1, R98)
TD_HARD=
TD_FK=(); TD_FM=(); TD_NOTES=()
TOOLDEF_FAIL_KIND=; TOOLDEF_FAIL_MESSAGE=; TOOLDEF_FAIL_STATUS=
TOOLDEF_RESULT=; TOOLDEF_RESULT_LIST=()

# ---- failures (spec 8.1.3) ------------------------------------------------------------------------
tooldef_fail() { TOOLDEF_FAIL_KIND=$1; TOOLDEF_FAIL_MESSAGE=${2-}; TOOLDEF_FAIL_STATUS=${3-}; TD_HARD=; return 1; }
td_hard() { tooldef_fail "$@"; TD_HARD=1; return 1; }       # index and value: attempt does not catch them (8.3.6)
td_flag() { TD_FK[${#TD_FK[@]}]=$1; TD_FM[${#TD_FM[@]}]=$2; }
td_note() { TD_NOTES[${#TD_NOTES[@]}]=$1; }

# ---- requirements (14.3.3, 14.3.4) ------------------------------------------------------------------
td_install_hint() {          # name -> the install command for this platform
  case "$(uname -s 2>/dev/null)" in
    Darwin) echo "brew install $1" ;;
    *) if command -v apt-get >/dev/null 2>&1; then echo "sudo apt-get install $1"
       elif command -v dnf >/dev/null 2>&1; then echo "sudo dnf install $1"
       elif command -v apk >/dev/null 2>&1; then echo "sudo apk add $1"
       elif command -v pacman >/dev/null 2>&1; then echo "sudo pacman -S $1"
       else echo "install $1 with your package manager"; fi ;;
  esac
}
tooldef_requirements() {     # [--install]: name each run-time requirement; install only with --install
  local_missing=0
  for r in jq curl; do
    if command -v "$r" >/dev/null 2>&1; then echo "ok       $r: $(command -v "$r")"
    else
      local_missing=1; echo "MISSING  $r: $(td_install_hint "$r")"
      if [ "${1-}" = "--install" ]; then       # the installer runs only when the person set TOOLDEF_ALLOW_INSTALL=1 (14.3.23, R110)
        if [ "${TOOLDEF_ALLOW_INSTALL:-}" = 1 ]; then $(td_install_hint "$r") || echo "failed   $r" >&2
        else echo "not run  $r: set TOOLDEF_ALLOW_INSTALL=1 to run: $(td_install_hint "$r")"; fi
      fi
    fi
  done
  if [ -n "${BASH_VERSION:-}" ]; then echo "ok       bash $BASH_VERSION (3.2 or later)"
  elif [ -n "${ZSH_VERSION:-}" ]; then echo "ok       zsh $ZSH_VERSION (5.9 tested)"
  else echo "warning  an unknown shell"; fi
  return $local_missing
}
td_need_jq() {
  command -v jq >/dev/null 2>&1 || { echo "tooldef: jq is required. Install it: $(td_install_hint jq). Check: --check" >&2; return 127; }
}

# ---- reading the items jq prints: each ends in U+001F -------------------------------------------------
# A list reader: td_open puts TD_O on a free descriptor (3 to 6, 8 or 9), td_get reads one item from it, td_close frees it. Each read is linear in
# the item (a read that cut the rest of TD_O each time cost the length of the whole list). The descriptor number is a literal in each exec (no eval, and bash 3.2 has no {fd}), and one
# digit, because zsh 5.9 reads "exec 61<<<x" as the command 61. Descriptor 7 belongs to the stream reader. A descriptor that is already open (the
# caller's, or the reader of an open list) is skipped; td_close frees the newest one that td_open took.
TD_FD=; TD_FDS=
td_open() {                  # TD_O -> a reader on a free descriptor in TD_FD; TD_O is emptied
  TD_FD=
  for td_of in 3 4 5 6 8 9; do
    if ! { true <&"$td_of"; } 2>/dev/null; then TD_FD=$td_of; break; fi
  done
  case $TD_FD in
    3) exec 3<<<"$TD_O" ;; 4) exec 4<<<"$TD_O" ;; 5) exec 5<<<"$TD_O" ;; 6) exec 6<<<"$TD_O" ;; 8) exec 8<<<"$TD_O" ;; 9) exec 9<<<"$TD_O" ;;
    *) TD_O=; TD_FD=${TD_FDS##* }; td_hard value "no free descriptor for a list"; return 1 ;;      # the open lists stay as they were
  esac
  if [ $? -ne 0 ]; then TD_O=; TD_FD=${TD_FDS##* }; td_hard value "cannot open a list reader"; return 1; fi         # exec failed (no room for the here-string)
  TD_O=; TD_FDS="$TD_FDS $TD_FD"
}
td_get() {                   # the next item -> TD_ITEM. Fails only when nothing was left. A last item with no separator is the rest of the text.
  TD_ITEM=
  IFS= read -r -d "$TD_US" TD_ITEM <&"$TD_FD" && return 0
  TD_ITEM=${TD_ITEM%$'\n'}                  # the here-string adds a newline to what read gives at the end
  [ -n "$TD_ITEM" ]
}
td_close() {                 # free the newest reader; TD_FD goes back to the reader below it
  td_of=${TD_FDS##* }
  case $td_of in
    3) exec 3<&- ;; 4) exec 4<&- ;; 5) exec 5<&- ;; 6) exec 6<&- ;; 8) exec 8<&- ;; 9) exec 9<&- ;;
  esac
  TD_FDS=${TD_FDS% *}; TD_FD=${TD_FDS##* }
  return 0
}
td_join() {                  # sep items... -> TD_R. One printf joins the items (a string built by `s="$s$x"` in a loop copies the whole string each time;
  # a loop that fills an array is slow in zsh). The separator is the format of printf, with `\` and `%` doubled, so each item is followed by it; the last one is cut off.
  # `[%]` and not `%`: zsh reads a bare `%` in a pattern as an anchor. IFS is not read. printf cannot fail here: the variable name is fixed, and a read-only TD_R stops the shell at the first `TD_R=`.
  TD_R=; td_js=$1; shift; [ $# -gt 0 ] || return 0
  td_jf=${td_js//[\\]/\\\\}; td_jf=${td_jf//[%]/%%}
  printf -v TD_R "%s$td_jf" "$@"; TD_R=${TD_R%"$td_js"}
}
td_nous() { case $1 in *"$TD_US"*) tooldef_fail protocol "a string holds the field separator U+001F"; return 1 ;; esac; }       # 14.3.9
td_isint() {                 # optional - then digits, at most 2**53 - 1 (14.3.8)
  case $1 in ''|-|*[!0-9-]*|?*-*) return 1 ;; esac
  td_d=${1#-}
  [ ${#td_d} -le 16 ] && [ $((10#$td_d)) -le 9007199254740991 ]
}
# a failure message built from outside text: at most 500 code points, then each code point of the clean set (spec 3.3.2.1) becomes U+FFFD. The
# set is this literal list of ranges, merged and sorted, the same in every target; no \p{...} class, because its set changes with the jq build.
# jq cannot hold a lone surrogate, so U+D800 to U+DFFF never reaches the list. The same filter runs in the decoder.
TD_CLEAN='def clean: [[0,31],[127,159],[173,173],[847,847],[1536,1541],[1564,1564],[1757,1757],[1807,1807],[2192,2193],[2274,2274],[4447,4448],[6158,6158],[8203,8207],[8232,8238],[8288,8303],[12644,12644],[55296,63743],[64976,65007],[65039,65039],[65279,65279],[65529,65531],[65534,65535],[69821,69821],[69837,69837],[78896,78911],[113824,113827],[119155,119162],[131070,131071],[196606,196607],[262142,262143],[327678,327679],[393214,393215],[458750,458751],[524286,524287],[589822,589823],[655358,655359],[720894,720895],[786430,786431],[851966,851967],[917502,917503],[917505,917505],[917536,917631],[983038,1114111]] as $r | .[0:500] | explode | map(. as $c | if any($r[]; $c >= .[0] and $c <= .[1]) then 65533 else . end) | implode; '
td_jx() {                    # text jq-options... program -> TD_R. The text goes in on stdin (one argument over 128 KB is refused by the kernel, 14.3.22).
  # The program prints U+001F as its last output, and the shell adds K only when jq exited 0. Both marks must be there; else the tool fails with kind
  # value. So a jq that fails, that is killed, or that exits 0 with no output cannot give an empty or a cut value (R109, R110).
  local_t=$1; shift
  TD_R=$(printf '%s' "$local_t" | jq "$@" 2>/dev/null && printf K)
  if [ "${TD_R: -2}" != "${TD_US}K" ]; then TD_R=; td_hard value "a jq call failed or gave no end mark"; return 1; fi
  TD_R=${TD_R%"$TD_US"K}
}
td_jr() {                    # text jq-options... program -> TD_R: as td_jx, with the text as $s. jq 1.7.0 and 1.7.1 read raw standard input (-R) in blocks and break a multibyte
  td_jx "$1" -nj --rawfile s /dev/stdin "${@:2}"        # character at a block edge (U+FFFD), so the raw text is read by --rawfile
}
td_clean() {                 # text -> TD_R: cut to 500 code points and cleaned (a trailing newline is kept)
  td_jr "$1" "$TD_CLEAN"'$s | clean | (., "\u001f")'
}
td_first() {                 # text -> TD_R: trimmed of U+0009 to U+000D and U+0020, the part before the first U+000A, at most 200 code points
  # The text goes in on stdin: a 1 MB text as one --arg is refused by the kernel (128 KB for one argument). The trim looks for the first and the last
  # character that is not in the list, with no regex: a "[ws]+$" regex is quadratic on a long run of white space.
  td_jr "$1" '$s | explode as $c | ($c | length) as $n | def keep: ($c[.] | (. < 9 or . > 13) and . != 32);
    (first(range(0; $n) | select(keep)) // $n) as $a | (first(range($n - 1; $a - 1; -1) | select(keep)) // ($a - 1)) as $b
    | ($c[$a:$b + 1] | implode) | (split("\n")[0] // "") | .[0:200] | (., "\u001f")'
}
td_clean_fail() { td_clean "$TOOLDEF_FAIL_MESSAGE" || return 1; TOOLDEF_FAIL_MESSAGE=$TD_R; }      # text that a binding or an adapter gave
td_cause() {                 # head-rest default -> TD_R: the text after the kind in a transport head, else the default; cleaned
  local_c=${1# }; [ -n "$local_c" ] || local_c=$2
  td_clean "$local_c"
}
td_isbool() { case $1 in 0|1) return 0 ;; esac; return 1; }
# Text of only these printable ASCII characters (no double quote, no backslash), each written out here because a range depends on the locale, is its own
# JSON string with no jq. The empty text is plain too (its string is ""). Any other text goes through jq. One jq process for each string was most of the time of a long list.
TD_PLAIN=$'] !#$%&\'()*+,./0123456789:;<=>?@ABCDEFGHIJKLMNOPQRSTUVWXYZ[^_`abcdefghijklmnopqrstuvwxyz{|}~-'
td_jstr() {
  case $1 in
    *[!$TD_PLAIN]*) td_jr "$1" '$s | tojson | (., "\u001f")' || { TD_J=; return 1; }; TD_J=$TD_R ;;
    *) TD_J="\"$1\"" ;;
  esac
}
td_q() {                     # percent-encode as Python quote(safe=""): jq 1.6 leaves ! * ' ( ) bare, jq 1.7 and later encode them
  td_jr "$1" '$s | @uri|gsub("!";"%21")|gsub("\\*";"%2A")|gsub("\u0027";"%27")|gsub("\\(";"%28")|gsub("\\)";"%29") | (., "\u001f")' || { TD_Q=; return 1; }
  TD_Q=$TD_R
}
td_len() { td_jr "$1" '$s | length | (., "\u001f")'; }
td_strip() {                 # text -> TD_R: without the white space at both ends; the text goes in on stdin, and no regex has an end anchor (3.3.2.3, 14.3.22)
  td_jr "$1" '$s | explode as $c | ($c | length) as $n
    | def keep: ($c[.] | (. < 9 or . > 13) and . != 32 and . != 133 and . != 160 and . != 5760 and (. < 8192 or . > 8202) and . != 8232 and . != 8233 and . != 8239 and . != 8287 and . != 12288);
    (first(range(0; $n) | select(keep)) // $n) as $a | (first(range($n - 1; $a - 1; -1) | select(keep)) // ($a - 1)) as $b | $c[$a:$b + 1] | implode | (., "\u001f")'
}
td_split() {                 # text sep -> TD_L; split of the empty text is one empty item, as in Python. Text and separator go in on stdin, joined by U+001F.
  if [ -z "$2" ]; then td_hard value "empty separator"; return 1; fi         # Python raises ValueError for a split on the empty separator (R112)
  if [ -z "$1" ]; then TD_L=(""); return 0; fi
  td_nous "$1$2" || return 1
  td_jr "$1$TD_US$2" '$s | split("\u001f") as $p | $p[0] | split($p[1]) | map(. + "\u001f") | join("") | (., "\u001f")' || return 1
  TD_O=$TD_R; TD_L=(); td_sk=0
  set --                      # bash 3.2 and 4.3 copy the positional parameters at each call that a function makes, and $1 is the whole text: each td_get would cost time in step with the text
  td_open || return 1
  while td_get; do TD_L[$td_sk]=$TD_ITEM; td_sk=$((td_sk+1)); done
  td_close
}
td_pad() {                   # text width -> TD_R; the text goes in on stdin, the width is a number in the safe range
  td_jr "$1" --arg w "$2" '$s as $t | (if ($t|startswith("-")) then "-" + ($t[1:] | ("0" * (($w|tonumber) - 1 - length)) + .) else ("0" * (($w|tonumber) - ($t|length))) + $t end) | (., "\u001f")'
}
td_jsonint() {               # Json text -> TD_R (digits) and TD_NONE (1 if not a whole number in range) (R85.6)
  td_jx "$1" -j 'if type=="number" and . == floor and (. >= -9007199254740991 and . <= 9007199254740991) then (floor | tostring) else "x" end | (., "\u001f")' || return 1
  if td_isint "$TD_R"; then TD_NONE=0; else TD_NONE=1; TD_R=0; fi
}

# ---- int arithmetic stays in the safe range (7.2.11, 7.2.12) -----------------------------------------
td_range() { if [ "$TD_R" -gt 9007199254740991 ] || [ "$TD_R" -lt -9007199254740991 ]; then td_hard value "$TD_R is beyond 2**53 - 1"; return 1; fi; }
td_add() { TD_R=$(($1+$2)); td_range; }
td_sumstep() {              # one addition of sum: a partial sum beyond 2**62 fails value, so no 64-bit wrap can reach the final range check (14.3.17).
  TD_R=$(($1+$2))              # 2**62 is where a partial sum is still exact in 64 bits, each item being at most 2**53 - 1. Rule 14.3.17 says "the safe range";
  if [ "$TD_R" -gt 4611686018427387904 ] || [ "$TD_R" -lt -4611686018427387904 ]; then td_hard value "a partial sum is beyond 2**62"; return 1; fi
}
td_sub() { TD_R=$(($1-$2)); td_range; }
td_mul() {
  TD_R=$(($1*$2))
  if [ "$1" -ne 0 ] && [ $((TD_R/$1)) -ne "$2" ]; then td_hard value "the product is beyond 2**53 - 1"; return 1; fi
  td_range
}
td_floordiv() {
  [ "$2" -ne 0 ] || { td_hard value "integer division or modulo by zero"; return 1; }
  td_m=$(($1%$2)); TD_R=$(($1/$2))
  if [ "$td_m" -ne 0 ] && [ $(( ($td_m < 0) != ($2 < 0) )) -eq 1 ]; then TD_R=$((TD_R-1)); fi
  td_range
}
td_mod() {
  [ "$2" -ne 0 ] || { td_hard value "integer division or modulo by zero"; return 1; }
  TD_R=$(($1%$2))
  if [ "$TD_R" -ne 0 ] && [ $(( ($TD_R < 0) != ($2 < 0) )) -eq 1 ]; then TD_R=$((TD_R+$2)); fi
  td_range
}
td_index() {                 # count index -> TD_I, with the Python meaning of a negative index; else kind index (R27)
  TD_I=$2; if [ "$TD_I" -lt 0 ]; then TD_I=$(($1+TD_I)); fi
  if [ "$TD_I" -lt 0 ] || [ "$TD_I" -ge "$1" ]; then td_hard index "list index out of range"; return 1; fi
}

# ---- settings, clock ---------------------------------------------------------------------------------
td_setting() {               # name type default-json env-is-set env-value -> TD_R as text; bool as 1 or 0. The order is 14.3.14.
  if [ -n "$4" ]; then
    case $2 in
      str) td_nous "$5" || { TOOLDEF_FAIL_MESSAGE="setting $1: a string holds the field separator U+001F"; return 1; }; TD_R=$5 ;;
      int) td_isint "$5" || { tooldef_fail protocol "setting $1: the environment value is not an int"; return 1; }
           if [ "${5#-}" = "$5" ]; then TD_R=$((10#$5)); else TD_R=-$((10#${5#-})); fi ;;
      bool) case $5 in true) TD_R=1 ;; false) TD_R=0 ;; *) tooldef_fail protocol "setting $1: the environment value is not true or false"; return 1 ;; esac ;;
    esac
    return 0
  fi
  td_jr "${TOOLDEF_SETTINGS:-{\}}" --arg n "$1" --arg t "$2" --argjson d "$3" '
    $s as $raw | (try [$raw | fromjson] catch null) as $w
    | (if $w == null then "eTOOLDEF_SETTINGS is not JSON" else ($w[0]
      | try (if type != "object" then error("TOOLDEF_SETTINGS is not a JSON object") else . end
        | (if has($n) then .[$n] else $d end) as $v
        | "o" + (if $t == "str" then (if ($v|type) == "string" then (if ($v|contains("\u001f")) then error("setting " + $n + ": a string holds the field separator U+001F") else $v end) else error("setting " + $n + ": expected str, got " + ($v|type)) end)
          elif $t == "int" then (if ($v|type) == "number" and $v == ($v|floor) and $v >= -9007199254740991 and $v <= 9007199254740991 then ($v|floor|tostring)
            else error("setting " + $n + ": expected an int within 2**53 - 1") end)
          else (if ($v|type) == "boolean" then (if $v then "1" else "0" end) else error("setting " + $n + ": expected bool, got " + ($v|type)) end) end))
      catch ("e" + (if type == "string" then . else tojson end))) end) | (., "\u001f")' || return 1
  case $TD_R in o*) TD_R=${TD_R#o} ;; e*) tooldef_fail protocol "${TD_R#e}"; return 1 ;; *) tooldef_fail protocol "TOOLDEF_SETTINGS is not JSON"; return 1 ;; esac
}
tooldef_clock() { date +%s; }
tooldef_today() { jq -nr 'now | localtime | strftime("%Y-%m-%d")'; }      # local date; a test replaces it. No `date`: GNU and BSD differ (14.3.16)
td_isodate() {               # days-ago -> TD_R: YYYY-MM-DD, counted from noon so a day is a day
  local_d=$(tooldef_today) && [ -n "$local_d" ] || { td_hard value "the clock could not be read"; return 1; }
  td_jr "$local_d" --argjson n "$1" '(($s + "T12:00:00Z") | fromdate) - ($n * 86400) | strftime("%Y-%m-%d") | (., "\u001f")'
}
tooldef_sleep() { sleep "$1"; }

# ---- transport (3.6, 10.4). tooldef_http prints "S <status>" or "E timeout [text]" or "E unreachable [text]", then the body. -----------
tooldef_http() {             # method base path query-json body-json timeout [stream-mode]
  local_cfg=; local_hdr=; local_url=
  td_base "$2" || return 0
  local_url=$TD_BASE$3
  if [ "$4" != "" ] && [ "$4" != "{}" ]; then
    td_jx "$4" -j 'to_entries | map("\(.key|@uri)=\(.value|tostring|@uri)") | join("&") | (., "\u001f")' || { echo "E value"; return 0; }
    local_url=$local_url"?"$TD_R
  fi
  td_auth || return 0                  # generated; sets TD_SECRET. The secret never enters argv: curl reads a config on a descriptor
  case $TD_SECRET in *[\"\\]*|*$'\n'*) echo "E unreachable"; return 0 ;; esac
  local_out=$(
    if [ -n "$TD_SECRET" ]; then
      printf '%s' "$5" | curl -sS -X "$1" -m "$6" -K <(printf 'header = "Authorization: Bearer %s"\n' "$TD_SECRET") \
        -H 'Content-Type: application/json' ${5:+--data-binary @-} -w '\n%{http_code}' "$local_url" 2>/dev/null
    else
      printf '%s' "$5" | curl -sS -X "$1" -m "$6" \
        -H 'Content-Type: application/json' ${5:+--data-binary @-} -w '\n%{http_code}' "$local_url" 2>/dev/null
    fi
  ); local_rc=$?
  if [ $local_rc -eq 28 ]; then echo "E timeout"; return 0; fi
  if [ $local_rc -ne 0 ]; then echo "E unreachable"; return 0; fi
  echo "S ${local_out##*$'\n'}"; local_b=${local_out%$'\n'*}; printf '%s\n' "$local_b"
}
td_bodyrange() {             # body-json -> a number in a request, at any depth, beyond 2**53 - 1 (or not finite) fails with kind value before the request (R85.4, R98)
  [ -n "$1" ] || return 0
  td_jx "$1" -j '[.. | numbers | select(. > 9007199254740991 or . < -9007199254740991)] | length == 0 | (., "\u001f")' || return 1
  [ "$TD_R" = true ] || { td_hard value "a number in the request is not finite or is beyond 2**53 - 1"; return 1; }
}
td_request() {               # method base path query body timeout -> TD_STATUS, TD_BODY; a non-2xx status fails (3.1)
  td_bodyrange "$5" || return 1
  TD_RESP=$(tooldef_http "$1" "$2" "$3" "$4" "$5" "$6")
  TD_HEAD=${TD_RESP%%$'\n'*}
  TD_BODY=${TD_RESP#*$'\n'}; [ "$TD_BODY" != "$TD_RESP" ] || TD_BODY=
  td_status "$1" "$3"
}
td_status() {
  case $TD_HEAD in
    "E value"*) td_hard value "a jq call failed while the request was built"; return 1 ;;
    "E timeout"*) td_cause "${TD_HEAD#E timeout}" "$1 $2" || return 1; tooldef_fail timeout "$TD_R"; return 1 ;;
    "S "[0-9][0-9][0-9]) TD_STATUS=${TD_HEAD#S } ;;
    *) td_cause "${TD_HEAD#E unreachable}" "$1 $2" || return 1; tooldef_fail unreachable "$TD_R"; return 1 ;;
  esac
  if [ "$TD_STATUS" -ge 200 ] && [ "$TD_STATUS" -lt 300 ]; then return 0; fi
  td_errmap "$TD_STATUS"                                   # generated: sets TD_KIND
  td_errtext || return 1                                   # generated: sets TD_TEXT from the error_text key, or empty
  [ -n "$TD_TEXT" ] || TD_TEXT="$1 $2: HTTP $TD_STATUS"
  tooldef_fail "${TD_KIND:-http}" "$TD_TEXT" "$TD_STATUS"; return 1
}
td_errtext_key() {           # key: the string at that key of an object body; a body that is not JSON gives no text (the program reads it as text and tries fromjson)
  td_jr "$TD_BODY" --arg k "$1" "$TD_CLEAN"'($s | try fromjson catch null) | if type=="object" and (.[$k]|type)=="string" then (.[$k]|clean) else "" end | (., "\u001f")' || return 1
  TD_TEXT=$TD_R
}
td_stream_open() {           # method base path query body timeout mode; a status that is not 2xx fails before any item
  td_bodyrange "$5" || return 1
  { exec 7<&-; } 2>/dev/null
  exec 7< <(tooldef_http "$1" "$2" "$3" "$4" "$5" "$6" "${7-}")
  IFS= read -r TD_HEAD <&7
  case $TD_HEAD in "S 2"*) return 0 ;; esac
  TD_BODY=$(cat <&7); exec 7<&-
  td_status "$1" "$3"
}
td_stream_next() {           # mode(sse|ndjson) done-marker -> TD_BODY (one item as JSON text); returns 1 at the end
  while :; do
    IFS= read -r TD_LINE <&7 || [ -n "$TD_LINE" ] || { exec 7<&-; return 1; }
    if [ "$1" = sse ]; then
      case $TD_LINE in "data:"*) TD_LINE=${TD_LINE#data:}; TD_LINE=${TD_LINE# } ;; *) continue ;; esac
      if [ "$TD_LINE" = "$2" ]; then exec 7<&-; return 1; fi
    fi
    [ -n "$TD_LINE" ] || continue
    TD_BODY=$TD_LINE; return 0
  done
}

# ---- adapters (8.4.4): a failure with a kind the adapter did not declare becomes kind adapter ---------------
td_adapter() {               # name declared-kinds fn args...
  local_n=$1; local_k=$2; local_f=$3; shift 3
  TOOLDEF_FAIL_KIND=; TOOLDEF_FAIL_MESSAGE=; TOOLDEF_FAIL_STATUS=; TOOLDEF_RESULT=; TOOLDEF_RESULT_LIST=()
  if "$local_f" "$@"; then return 0; fi
  case ",$local_k," in *",$TOOLDEF_FAIL_KIND,"*) [ -n "$TOOLDEF_FAIL_KIND" ] && { TD_HARD=; return 1; } ;; esac
  # an undeclared kind or a foreign failure becomes kind adapter (3.3.2.2): the part before the first U+000A, at most 200 code points, then the cut and the clean set
  td_first "${TOOLDEF_FAIL_MESSAGE-}" || return 1; local_m=$TD_R
  if [ -n "$TOOLDEF_FAIL_KIND" ]; then td_clean "adapter $local_n failed with the undeclared kind '$TOOLDEF_FAIL_KIND': $local_m" || return 1
  else td_clean "adapter $local_n failed: $local_m" || return 1; fi
  tooldef_fail adapter "$TD_R"; return 1
}

# ---- stores: the file binding (11.23 to 11.28) -------------------------------------------------------------
td_safe() { case $1 in ''|[._]*|*[!A-Za-z0-9._-]*) return 1 ;; esac; }
td_store_path() {            # name per islist -> TD_P
  local_root=${TOOLDEF_STATE:-${XDG_STATE_HOME:-$HOME/.local/state}/tooldef}
  td_safe "$1" || { tooldef_fail store "'$1' is not a safe store name"; return 1; }
  TD_P=$local_root
  if [ -n "$2" ]; then
    td_per "$2"; local_per=$TD_PER                    # generated: a case over the names the tool file declares
    [ -n "$local_per" ] || { tooldef_fail store "no value was given for per=$2"; return 1; }
    td_safe "$local_per" || { tooldef_fail store "'$local_per' is not a safe store name"; return 1; }
    TD_P=$TD_P/$local_per
  fi
  if [ "$3" = 1 ]; then TD_P=$TD_P/$1.jsonl; else TD_P=$TD_P/$1.json; fi
}
tooldef_store_get() {        # name per islist -> TD_BODY: the JSON text, empty when there is no value
  td_store_path "$1" "$2" "$3" || return 1
  TD_BODY=
  [ -e "$TD_P" ] || return 0
  if [ "$3" = 1 ]; then TD_BODY=$(jq -sc . "$TD_P" 2>/dev/null) || { tooldef_fail store "$1: the file is not JSON lines"; return 1; }
    [ -n "$TD_BODY" ] || { td_hard value "jq gave no output for the store file"; return 1; }
  else TD_BODY=$(cat "$TD_P") || { tooldef_fail store "$1: cannot read"; return 1; }; fi
}
tooldef_store_set() {        # name per islist json
  td_store_path "$1" "$2" "$3" || return 1
  ( umask 077; mkdir -p "${TD_P%/*}" && chmod 700 "${TD_P%/*}" ) 2>/dev/null || { tooldef_fail store "$1: cannot make the folder"; return 1; }
  local_tmp=$( umask 077; mktemp "${TD_P%/*}/.tmp-XXXXXX" ) || { tooldef_fail store "$1: cannot write"; return 1; }
  if [ "$3" = 1 ]; then
    td_jx "$4" -j 'map(tojson + "\n") | join("") | (., "\u001f")' || { rm -f "$local_tmp"; return 1; }
    printf '%s' "$TD_R" > "$local_tmp"
  else printf '%s' "$4" > "$local_tmp"; fi || { rm -f "$local_tmp"; tooldef_fail store "$1: cannot write"; return 1; }
  chmod 600 "$local_tmp"; mv -f "$local_tmp" "$TD_P" || { rm -f "$local_tmp"; tooldef_fail store "$1: cannot rename"; return 1; }
}
tooldef_store_append() {     # name per json
  td_store_path "$1" "$2" 1 || return 1
  ( umask 077; mkdir -p "${TD_P%/*}" && chmod 700 "${TD_P%/*}" ) 2>/dev/null || { tooldef_fail store "$1: cannot make the folder"; return 1; }
  ( umask 077; printf '%s\n' "$3" >> "$TD_P" ) 2>/dev/null || { tooldef_fail store "$1: cannot append"; return 1; }
}

# ---- output ---------------------------------------------------------------------------------------------
td_flags_json() {            # -> TD_J: {"flags": [...], "notes": [...]}. One stream on stdin: the number of flags, each kind and message, then each note; each ends in U+001F.
  local_i=0; local_a=(${#TD_FK[@]})
  while [ $local_i -lt ${#TD_FK[@]} ]; do
    td_nous "${TD_FK[$local_i]}${TD_FM[$local_i]}" || return 1
    local_a[${#local_a[@]}]=${TD_FK[$local_i]}; local_a[${#local_a[@]}]=${TD_FM[$local_i]}; local_i=$((local_i+1))
  done
  local_i=0
  while [ $local_i -lt ${#TD_NOTES[@]} ]; do
    td_nous "${TD_NOTES[$local_i]}" || return 1
    local_a[${#local_a[@]}]=${TD_NOTES[$local_i]}; local_i=$((local_i+1))
  done
  td_join "$TD_US" "${local_a[@]}"; local_s=$TD_R$TD_US          # each item ends in U+001F
  td_jr "$local_s" '$s | split("\u001f") as $p | ($p[0] | tonumber) as $n
    | {flags: [range(0; $n) | {kind: $p[1 + 2 * .], message: $p[2 + 2 * .]}], notes: $p[1 + 2 * $n : ($p | length) - 1]} | tojson | (., "\u001f")' || return 1
  TD_J=$TD_R
}
td_fail_json() {             # -> TD_J. If jq fails, the answer is still a fail JSON, by a fixed text.
  td_nous "$TOOLDEF_FAIL_KIND$TOOLDEF_FAIL_MESSAGE" || :          # a string with U+001F in a failure: the failure becomes protocol
  if td_jr "$TOOLDEF_FAIL_KIND$TD_US$TOOLDEF_FAIL_MESSAGE$TD_US$TOOLDEF_FAIL_STATUS" '$s | split("\u001f") as $p
    | {fail: ({kind: $p[0], message: $p[1]} + (if $p[2] == "" then {} else {status: ($p[2]|tonumber)} end))} | tojson | (., "\u001f")'; then TD_J=$TD_R
  else TD_J='{"fail":{"kind":"value","message":"a jq call failed or gave no end mark"}}'; fi
}
