# usage: run_all.sh ROOT shell-command...   Runs case_run.sh in each case folder of ROOT with the given shell, and records the shell version.
R=$1; shift; H=$(cd "$(dirname "$0")" && pwd)
"$@" -c 'echo "${BASH_VERSION:+bash $BASH_VERSION}${ZSH_VERSION:+zsh $ZSH_VERSION}"' > "$R/version.txt" || exit 1
for d in "$R"/*/; do (cd "$d" && "$@" "$H/case_run.sh" "$d" > /dev/null 2>&1); done
exit 0
