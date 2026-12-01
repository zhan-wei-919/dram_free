#!/usr/bin/env bash
# Resume a SIGSTOPped process once no run_rerun.sh is active.
#   usage: resume_after_run.sh PID STARTTIME PATTERN LOGFILE
# STARTTIME is field 22 of /proc/PID/stat. It and PATTERN must still match, so a
# reused PID is never signalled.
set -u
PID="$1"; START="$2"; PATTERN="$3"; LOG="$4"
sleep 20 # give the run time to start
while pgrep -f '^bash ./scripts/run_rerun' >/dev/null; do sleep 15; done
now="$(awk '{sub(/^.*\) /, ""); print $20}' "/proc/${PID}/stat" 2>/dev/null)"
if [[ "${now}" == "${START}" ]] && tr '\0' ' ' < "/proc/${PID}/cmdline" | grep -qF -- "${PATTERN}"; then
  kill -CONT "${PID}"
  sleep 2
  echo "$(date) resumed ${PID}, state=$(ps -o stat= -p "${PID}")" >> "${LOG}"
else
  echo "$(date) ${PID} is gone or different; nothing signalled" >> "${LOG}"
fi
