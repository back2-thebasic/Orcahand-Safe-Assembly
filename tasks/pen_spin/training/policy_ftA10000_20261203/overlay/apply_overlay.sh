#!/usr/bin/env bash
# Add task OrcaHandV1_PenSpin_Lab20261130v3n8_Clip2_DR (the task of released policy ftA 10000) to a training
# workspace extracted from the team repo (origin/share-penspin-handoff-20261201:
# tasks/pen_spin/training/handoff_20261201/training_workspace.tar.gz).
#
# Usage:
#   bash apply_overlay.sh [--check] [--force] [--no-verify] <workspace_root>
#     <workspace_root>  the extracted "orcahand_training_workspace" directory (it contains tasks/reorient/wuji-mjlab)
#     --check           dry run: print what would change, change nothing
#     --force           also replace files that differ from both the team tarball and this overlay (local edits);
#                       each one is first backed up to <file>.pre-overlay
#     --no-verify       skip the comparison against training_snapshot_wuji-mjlab.sha256 after applying
#
# Idempotent: files that already hold the overlay's bytes are left alone. Nothing outside the files listed in
# OVERLAY_FILES.tsv is ever written (apart from the .pre-overlay backups made by --force).
# Exit status: 0 = workspace matches the training snapshot, 1 = usage / payload / conflict error,
#              3 = applied, but files of the training snapshot are missing or different (listed).
# Works with macOS bash 3.2 and Linux bash; needs sha256sum or shasum.
set -euo pipefail

CHECK=0; FORCE=0; VERIFY=1; WS=""
while [ $# -gt 0 ]; do
  case "$1" in
    --check) CHECK=1 ;;
    --force) FORCE=1 ;;
    --no-verify) VERIFY=0 ;;
    -h|--help) sed -n '2,19p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    -*) echo "unknown option: $1" >&2; exit 1 ;;
    *) [ -z "$WS" ] || { echo "only one workspace root, got '$WS' and '$1'" >&2; exit 1; }; WS="$1" ;;
  esac
  shift
done
[ -n "$WS" ] || { echo "usage: bash apply_overlay.sh [--check] [--force] [--no-verify] <workspace_root>" >&2; exit 1; }

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MANIFEST="$HERE/OVERLAY_FILES.tsv"
SNAPSHOT="$HERE/training_snapshot_wuji-mjlab.sha256"
DEMO_REF="$HERE/../demonstration/reference"

sha256() {
  if command -v sha256sum >/dev/null 2>&1; then sha256sum "$1" | cut -d' ' -f1
  else shasum -a 256 "$1" | cut -d' ' -f1; fi
}

[ -d "$WS" ] || { echo "workspace root not found: $WS" >&2; exit 1; }
WS="$(cd "$WS" && pwd)"
LAB_CFG="tasks/reorient/wuji-mjlab/src/wuji_mjlab/tasks/pen_spin/config/orcahand_v1_lab20261130/env_cfgs.py"
if [ ! -f "$WS/$LAB_CFG" ]; then
  echo "not a training workspace root (missing $LAB_CFG): $WS" >&2
  if [ -d "$WS/orcahand_training_workspace" ]; then echo "did you mean: $WS/orcahand_training_workspace ?" >&2; fi
  exit 1
fi
[ -f "$MANIFEST" ] || { echo "missing $MANIFEST" >&2; exit 1; }

echo "overlay:   $HERE"
echo "workspace: $WS"
[ "$CHECK" = 1 ] && echo "mode:      --check (dry run, nothing is written)"

# ---- 1. the overlay payload itself must be intact
bad=0
while IFS="$(printf '\t')" read -r action group sha bytes base path; do
  case "$action" in ''|\#*) continue ;; esac
  if [ ! -f "$HERE/$path" ]; then echo "payload missing: $path" >&2; bad=1
  elif [ "$(sha256 "$HERE/$path")" != "$sha" ]; then echo "payload corrupted (sha256): $path" >&2; bad=1; fi
done < "$MANIFEST"
[ "$bad" = 0 ] || { echo "overlay payload check failed; re-copy the overlay directory" >&2; exit 1; }

# ---- 2. plan (nothing is written until every file has a safe action)
PLAN="$(mktemp "${TMPDIR:-/tmp}/overlay_plan.XXXXXX")"
trap 'rm -f "$PLAN"' EXIT
conflicts=0
while IFS="$(printf '\t')" read -r action group sha bytes base path; do
  case "$action" in ''|\#*) continue ;; esac
  dst="$WS/$path"
  if [ ! -e "$dst" ]; then op=ADD
  else
    cur="$(sha256 "$dst")"
    if [ "$cur" = "$sha" ]; then op=UNCHANGED
    elif [ "$action" = replace ] && [ "$cur" = "$base" ]; then op=REPLACE
    elif [ "$FORCE" = 1 ]; then op=FORCE
    else op=CONFLICT; conflicts=$((conflicts + 1)); fi
  fi
  printf '%s\t%s\t%s\n' "$op" "$group" "$path" >> "$PLAN"
done < "$MANIFEST"

if [ "$conflicts" -gt 0 ]; then
  echo
  echo "CONFLICT: these files differ from both the team tarball version and the overlay (local edits or another version):" >&2
  awk -F'\t' '$1=="CONFLICT"{print "  " $3}' "$PLAN" >&2
  echo "Nothing was changed. Inspect them, then re-run with --force (backs each one up to <file>.pre-overlay)." >&2
  exit 1
fi

# ---- 3. apply
echo
n_add=0; n_rep=0; n_same=0
while IFS="$(printf '\t')" read -r op group path; do
  src="$HERE/$path"; dst="$WS/$path"
  case "$op" in
    UNCHANGED) n_same=$((n_same + 1)); printf '  %-13s %-17s %s\n' unchanged "$group" "$path" ;;
    ADD|REPLACE|FORCE)
      label="$(echo "$op" | tr 'A-Z' 'a-z')"
      [ "$op" = FORCE ] && label="replace!"
      [ "$CHECK" = 1 ] && label="would-$label"
      printf '  %-13s %-17s %s\n' "$label" "$group" "$path"
      if [ "$CHECK" = 0 ]; then
        mkdir -p "$(dirname "$dst")"
        if [ "$op" = FORCE ]; then cp "$dst" "$dst.pre-overlay"; echo "             backup: $path.pre-overlay"; fi
        tmp="$dst.overlay-tmp.$$"
        cp "$src" "$tmp" && mv -f "$tmp" "$dst"
        [ "$(sha256 "$dst")" = "$(sha256 "$src")" ] || { echo "copy failed: $path" >&2; exit 1; }
      fi
      if [ "$op" = ADD ]; then n_add=$((n_add + 1)); else n_rep=$((n_rep + 1)); fi ;;
  esac
done < "$PLAN"
echo
if [ "$CHECK" = 1 ]; then
  echo "dry run: $n_add to add, $n_rep to replace, $n_same already up to date"
  exit 0
fi
echo "applied: $n_add added, $n_rep replaced, $n_same already up to date"

# ---- 4. optional cross-check with the copies shipped in ../demonstration/reference (same release)
if [ -d "$DEMO_REF" ]; then
  same=0; diff=0
  while IFS="$(printf '\t')" read -r action group sha bytes base path; do
    case "$action" in ''|\#*) continue ;; esac
    [ -f "$DEMO_REF/$path" ] || continue
    if [ "$(sha256 "$DEMO_REF/$path")" = "$sha" ]; then same=$((same + 1))
    else diff=$((diff + 1)); echo "  note: ../demonstration/reference/$path differs from the overlay copy"; fi
  done < "$MANIFEST"
  echo "cross-check with ../demonstration/reference: $same identical, $diff different"
fi

# ---- 5. compare the patched workspace with the code + data that trained ftA
if [ "$VERIFY" = 0 ] || [ ! -f "$SNAPSHOT" ]; then exit 0; fi
ok=0; missing=0; differ=0
MISS_LIST=""; DIFF_LIST=""
while read -r sha path; do
  case "$sha" in ''|\#*) continue ;; esac
  if [ ! -f "$WS/$path" ]; then missing=$((missing + 1)); MISS_LIST="$MISS_LIST
  missing:   $path"
  elif [ "$(sha256 "$WS/$path")" != "$sha" ]; then differ=$((differ + 1)); DIFF_LIST="$DIFF_LIST
  different: $path"
  else ok=$((ok + 1)); fi
done < "$SNAPSHOT"
echo "training snapshot (tasks/reorient/wuji-mjlab of the ftA training bundle): $ok identical, $missing missing, $differ different"
if [ $((missing + differ)) -gt 0 ]; then
  printf '%s%s\n' "$MISS_LIST" "$DIFF_LIST"
  echo "The workspace is NOT byte-identical to what trained ftA (see above)."
  exit 3
fi
echo "The workspace's wuji-mjlab code and the data this policy needs are byte-identical to what trained ftA."
echo
echo "Next (CPU is enough):"
echo "  python \"$HERE/smoke_test.py\" --workspace \"$WS\""
