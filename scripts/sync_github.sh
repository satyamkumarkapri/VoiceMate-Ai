#!/usr/bin/env bash
# Safe, non-destructive GitHub synchronization helper for VoiceMate AI.
# Usage:
#   ./scripts/sync_github.sh --check   # Fetch only and report incoming commits (never modifies files)
#   ./scripts/sync_github.sh           # Fetch and fast-forward only if working tree is clean

set -euo pipefail

MODE="${1:-sync}"
BRANCH="$(git rev-parse --abbrev-ref HEAD)"
UPSTREAM="$(git rev-parse --abbrev-ref --symbolic-full-name '@{u}' 2>/dev/null || echo "origin/$BRANCH")"

echo "[VoiceMate Sync] Branch: $BRANCH | Tracking: $UPSTREAM"
git fetch origin --prune

BEHIND="$(git rev-list --count "HEAD..$UPSTREAM" 2>/dev/null || echo "0")"
AHEAD="$(git rev-list --count "$UPSTREAM..HEAD" 2>/dev/null || echo "0")"

echo "[VoiceMate Sync] Ahead: $AHEAD commit(s) | Behind: $BEHIND commit(s)"

if [ "$BEHIND" -gt 0 ]; then
  echo "[VoiceMate Sync] Incoming commits from $UPSTREAM:"
  git log --oneline "HEAD..$UPSTREAM"
fi

if [ "$MODE" = "--check" ]; then
  echo "[VoiceMate Sync] Check-only mode complete. Working tree untouched."
  exit 0
fi

if [ -n "$(git status --porcelain)" ]; then
  echo "[VoiceMate Sync] WARNING: Uncommitted local changes detected. Aborting automatic pull to protect your work."
  echo "Run 'git stash push -m \"wip\"' or commit your changes first."
  exit 1
fi

if [ "$BEHIND" -eq 0 ]; then
  echo "[VoiceMate Sync] Already up to date."
  exit 0
fi

if [ "$AHEAD" -gt 0 ]; then
  echo "[VoiceMate Sync] WARNING: Local branch has diverged ($AHEAD ahead, $BEHIND behind)."
  echo "Inspect with: git log --oneline --left-right HEAD...$UPSTREAM"
  echo "Merge safely with: git merge $UPSTREAM (never force-push over teammate commits)."
  exit 1
fi

echo "[VoiceMate Sync] Fast-forwarding $BRANCH -> $UPSTREAM..."
git pull --ff-only
echo "[VoiceMate Sync] Done. Working tree is synchronized."
