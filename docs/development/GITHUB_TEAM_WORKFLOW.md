# VoiceMate AI — GitHub Team Workflow & Synchronization Guide

**Repository:** `https://github.com/satyamkumarkapri/VoiceMate-Ai.git`  
**Remote:** `origin`

---

## 1. Branch Strategy

- **`main`**: Shared, stable integration branch containing tested code from all team members.
- **`feat/ultimate-ai-platform`**: Primary feature development branch (synced with `origin/main` via fast-forward).
- **Teammate feature branches** (e.g., `feat/six-module-transformation`, `fix/...`): Separate branches for isolated work, merged via Pull Requests into `main`.

> **Rule:** Never force-push (`git push --force`) over teammate commits, and never commit directly to `main` with unreviewed/untested changes.

---

## 2. Normal Safe Update Workflow

Before pulling teammate updates, always verify your working tree is clean:

```bash
git status
git fetch origin --prune
git pull --ff-only
```

- `git pull --ff-only` only succeeds when your branch tracks the right upstream and has **not** diverged.
- You can also run the included helper script:
  ```bash
  ./scripts/sync_github.sh --check   # Fetch-only check (never modifies files)
  ./scripts/sync_github.sh           # Safe fast-forward if clean & non-divergent
  ```

---

## 3. Handling Uncommitted Work or Diverged Branches

If `git status` shows uncommitted local changes:
```bash
git stash push -u -m "wip before sync"
git pull --ff-only
git stash pop
```

If branches have diverged (`ahead > 0` and `behind > 0`):
```bash
git fetch origin --prune
git log --oneline --left-right HEAD...origin/main
git merge origin/main
```
If Git reports merge conflicts:
1. Run `git status` to see the exact conflicting files.
2. Open each conflicting file and resolve `<<<<<<<` / `=======` / `>>>>>>>` markers carefully.
3. Run tests (`pytest` and `npm run build`) before `git add` and `git commit`.

---

## 4. Safe Periodic Fetch (No Auto-Merge)

To detect teammate pushes automatically without ever modifying your working files:

```bash
# Example crontab entry (checks every 15 minutes; fetch-only, never merges)
*/15 * * * * cd "/Users/satyamkumarkapri/Desktop/ Project/Gen Ai" && ./scripts/sync_github.sh --check >> logs/git_sync_check.log 2>&1
```

---

## 5. Protected Files (Never Committed to Git)

The following files and directories are excluded in `.gitignore` and must never be committed or overwritten by syncs:
- `.env`, `.env.local`, `backend/.env` (MongoDB, Gemini, Firecrawl, JWT secrets)
- `checkpoints/openfrontier/`, `checkpoints/*.pt`, `checkpoints/archive/`
- `datasets/raw/`, `datasets/processed/openfrontier_*.jsonl`
- `data/uploads/*`, `data/models/*`, `data/chroma_db/*`, `data/mongodb_local/`, `data/local_dev_store.sqlite3*`
- `logs/`, `*.log`
