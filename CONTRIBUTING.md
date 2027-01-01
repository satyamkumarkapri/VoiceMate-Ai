# Contributing to VoiceMate AI

Thank you for contributing to VoiceMate AI!

## Workflow
1. Sync your local repository before starting:
   ```bash
   ./scripts/sync_github.sh
   ```
2. Create a feature branch from `main` (never commit directly to `main`):
   ```bash
   git checkout -b feat/your-feature
   ```
3. Keep secrets (`.env`, `.env.local`) and large artifacts (`checkpoints/openfrontier/`, `datasets/raw/`, `data/models/`) out of Git.
4. Run checks before opening a Pull Request:
   ```bash
   cd frontend && npm run build
   .venv/bin/pytest tests/test_six_modules.py tests/test_ultimate_platform.py tests/test_firecrawl_gemini_integration.py -v
   ```
5. Open a Pull Request targeting `main`. See [docs/GITHUB_TEAM_WORKFLOW.md](docs/GITHUB_TEAM_WORKFLOW.md) for full details.
