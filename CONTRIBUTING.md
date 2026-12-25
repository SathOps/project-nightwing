# Contributing

Issues and pull requests are welcome. For anything larger than a fix, open an issue first.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[api,ui,gemini,anthropic,dev]"
pytest -m "not models"
ruff check .
python scripts/check_quality.py
```

CI runs the same checks on Python 3.11 to 3.13, installs the built wheel in a clean environment, and replays the simulated day through the container.

- **Alerts stay deterministic.** No model call on the alert path, and the same footage must give the same alerts in every process.
- **A bug fix comes with a test that fails without it.**
- **Changes to the parser, tracker or rules** need `nightwing evaluate --seeds 10` before and after. If the numbers move, say so in the pull request and update `results/`.
- **Changed dependencies?** Run `uv lock` and commit `uv.lock`.
- Never commit real footage of people, licence plates, site maps or keys.
