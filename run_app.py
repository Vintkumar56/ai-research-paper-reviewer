"""Start the Streamlit app: `python run_app.py` from the repo root.

Checks Ollama and the guideline indexes first and warns about problems (the app's sidebar shows them
too), then runs `streamlit run src/ui/app.py`. Theme and port are in .streamlit/config.toml.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
APP = ROOT / "src" / "ui" / "app.py"


def precheck() -> None:
    from src.cli import default_deps
    from src.config import VENUES, load_settings
    from src.llm.client import OllamaUnavailableError, check_ollama
    from src.ui.view import index_statuses

    settings = load_settings()
    try:
        check_ollama(settings)
        print(f"[ok]   Ollama at {settings.ollama_url} with model '{settings.model}'")
    except OllamaUnavailableError as e:
        print(f"[warn] {e}")
    for s in index_statuses(default_deps(settings).store_for, VENUES):
        if s.state == "ready":
            print(f"[ok]   {s.venue} index: {s.message}")
        else:
            print(f"[warn] {s.venue} index {s.state}: {s.message}")


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    sys.path.insert(0, str(ROOT))
    try:
        import src.config  # noqa: F401  (fails here if run outside the repo or the venv)
    except ImportError as e:
        print(f"error: cannot import the project ({e}). Run from the repo root with the venv active.")
        return 2
    precheck()
    print("Starting the app at http://localhost:8501 (Ctrl+C to stop)")
    try:
        return subprocess.run([sys.executable, "-m", "streamlit", "run", str(APP)], cwd=str(ROOT)).returncode
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
