"""Open an existing local demo or start it and open the browser once healthy."""

import json
import subprocess
import sys
import time
import urllib.error
import urllib.request
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
URL = "http://127.0.0.1:8501"


def healthy():
    try:
        with urllib.request.urlopen(URL + "/_stcore/health", timeout=1) as response:
            return response.status == 200 and response.read() == b"ok"
    except (OSError, urllib.error.URLError):
        return False


def main():
    if healthy():
        webbrowser.open(URL)
        print("Demo is already running:", URL)
        return
    runtime = ROOT / ".runtime.json"
    interpreter = sys.executable
    if runtime.exists():
        candidate = Path(json.loads(runtime.read_text())["python"])
        if candidate.is_file():
            interpreter = str(candidate)
    process = subprocess.Popen(
        [
            interpreter,
            "-m",
            "streamlit",
            "run",
            "streamlit_app.py",
            "--server.address",
            "127.0.0.1",
            "--server.port",
            "8501",
            "--server.headless",
            "true",
            "--browser.gatherUsageStats",
            "false",
        ],
        cwd=ROOT,
    )
    for _ in range(60):
        if healthy():
            webbrowser.open(URL)
            break
        if process.poll() is not None:
            raise RuntimeError("The server could not start")
        time.sleep(0.25)
    else:
        process.terminate()
        raise RuntimeError("The server did not become ready")
    print("Demo:", URL, "— close this console or press Ctrl+C to stop.")
    try:
        process.wait()
    except KeyboardInterrupt:
        process.terminate()
        process.wait(timeout=10)


if __name__ == "__main__":
    main()
