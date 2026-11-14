"""Ensure OmniRoute is installed and running."""
from __future__ import annotations

import shutil
import subprocess
import sys
import time

import requests

PORT = 20128
BASE = f"http://localhost:{PORT}"


def is_installed() -> bool:
    return shutil.which("omniroute") is not None


def is_running() -> bool:
    try:
        r = requests.get(f"{BASE}/v1/models", timeout=2)
        return r.status_code in (200, 401)   # 401 = up but needs a key
    except requests.RequestException:
        return False


def install() -> None:
    if not shutil.which("npm"):
        raise RuntimeError("npm not found. Install Node.js first.")
    print("Installing OmniRoute (npm i -g omniroute)…")
    if subprocess.run(["npm", "install", "-g", "omniroute"]).returncode != 0:
        raise RuntimeError("`npm install -g omniroute` failed")


def start() -> None:
    print("Starting OmniRoute…")
    subprocess.Popen(
        ["omniroute"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    for _ in range(30):
        if is_running():
            print(f"OmniRoute up at {BASE}")
            return
        time.sleep(1)
    raise RuntimeError(
        f"OmniRoute didn't come up at {BASE} within 30s. "
        "Run `omniroute` manually and retry."
    )


def ensure_ready() -> None:
    """Make OmniRoute available. Raises RuntimeError if it can't be started."""
    if is_running():
        return
    if not is_installed():
        install()
    start()


def main() -> None:
    try:
        ensure_ready()
    except RuntimeError as exc:
        sys.exit(str(exc))
    print(f"OmniRoute ready at {BASE}")


if __name__ == "__main__":
    main()