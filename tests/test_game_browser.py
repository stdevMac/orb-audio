"""The game demo in a real headless browser (scripts/check_game_browser.py, Chromium, a short run).

Opt-in by environment: it needs the Python Playwright package and its Chromium (`pip install playwright` and
`python -m playwright install chromium`). Without them it skips. The pack comes from ORB_PACK_DIR, or is
exported to a temporary folder (about 35 s).
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _chromium_ok() -> str | None:
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        return "playwright is not installed"
    try:
        with sync_playwright() as pw:
            pw.chromium.launch().close()
    except Exception as e:  # noqa: BLE001 (missing browser, missing system libraries)
        return f"chromium does not launch: {str(e).splitlines()[0]}"
    return None


@pytest.fixture(scope="module")
def checker():
    why = _chromium_ok()
    if why:
        pytest.skip(why)
    spec = importlib.util.spec_from_file_location("check_game_browser", ROOT / "scripts" / "check_game_browser.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def pack(tmp_path_factory):
    env = os.environ.get("ORB_PACK_DIR")
    if env:
        return Path(env)
    d = tmp_path_factory.mktemp("pack")
    subprocess.run([sys.executable, "-m", "orb.export", str(ROOT / "examples/game-demo/pack.json"), str(d)],
                   check=True, cwd=ROOT, env={**os.environ, "PYTHONPATH": str(ROOT / "src")})
    return d


def test_demo_in_chromium(checker, pack, tmp_path):
    out = tmp_path / "browser"
    variants = "ogg,wav" if any(pack.glob("*.ogg")) else "wav"
    checker.main(["--pack", str(pack), "--out", str(out), "--browsers", "chromium", "--modes", "offline,demo",
                  "--variants", variants, "--soak", "2", "--rates", "48000"])
    lines = (out / "summary.txt").read_text().splitlines()
    # a 2 s soak measures no realtime loop joins (the offline renders measure five per loop)
    fails = [s for s in lines if s.startswith("  FAIL") and "loop joins measured" not in s]
    assert not fails, "\n".join(fails)
    res = json.loads((out / "results.json").read_text())
    assert not res["errors"]
    assert res["demo"] and all(d["started"] for d in res["demo"])
    assert res["offline"] and all(o["takes"] for o in res["offline"])
