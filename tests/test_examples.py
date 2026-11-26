"""Smoke tests: every course script runs to completion (their own asserts do the checking)."""
import pathlib, subprocess, sys
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
SCRIPTS = sorted(p for p in (ROOT / "code").rglob("*.py") if p.parent.name != "_sample")

@pytest.fixture(scope="session")
def sample_pdf(tmp_path_factory):
    pdf = tmp_path_factory.mktemp("sample") / "bordereaux.pdf"
    subprocess.run([sys.executable, str(ROOT / "code/_sample/make_pdf.py"), str(pdf)], check=True)
    return pdf

@pytest.mark.parametrize("script", SCRIPTS, ids=lambda p: f"{p.parent.name}/{p.name}")
def test_script_runs(script, sample_pdf, tmp_path):
    args = [sys.executable, str(script)] + ([str(sample_pdf)] if script.name == "c13_pdf.py" else [])
    r = subprocess.run(args, capture_output=True, text=True, timeout=900, cwd=tmp_path)
    assert r.returncode == 0, r.stderr[-2000:]
