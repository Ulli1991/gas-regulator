"""The mutation gate (tools/mutate_gate.py) on a one-line target with one mutant, <= to >."""
import subprocess
import sys
import time
from pathlib import Path

import pytest

TOOL = Path(__file__).resolve().parent.parent / "tools" / "mutate_gate.py"
ORIGINAL = "ok = a <= b\n"
HANG = "grep -q '<=' target.py || sleep 30"

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="needs bash")


def gate(tmp_path, cmd, *extra):
    target = tmp_path / "target.py"
    target.write_text(ORIGINAL)
    run = subprocess.run(
        [sys.executable, str(TOOL), "--file", str(target), "--lines", "1-1",
         "--cwd", str(tmp_path), "--cmd", cmd, *extra],
        capture_output=True, text=True, check=False)
    assert target.read_text() == ORIGINAL
    return run.returncode, run.stdout


@pytest.mark.parametrize(("cmd", "extra", "code", "status"), [
    ("grep -q '<=' target.py", (), 0, "KILLED"),
    ("true", (), 1, "SURVIVED"),
    (HANG, ("--timeout", "1"), 3, "TIMEOUT"),           # not tested, so not killed
    (HANG, ("--timeout", "1", "--timeout-kills"), 0, "KILLED"),
])
def test_status_and_exit_code(tmp_path, cmd, extra, code, status):
    rc, out = gate(tmp_path, cmd, *extra)
    assert rc == code
    assert [s for s in ("KILLED", "SURVIVED", "TIMEOUT") if f"] {s}" in out] == [status]


def test_timeout_stops_background_processes(tmp_path):
    late = tmp_path / "late"
    gate(tmp_path, f"grep -q '<=' target.py || {{ ( sleep 3; touch {late} ) & sleep 30; }}",
         "--timeout", "1")
    time.sleep(1.5)
    assert not late.exists()


def test_region_can_be_named_by_functions(tmp_path):
    """--functions FIRST,LAST covers from the first function's first line to the last
    one's last line, wherever they are in the file; an unknown name is an error."""
    target = tmp_path / "target.py"
    source = "x = 1 <= 2\n\n\ndef f(a, b):\n    return a <= b\n\n\ndef g(a, b):\n    return a\n"
    target.write_text(source)

    def run(names):
        out = subprocess.run(
            [sys.executable, str(TOOL), "--file", str(target), "--functions", names,
             "--cwd", str(tmp_path), "--cmd", "true"], capture_output=True, text=True,
            check=False)
        assert target.read_text() == source
        return out
    out = run("f,g")
    assert "target.py:4-9" in out.stdout and out.stdout.count("] SURVIVED") == 1
    assert "no top-level function" in run("f,h").stderr
