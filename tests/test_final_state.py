"""The published files describe the system as it is (scripts/check_final_state.py): no build dates, no work-package
labels, no history."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_final_state_check_is_clean():
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "check_final_state.py")], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-3000:]
