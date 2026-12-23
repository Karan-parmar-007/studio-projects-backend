import subprocess
import sys


def test_importing_main_does_not_load_opencv():
    script = "import main, sys; raise SystemExit(1 if 'cv2' in sys.modules else 0)"
    result = subprocess.run([sys.executable, "-c", script], cwd=".", check=False)
    assert result.returncode == 0
