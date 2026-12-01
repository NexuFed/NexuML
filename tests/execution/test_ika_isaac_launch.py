import os
import subprocess
from pathlib import Path


def test_upload_from_a_standalone_scenario(tmp_path):
    scenario = tmp_path / "copied scenario"
    scenario.mkdir()
    (scenario / "scenario.py").touch()
    (scenario / "weights.bin").write_bytes(b"actor")
    (scenario / ".gitignore").write_text("private.bin\n")
    (scenario / "private.bin").touch()

    ray = tmp_path / "ray"
    ray.write_text("""#!/bin/sh
set -eu
while [ "$1" != --working-dir ]; do shift; done
cd "$2"
test -f scenario.py
test "$(cat weights.bin)" = actor
test ! -e private.bin
test -f .nexuml/pyproject.toml
test -f .nexuml/uv.lock
test -f .nexuml/src/nexuml/__init__.py
test -f .nexuml/library/src/nexuml_library/__init__.py
""")
    ray.chmod(0o755)
    launcher = Path(__file__).resolve().parents[2] / "configs/execution/ika-isaac.sh"
    subprocess.run(
        ["bash", launcher, scenario],
        cwd=tmp_path,
        env={
            **os.environ,
            "PATH": f"{tmp_path}:{os.environ['PATH']}",
            "RAY_API_SERVER_ADDRESS": "https://ray.invalid",
            "RAY_CA_BUNDLE": "ca.pem",
        },
        check=True,
    )
