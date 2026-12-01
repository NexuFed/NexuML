"""Verify newest official CUDA 13 workspace candidates without changing live profiles."""

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parents[1]
TORCH_INDEX = "https://download.pytorch.org/whl/"


def published_families():
    """Fetch PyTorch's official wheel index.

    Returns:
        Advertised CUDA 13 wheel families, newest first.

    Raises:
        ValueError: If the index advertises no CUDA 13 family.
    """
    with urlopen(TORCH_INDEX, timeout=30) as response:
        page = response.read(1_000_000).decode()
    families = wheel_families(page)
    if not families:
        raise ValueError("PyTorch did not advertise any CUDA 13 wheel families")
    return families


def wheel_families(page):
    """Extract CUDA 13 directory names from the index listing.

    Returns:
        Unique families in descending numerical order.
    """
    return sorted(
        set(re.findall(r'href="(cu13[0-9]+)/"', page)), key=lambda tag: int(tag[2:]), reverse=True
    )


def select_candidate(families, verify):
    """Try CUDA families in their supplied order.

    Returns:
        The first verified family, if any, and evidence from the attempted families.
    """
    attempts = []
    for family in families:
        try:
            versions = verify(family)
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
            diagnostic = error.stdout if isinstance(error.stdout, str) else str(error)
            attempts.append({"family": family, "result": "rejected", "diagnostic": diagnostic})
        else:
            attempts.append({"family": family, "result": "verified", "runtime": versions})
            return family, attempts
    return None, attempts


def verify_candidate(root, scratch, family, gpu, output):
    """Install only upstream dependency binaries, then run native training.

    Returns:
        The device and package versions observed on a successful candidate.

    Raises:
        ValueError: If the workspace does not select exactly one CUDA 13 index.
    """
    manifest = (root / "pyproject.toml").read_text()
    candidate, count = re.subn(r"pytorch-cu13[0-9]+", f"pytorch-{family}", manifest)
    candidate, index_count = re.subn(
        re.escape(TORCH_INDEX) + r"cu13[0-9]+", TORCH_INDEX + family, candidate
    )
    if not count or index_count != 1:
        raise ValueError("Expected one explicit PyTorch CUDA 13 index in the workspace manifest")
    with tempfile.TemporaryDirectory(prefix=f"nexuml-{family}-", dir=scratch) as directory:
        work = Path(directory)
        (work / "pyproject.toml").write_text(candidate)
        shutil.copyfile(root / "uv.lock", work / "uv.lock")
        for path in ("README.md", "LICENSE"):
            shutil.copyfile(root / path, work / path)
        shutil.copytree(root / "src", work / "src", ignore=shutil.ignore_patterns("__pycache__"))
        (work / "library").mkdir()
        for path in ("pyproject.toml", "README.md", "LICENSE"):
            shutil.copyfile(root / "library" / path, work / "library" / path)
        shutil.copytree(
            root / "library/src", work / "library/src", ignore=shutil.ignore_patterns("__pycache__")
        )
        env = {
            key: value
            for key, value in os.environ.items()
            if not key.startswith(("UV_", "PIP_")) and key not in {"VIRTUAL_ENV", "PYTHONPATH"}
        }
        env.update(
            UV_PROJECT_ENVIRONMENT=str(work / ".venv"),
            NEXUML_LOGS_ROOT=str(work / "logs"),
            OMP_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
        )

        def run(*command):
            return subprocess.check_output(
                command, cwd=work, env=env, text=True, stderr=subprocess.STDOUT, timeout=900
            )

        def evidence(command, condition, diagnostic):
            if not condition:
                raise subprocess.CalledProcessError(1, command, output=diagnostic)

        run("uv", "lock", "--python", "3.12")
        sync = (
            "uv",
            "sync",
            "--locked",
            "--python",
            "3.12",
            "--extra",
            "isaac",
            "--no-install-workspace",
            "--no-build",
        )
        run(*sync, "--dry-run")
        run(*sync)
        python = str(work / ".venv/bin/python")
        # Only the application packages are built locally. The dependency sync above is binary-only.
        run("uv", "pip", "install", "--python", python, "--no-deps", ".", "./library")
        info = run(
            python,
            "-c",
            "import json, torch; from importlib.metadata import version; "
            "print(json.dumps(dict(gpu=torch.cuda.get_device_name(0), cuda=torch.version.cuda, "
            "torch=torch.__version__, isaaclab=version('isaaclab'), "
            "isaacsim=version('isaacsim'))))",
        )
        versions = json.loads(info.splitlines()[-1])
        evidence(
            "runtime identity",
            versions["gpu"] == gpu and versions["cuda"].replace(".", "") == family[2:],
            info,
        )
        result = run(
            python,
            "-m",
            "nexuml.cli.main",
            "train",
            "isaac-cartpole-ppo",
            "-O",
            "training.total_frames=32",
            "-O",
            "training.frames_per_batch=16",
            "-O",
            "training.collector.num_envs_per_collector=2",
            "-O",
            "training.algorithm.minibatch_size=8",
            "-O",
            "training.algorithm.update_epochs=1",
            "-O",
            "policy_evaluation.episodes=0",
        )
        evidence(
            "native training",
            "Physical training frames: 32" in result
            and bool(re.search(r"Optimizer steps: [1-9]", result)),
            result,
        )
        output.mkdir()
        for name in ("pyproject.toml", "uv.lock"):
            shutil.copyfile(work / name, output / name)
        return versions


def main():
    """Emit a candidate only after successful native training.

    Returns:
        Zero if a candidate passed, otherwise one.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", default="NVIDIA GeForce RTX 4080 SUPER")
    parser.add_argument("--output", type=Path, required=True, help="New candidate directory")
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        parser.error("--output must be a new directory; existing selections will not be replaced")
    family, attempts = select_candidate(
        published_families(),
        lambda candidate: verify_candidate(
            ROOT, Path("/tmp/opencode"), candidate, args.gpu, output
        ),
    )
    print(json.dumps({"selected": family, "attempts": attempts}, indent=2))
    return 0 if family is not None else 1


if __name__ == "__main__":
    raise SystemExit(main())
