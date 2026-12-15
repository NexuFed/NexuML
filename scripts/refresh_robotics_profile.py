"""Verify newest official CUDA 13 workspace candidates without changing live profiles."""

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from urllib.request import HTTPRedirectHandler, Request, build_opener


ROOT = Path(__file__).resolve().parents[1]
TORCH_INDEX = "https://download.pytorch.org/whl/"


def published_families():
    """Fetch PyTorch's official wheel index.

    Returns:
        Advertised CUDA 13 wheel families, newest first.

    Raises:
        ValueError: If the index advertises no CUDA 13 family.
    """

    # Scope the profile branch's bounded official-source discovery to this one
    # index. Its general-image Python/toolkit resolver does not own the Lab lock.
    class IndexRedirect(HTTPRedirectHandler):
        def redirect_request(self, req, fp, code, msg, headers, newurl):
            if not newurl.startswith(TORCH_INDEX):
                raise ValueError("Unexpected PyTorch index redirect")
            return super().redirect_request(req, fp, code, msg, headers, newurl)

    request = Request(TORCH_INDEX, headers={"User-Agent": "NexuML-container-refresh"})
    with build_opener(IndexRedirect()).open(request, timeout=30) as response:
        page = response.read(1_000_001)
        length = response.headers.get("Content-Length")
        if len(page) > 1_000_000 or (length is not None and len(page) != int(length)):
            raise ValueError("Incomplete or oversized PyTorch index")
    families = wheel_families(page.decode())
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
            if isinstance(error, subprocess.CalledProcessError) and error.returncode == 75:
                attempts.append(
                    {"family": family, "result": "inconclusive", "diagnostic": diagnostic[-8000:]}
                )
                return None, attempts
            attempts.append(
                {"family": family, "result": "rejected", "diagnostic": diagnostic[-8000:]}
            )
        else:
            attempts.append({"family": family, "result": "verified", "runtime": versions})
            return family, attempts
    return None, attempts


def verify_candidate(root, scratch, family, gpu, output, cluster_decoder=None):
    """Build the private Kit image and run native training on that exact image.

    Returns:
        The device and package versions observed on a successful candidate.

    Raises:
        ValueError: If the workspace does not select exactly one CUDA 13 index.
        CalledProcessError: If the image fails to build or prove the expected runtime.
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
        image_dir = work / "containers/isaac"
        image_dir.mkdir(parents=True)
        for name in ("Dockerfile", "Dockerfile.dockerignore", "environment.sh"):
            shutil.copyfile(root / "containers/isaac" / name, image_dir / name)
        env = {
            key: value
            for key, value in os.environ.items()
            if not key.startswith(("UV_", "PIP_")) and key not in {"VIRTUAL_ENV", "PYTHONPATH"}
        }
        env["UV_PROJECT_ENVIRONMENT"] = str(work / ".venv")

        def run(*command):
            return subprocess.check_output(
                command, cwd=work, env=env, text=True, stderr=subprocess.STDOUT, timeout=3600
            )

        run("uv", "lock", "--python", "3.12")
        run(
            "uv",
            "sync",
            "--locked",
            "--python",
            "3.12",
            "--group",
            "isaac-image",
            "--no-install-workspace",
            "--no-build",
            "--dry-run",
        )
        repo = "harbor.ika.rub.de/library/nexuml-isaac" if cluster_decoder else "nexuml-isaac"
        tag = f"{repo}:candidate-{work.name.lower()}"
        run(
            "docker",
            "buildx",
            "build",
            "--platform",
            "linux/amd64",
            "--build-arg",
            f"TORCH_BACKEND={family}",
            *(("--push", "--metadata-file", "build.json") if cluster_decoder else ("--load",)),
            "-f",
            "containers/isaac/Dockerfile",
            "-t",
            tag,
            ".",
        )
        if cluster_decoder:
            digest = json.loads((work / "build.json").read_text())["containerimage.digest"]
            ref = f"{repo}@{digest}"
            proof = run("bash", root / ".k8s/isaac/verify-job.sh", ref, cluster_decoder)
            identity = re.search(r"^NEXUML_GPU (.+)$", proof, re.MULTILINE)
            if identity is None:
                raise subprocess.CalledProcessError(1, "cluster runtime identity", output=proof)
            versions = json.loads(identity[1])
            artifact = {"image_ref": ref}
        else:
            ref = run("docker", "image", "inspect", "--format", "{{.Id}}", tag).strip()
            versions = _local_training(run, ref)
            artifact = {"image_id": ref, "local_tag": tag}
        if versions["gpu"] != gpu or versions["cuda"].replace(".", "") != family[2:]:
            raise subprocess.CalledProcessError(1, "runtime identity", output=json.dumps(versions))
        output.mkdir()
        for name in ("pyproject.toml", "uv.lock"):
            shutil.copyfile(work / name, output / name)
        (output / ("image-ref" if cluster_decoder else "image-id")).write_text(ref + "\n")
        return {**versions, **artifact}


def _local_training(run, image_id):
    """Return the identity of the GPU that ran the native image smoke test.

    Raises:
        CalledProcessError: If the container fails or the training counters do not advance.
    """

    def image_command(*args):
        # An attached Docker client can miss the final Kit output. Read saved logs.
        cid = run(
            "docker",
            "create",
            "--gpus",
            "device=0",
            "--shm-size=2g",
            "-e",
            "ACCEPT_EULA=Y",
            "-e",
            "OMNI_KIT_ACCEPT_EULA=YES",
            "-e",
            "NEXUML_LOGS_ROOT=/tmp/runs",
            "-w",
            "/tmp",
            image_id,
            *args,
        ).strip()
        try:
            run("docker", "start", cid)
            status = run("docker", "wait", cid).strip()
            logs = run("docker", "logs", cid)
            if status != "0":
                raise subprocess.CalledProcessError(1, "image process", output=logs)
            return logs
        finally:
            run("docker", "rm", "-f", cid)

    info = image_command(
        "python",
        "-u",
        "-c",
        "import json, torch; from importlib.metadata import version; from pathlib import Path; "
        "print(json.dumps(dict(gpu=torch.cuda.get_device_name(0), cuda=torch.version.cuda, "
        "torch=torch.__version__, isaaclab=version('isaaclab'), "
        "isaacsim=Path('/isaac-sim/VERSION').read_text().strip())))",
    )
    if not info.strip():
        raise subprocess.CalledProcessError(1, "runtime identity", output="No GPU identity")
    result = image_command(
        "nexuml",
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
    if "Physical training frames: 32" not in result or not re.search(
        r"Optimizer steps: [1-9]", result
    ):
        raise subprocess.CalledProcessError(1, "native training", output=result)
    return json.loads(info.splitlines()[-1])


def main():
    """Emit a candidate only after successful native training.

    Returns:
        Zero if a candidate passed, otherwise one.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", default="NVIDIA GeForce RTX 4080 SUPER")
    parser.add_argument(
        "--cluster-decoder", help="Private decoder image digest for the CIP GPU Job"
    )
    parser.add_argument("--output", type=Path, required=True, help="New candidate directory")
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        parser.error("--output must be a new directory; existing selections will not be replaced")
    family, attempts = select_candidate(
        published_families(),
        lambda candidate: verify_candidate(
            ROOT, output.parent, candidate, args.gpu, output, args.cluster_decoder
        ),
    )
    print(json.dumps({"selected": family, "attempts": attempts}, indent=2))
    return 0 if family is not None else 1


if __name__ == "__main__":
    raise SystemExit(main())
