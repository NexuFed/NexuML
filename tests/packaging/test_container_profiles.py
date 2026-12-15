from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    ("path", "profile"),
    [("Dockerfile", "rl-worker"), ("containers/isaac/Dockerfile", "isaac-image")],
)
def test_image_resolves_compatible_dependencies_and_records_inventory(path, profile):
    docker = (ROOT / path).read_text()
    assert f"--group {profile}" in docker
    assert "--only-binary :all:" in docker
    assert "--torch-backend" in docker
    assert "uv pip check --python /env/bin/python" in docker
    assert "uv pip list --python /env/bin/python --format=json" in docker
    assert "uv.lock" not in docker and "--require-hashes" not in docker


def test_docker_context_excludes_unrelated_local_resources():
    ignored = set((ROOT / ".dockerignore").read_text().splitlines())
    assert {
        "**/node_modules/",
        "**/.venv*/",
        "**/__pycache__/",
        "docs/python/.venv/",
        "/external/",
        "/graphify-out/",
        "/reports/",
        "/runs/",
        "/uv.lock",
        "/skills/*-workspace/",
        ".kube/",
    } <= ignored
    assert not {"/src/", "/library/", "/configs/", "/containers/", "/scripts/"} & ignored
