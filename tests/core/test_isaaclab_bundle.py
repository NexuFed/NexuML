"""Private spectator guards apply to the fork, not the simulator version."""

import json
from hashlib import sha256
from types import SimpleNamespace

import pytest

from nexuml_library.environments import _isaaclab_viser as viewer


@pytest.fixture
def installations(tmp_path, monkeypatch):
    hashes = {}
    for package in ("isaaclab", "newton", "viser"):
        relative = f"{package}/private.py"
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(package)
        hashes[package] = {relative: sha256(path.read_bytes()).hexdigest()}
    # The Viser guard requires an installed, nonempty bundled frontend.
    root = tmp_path / "site-packages"
    index = root / "viser/client/build/index.html"
    index.parent.mkdir(parents=True)
    index.write_text("frontend")

    def distribution(name):
        return SimpleNamespace(
            version="any-version",
            locate_file=lambda relative: (root if relative == "viser" else tmp_path) / relative,
            read_text=lambda _: "{}",
        )

    monkeypatch.setattr(viewer, "_SOURCE_HASHES", hashes)
    monkeypatch.setattr(viewer, "distribution", distribution)
    return hashes, index


def test_private_fork_accepts_other_versions_and_kit_modes(installations):
    viewer._qualify_installation()


def test_changed_private_fork_rejected(installations):
    hashes, _ = installations
    hashes["viser"]["viser/private.py"] = "0" * 64
    with pytest.raises(RuntimeError, match="Unqualified spectator source"):
        viewer._qualify_installation()


@pytest.mark.parametrize("frontend", ["missing", "empty", "editable"])
def test_unqualified_frontend_rejected(installations, monkeypatch, frontend):
    _, index = installations
    if frontend == "missing":
        index.unlink()
    elif frontend == "empty":
        index.write_text("")
    else:
        original = viewer.distribution

        def editable(name):
            dist = original(name)
            if name == "viser":
                dist.read_text = lambda filename: json.dumps({"dir_info": {"editable": True}})
            return dist

        monkeypatch.setattr(viewer, "distribution", editable)
    with pytest.raises(RuntimeError, match="noneditable bundled Viser frontend"):
        viewer._qualify_installation()
