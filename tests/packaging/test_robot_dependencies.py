"""Robotics opt-in metadata stays separate from consumer environment selection."""

from pathlib import Path
import subprocess
import tomllib

from packaging.requirements import Requirement
from packaging.version import Version


def test_install_tiers_compose_library_features():
    core = tomllib.loads(Path("pyproject.toml").read_text())
    library = tomllib.loads(Path("library/pyproject.toml").read_text())
    core_extras = core["project"]["optional-dependencies"]
    library_extras = library["project"]["optional-dependencies"]
    assert set(core_extras) == {"classic", "robotics", "all", "dev", "studio"}
    assert set(library_extras) == {"classic", "robotics", "all", "robot-data", "mujoco"}
    for tier in ("classic", "robotics"):
        dependencies = map(Requirement, core_extras[tier])
        assert any(req.name == "nexuml-library" and req.extras == {tier} for req in dependencies)
    assert not any(
        Requirement(value).name == "nexuml-library" for value in core["project"]["dependencies"]
    )


def test_native_source_and_backend_choices_are_only_root_tool_configuration():
    core = tomllib.loads(Path("pyproject.toml").read_text())
    library = tomllib.loads(Path("library/pyproject.toml").read_text())
    assert "uv" not in library.get("tool", {})
    assert core["tool"]["uv"]["sources"]["isaaclab"] == {"index": "nvidia-pypi"}
    backend_packages = {"torch", "torchaudio", "torchvision", "torchcodec"}
    assert set(core["dependency-groups"]["workspace-cuda130"]) == backend_packages
    for package in backend_packages:
        assert core["tool"]["uv"]["sources"][package] == [
            {"index": "pytorch-cu130", "group": "workspace-cuda130"}
        ]
    assert core["tool"]["uv"]["default-groups"] == []
    assert core["tool"]["uv"]["index-strategy"] == "first-index"
    for manifest in (core, library):
        for requirements in [
            manifest["project"]["dependencies"],
            *manifest["project"]["optional-dependencies"].values(),
        ]:
            for value in requirements:
                req = Requirement(value)
                assert req.url is None
                assert not any("cu130" in bound.version for bound in req.specifier)


def test_native_validation_lock_keeps_one_opencv_and_onnxruntime_provider_each():
    lock = tomllib.loads(Path("uv.lock").read_text())
    names = {package["name"] for package in lock["package"]}
    assert "opencv-python-headless-noffmpeg" in names
    assert not names.intersection(
        {"opencv-python", "opencv-python-headless", "opencv-contrib-python"}
    )
    assert "onnxruntime" in names and "onnxruntime-gpu" not in names
    requests = next(package for package in lock["package"] if package["name"] == "requests")
    assert Version(requests["version"]) >= Version("2.32.4")


def test_locked_install_tiers_select_classic_and_robotics_packages(tmp_path, monkeypatch):
    monkeypatch.setenv("UV_PROJECT_ENVIRONMENT", str(tmp_path / "env"))
    plans = {}
    for tier in ("basic", "classic", "robotics", "all", "studio", "robot-data", "mujoco"):
        selection = [] if tier == "basic" else ["--extra", tier]
        if tier in {"robot-data", "mujoco"}:
            selection.append("--all-packages")
        exported = subprocess.check_output(
            [
                "uv",
                "export",
                "--locked",
                "--offline",
                "--no-emit-local",
                "--no-hashes",
                "--no-header",
                "--no-annotate",
                *selection,
            ],
            text=True,
        )
        requirements = (Requirement(line) for line in exported.splitlines() if line)
        plans[tier] = {requirement.name: requirement for requirement in requirements}
    robotics = {
        "isaacsim",
        "mujoco",
        "lerobot",
        "lerobot-lancedb",
        "h5py",
        "mcap-ros2-support",
        "viser",
    }
    assert str(plans["basic"]["torch"].specifier).endswith("+cu130")
    assert (
        plans["basic"]
        .keys()
        .isdisjoint(
            robotics
            | {"isaaclab", "mujoco-usd-converter", "nvidia-npp", "torchcodec", "scikit-learn"}
        )
    )
    assert "scikit-learn" in plans["classic"]
    assert plans["classic"].keys().isdisjoint(robotics)
    assert robotics <= plans["robotics"].keys()
    assert plans["all"].keys() == plans["classic"].keys() | plans["robotics"].keys()
    assert {"fastapi", "uvicorn", "websockets"} <= plans["studio"].keys()
    assert plans["studio"].keys().isdisjoint(robotics | {"scikit-learn", "ray"})
    assert {"lerobot", "lerobot-lancedb", "h5py", "mcap-ros2-support"} <= plans["robot-data"].keys()
    assert {"mujoco", "torchrl", "viser"} <= plans["mujoco"].keys()
    assert not {"isaaclab", "isaacsim"} & (plans["robot-data"].keys() | plans["mujoco"].keys())


def test_exact_dependency_versions_live_in_the_lock():
    for path in (Path("pyproject.toml"), Path("library/pyproject.toml")):
        manifest = tomllib.loads(path.read_text())
        project = manifest["project"]
        uv = manifest.get("tool", {}).get("uv", {})
        groups = (
            project["dependencies"],
            *project["optional-dependencies"].values(),
            *manifest.get("dependency-groups", {}).values(),
            uv.get("override-dependencies", []),
            uv.get("exclude-dependencies", []),
            uv.get("constraint-dependencies", []),
        )
        for group in groups:
            for entry in group:
                requirements = [entry]
                if isinstance(entry, dict):
                    if "include-group" in entry:
                        continue
                    requirements = entry["dependencies"]
                for value in requirements:
                    assert not any(
                        bound.operator in {"==", "==="} for bound in Requirement(value).specifier
                    ), (
                        path,
                        value,
                    )


def test_numpy_override_supports_python314_wheels():
    core = tomllib.loads(Path("pyproject.toml").read_text())
    overrides = [
        Requirement(item)
        for item in core["tool"]["uv"]["override-dependencies"]
        if isinstance(item, str) and Requirement(item).name == "numpy"
    ]
    for python, version in [("3.13", "2.2"), ("3.14", "2.3.3")]:
        marker_env = {"python_version": python, "python_full_version": python + ".0"}
        selected = [req for req in overrides if req.marker and req.marker.evaluate(marker_env)]
        assert len(selected) == 1 and str(selected[0].specifier) == ">=" + version


def test_download_dependency_does_not_leak_netrc_to_a_different_host(tmp_path, monkeypatch):
    import base64
    import requests

    credentials = tmp_path / "netrc"
    credentials.write_text("machine trusted.example login fixture-user password fixture-secret\n")
    monkeypatch.setenv("NETRC", str(credentials))
    with requests.Session() as session:
        prepared = session.prepare_request(
            requests.Request("GET", "http://trusted.example:@attacker.example/")
        )
    leaked = "Basic " + base64.b64encode(b"fixture-user:fixture-secret").decode()
    assert prepared.headers.get("Authorization") != leaked
