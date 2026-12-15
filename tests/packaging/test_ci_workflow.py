import io
import json
import os
import re
import runpy
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest
from ruamel.yaml import YAML


WORKFLOW = YAML(typ="safe").load(
    (Path(__file__).resolve().parents[2] / ".github/workflows/ci.yml").read_text()
)


def test_only_package_publishers_and_docker_use_hosted_runners():
    workflows = Path(__file__).resolve().parents[2] / ".github/workflows"
    publishers = {
        ("release.yml", name)
        for name in (
            "publish-testpypi-core",
            "publish-testpypi-library",
            "publish-pypi-core",
            "publish-pypi-library",
        )
    } | {("publish-studio.yml", "publish"), ("docker.yml", "build")}
    hosted = set()
    for path in workflows.glob("*.yml"):
        workflow = YAML(typ="safe").load(path.read_text())
        for name, job in workflow["jobs"].items():
            if "uses" in job:
                continue
            identity = (path.name, name)
            runner = job["runs-on"]
            if runner == "ubuntu-latest":
                hosted.add(identity)
            elif identity in {("ci.yml", "test"), ("ci.yml", "isaaclab")}:
                assert runner == "ika-runner-gpu"
            elif identity == ("ci.yml", "studio-package"):
                assert runner == "${{ matrix.os }}"
                assert job["strategy"]["matrix"]["os"] == ["ika-runner"]
            else:
                assert runner == "ika-runner", identity
    assert hosted == publishers


def test_source_ci_uses_the_lock_for_its_native_python_profile():
    def install(name):
        return next(
            step
            for step in WORKFLOW["jobs"][name]["steps"]
            if step.get("name") == "Install nexuml + library"
        )

    static, test = install("static"), install("test")
    for step in (static, test):
        assert step["env"]["UV_PROJECT_ENVIRONMENT"] == "${{ github.workspace }}/.venv"
    assert "--all-packages --extra classic --extra dev --extra mujoco" in static["run"]
    assert "--group isaac-kitless" in static["run"]
    assert 'UV_PROJECT_ENVIRONMENT="$RUNNER_TEMP/nexuml-robot-data"' in static["run"]
    assert "--all-packages --extra robot-data" in static["run"]
    assert "uv pip install" not in static["run"]
    assert WORKFLOW["jobs"]["test"]["strategy"]["matrix"]["python-version"] == [
        "3.12",
        "3.13",
        "3.14",
    ]
    workspace, portable = test["run"].split("else\n", 1)
    assert 'if [ "${{ matrix.python-version }}" = "3.12" ]; then' in workspace
    assert "--all-packages --extra classic --extra dev --extra robot-data" in workspace
    assert "--group rl-worker --python 3.12" in workspace
    assert "uv sync" not in portable
    assert 'uv venv --python "${{ matrix.python-version }}"' in portable
    assert '-e ".[classic,dev]"' in portable and "-e ./library" in portable
    assert "--group rl-worker" in portable
    assert "uv.lock" not in portable and "--locked" not in workspace
    image = next(
        step["run"]
        for step in WORKFLOW["jobs"]["static"]["steps"]
        if step.get("name") == "Check Isaac image binaries in an empty environment"
    )
    assert "--dry-run" in image and "--only-binary :all: --no-binary docopt" in image
    assert ". ./library --group isaac-image" in image and "--locked" not in image


def test_docker_metadata_keeps_only_exact_releases_latest_and_main():
    root = Path(__file__).resolve().parents[2]
    workflow = YAML(typ="safe").load((root / ".github/workflows/docker.yml").read_text())
    assert workflow["on"] == {
        "workflow_dispatch": None,
        "push": {"branches": ["main"], "tags": ["v*.*.*"]},
    }
    job = workflow["jobs"]["build"]
    assert job["strategy"]["matrix"]["include"] == [
        {"cuda": "12.8.1", "profile": "cuda128", "base": "devel"},
        {"cuda": "13.2.1", "profile": "cuda132", "base": "base"},
    ]
    assert job["env"]["CUDA_VERSION"] == "${{ matrix.cuda }}"
    assert workflow["concurrency"] == {
        "group": "docker-image",
        "cancel-in-progress": False,
        "queue": "max",
    }
    metadata = next(step for step in workflow["jobs"]["build"]["steps"] if step.get("id") == "meta")
    assert metadata["uses"] == "docker/metadata-action@v6"
    assert metadata["with"]["images"] == "${{ env.IMAGE_NAME }}"
    assert metadata["with"]["tags"].splitlines() == [
        "type=edge,branch=main",
        "type=semver,pattern={{version}}",
    ]
    assert metadata["with"]["flavor"].splitlines() == [
        "latest=auto",
        "suffix=-cuda${{ env.CUDA_VERSION }},onlatest=true",
    ]


def test_docker_prepares_tag_versions_and_verifies_before_push_only_publication():
    root = Path(__file__).resolve().parents[2]
    workflow = YAML(typ="safe").load((root / ".github/workflows/docker.yml").read_text())
    assert workflow["permissions"] == {"actions": "read", "contents": "read", "packages": "write"}
    steps = workflow["jobs"]["build"]["steps"]
    trusted = next(
        i for i, step in enumerate(steps) if step.get("name") == "Validate trusted revision"
    )
    prepared = next(
        i for i, step in enumerate(steps) if step.get("uses") == "./.github/actions/prepare-release"
    )
    built = next(i for i, step in enumerate(steps) if step.get("name") == "Build local image")
    verified = next(i for i, step in enumerate(steps) if step.get("name") == "Verify local image")
    login = next(i for i, step in enumerate(steps) if step.get("name") == "Log in to GHCR")
    published = next(
        i for i, step in enumerate(steps) if step.get("name") == "Publish verified image"
    )
    assert trusted < prepared < built < verified < login < published
    assert "scripts/release_candidate.py eligibility" in steps[trusted]["run"]
    assert steps[prepared]["if"] == "startsWith(github.ref, 'refs/tags/')"
    assert steps[built]["with"]["context"] == "."  # Include the tag-stamped checkout.
    assert steps[built]["with"]["push"] is False
    assert not steps[verified].get("continue-on-error", False)
    assert "assert torch.version.cuda ==" in steps[verified]["run"]
    assert steps[login]["if"] == steps[published]["if"] == "github.event_name == 'push'"
    assert steps[published]["env"]["TAGS"] == "${{ steps.meta.outputs.tags }}"
    assert 'docker tag "$LOCAL_IMAGE" "$tag"' in steps[published]["run"]
    assert 'docker push "$tag"' in steps[published]["run"]


@pytest.mark.parametrize(
    "ref,tags,promotes",
    [
        ("v0.2.2", ["v0.2.1", "v0.2.2"], True),
        ("v0.2.2", ["v0.2.2", "v0.2.3"], False),
        ("v0.2.9", ["v0.2.9", "v0.2.10"], False),
        ("v0.2.10", ["v0.2.9", "v0.2.10"], True),
        ("v0.2.2", ["v0.2.2", "v1.0.0rc1", "v01.2.3", "v1.2.3+build"], True),
        ("v0.2.3-rc.1", ["v0.2.3-rc.1"], False),
        ("main", [], False),
    ],
)
@pytest.mark.parametrize("cuda", ["12.8.1", "13.2.1"])
def test_docker_publication_never_promotes_an_older_release(tmp_path, ref, tags, promotes, cuda):
    root = Path(__file__).resolve().parents[2]
    workflow = YAML(typ="safe").load((root / ".github/workflows/docker.yml").read_text())
    source = next(
        step["run"]
        for step in workflow["jobs"]["build"]["steps"]
        if step.get("name") == "Publish verified image"
    )
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    calls = tmp_path / "calls.jsonl"
    for tool in ("git", "docker"):
        executable = bin_dir / tool
        executable.write_text(
            f"#!{sys.executable}\n"
            "import json, os, sys\n"
            f"tool = {tool!r}\n"
            "with open(os.environ['COMMAND_CALLS'], 'a') as log:\n"
            "    log.write(json.dumps([tool, *sys.argv[1:]]) + '\\n')\n"
            "if tool == 'git' and sys.argv[1] == 'tag':\n"
            "    print(os.environ['REMOTE_TAGS'])\n"
        )
        executable.chmod(0o755)
    image = workflow["env"]["IMAGE_NAME"]
    version = ref.removeprefix("v") if ref != "main" else "edge"
    exact = f"{image}:{version}-cuda{cuda}"
    latest = f"{image}:latest-cuda{cuda}"
    result = subprocess.run(
        ["bash", "-e", "-o", "pipefail", "-c", source],
        cwd=root,
        env={
            **os.environ,
            "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
            "COMMAND_CALLS": str(calls),
            "REMOTE_TAGS": "\n".join(tags),
            "GITHUB_REF": f"refs/{'heads' if ref == 'main' else 'tags'}/{ref}",
            "GITHUB_REF_NAME": ref,
            "IMAGE_NAME": image,
            "CUDA_VERSION": cuda,
            "LOCAL_IMAGE": workflow["env"]["LOCAL_IMAGE"],
            "TAGS": exact if ref == "main" else f"{exact}\n{latest}",
        },
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    commands = [json.loads(line) for line in calls.read_text().splitlines()]
    pushed = [command[2] for command in commands if command[:2] == ["docker", "push"]]
    assert pushed == ([exact, latest] if promotes else [exact])
    git_calls = [command[1:] for command in commands if command[0] == "git"]
    assert git_calls == (
        [
            ["fetch", "--tags", "origin", "main:refs/remotes/origin/main"],
            ["tag", "--merged", "origin/main", "--list", "v*"],
        ]
        if ref != "main" and "-rc." not in ref
        else []
    )


@pytest.mark.parametrize("mode", ["tool", "project"])
@pytest.mark.parametrize("platform", ["Linux", "Darwin"])
def test_studio_setup_scopes_cpu_index_to_torch(mode, platform, tmp_path, monkeypatch):
    setup = Path(__file__).resolve().parents[2] / "scripts/studio-test-runtime.py"
    root = tmp_path / "private runtime"
    executable = root / "installed interpreter" / "bin/python"
    identity = {
        "interface_version": 3,
        "working_directory": str(root),
        "python_executable": str(executable),
    }
    run = Mock()
    process = Mock()
    process.poll.return_value = None
    listener = MagicMock()
    listener.__enter__.return_value.getsockname.return_value = ("127.0.0.1", 9000)
    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr(subprocess, "Popen", Mock(return_value=process))
    monkeypatch.setattr("socket.socket", Mock(return_value=listener))
    monkeypatch.setattr(
        "urllib.request.urlopen", lambda *args, **kwargs: io.BytesIO(json.dumps(identity).encode())
    )
    monkeypatch.setattr(os, "uname", lambda: SimpleNamespace(sysname=platform))
    monkeypatch.delenv("GITHUB_ENV", raising=False)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(setup),
            "--wheel",
            str(tmp_path / "core.whl"),
            "--library-wheel",
            str(tmp_path / "library.whl"),
            "--output",
            str(root),
            "--mode",
            mode,
        ],
    )
    runpy.run_path(str(setup), run_name="__main__")
    install = next(call.args[0] for call in run.call_args_list if "install" in call.args[0])
    assert "--index" not in install and "--index-strategy" not in install
    if platform == "Linux":
        assert install[install.index("--torch-backend") + 1] == "cpu"
    else:
        assert "--torch-backend" not in install
    assert str((tmp_path / "core.whl").resolve()) + "[studio]" in install
    assert str((tmp_path / "library.whl").resolve()) in install
    assert json.loads((root / "runtime.json").read_text())["STUDIO_TEST_PYTHON"] == str(executable)
    process.terminate.assert_called_once()
    process.wait.assert_called_once_with(timeout=15)


def test_studio_ci_builds_once_and_tests_both_trusted_linux_installations(tmp_path):
    assert "pull_request" not in WORKFLOW["on"]
    assert "pull_request_target" not in WORKFLOW["on"]
    assert WORKFLOW["on"]["push"]["branches"] == ["**"]
    tool_paths = next(
        step["run"]
        for step in WORKFLOW["jobs"]["package"]["steps"]
        if step.get("name") == "Configure writable uv tool paths"
    )
    assert "UV_TOOL_DIR=$RUNNER_TEMP/" in tool_paths
    assert "UV_TOOL_BIN_DIR=$RUNNER_TEMP/" in tool_paths
    assert WORKFLOW["jobs"]["test"]["runs-on"] == "ika-runner-gpu"
    assert WORKFLOW["env"]["UV_HTTP_TIMEOUT"] == "600"
    assert WORKFLOW["env"]["UV_CONCURRENT_DOWNLOADS"] == "4"
    assert any(
        "assert torch.cuda.is_available()" in step.get("run", "")
        for step in WORKFLOW["jobs"]["test"]["steps"]
    )
    job = WORKFLOW["jobs"]["studio-package"]
    assert job["env"]["OMP_NUM_THREADS"] == job["env"]["MKL_NUM_THREADS"] == "2"
    assert {"package", "studio-build"} <= set(job["needs"])
    assert job["strategy"]["fail-fast"] is False
    assert job["strategy"]["matrix"]["os"] == ["ika-runner"]
    assert set(job["strategy"]["matrix"]["mode"]) == {"tool", "project"}
    build = WORKFLOW["jobs"]["studio-build"]
    assert (
        sum("npm pack --ignore-scripts --json" in step.get("run", "") for step in build["steps"])
        == 1
    )
    assert not any("npm pack" in step.get("run", "") for step in job["steps"])
    assert any(
        step.get("with", {}).get("name") == "studio-distribution${{ env.ARTIFACT_SUFFIX }}"
        for step in job["steps"]
    )
    smoke = Path(__file__).resolve().parents[2] / "studio/scripts/package-smoke.mjs"
    assert '"prepack"' not in smoke.read_text()
    setup = smoke.parents[2] / "scripts/studio-test-runtime.py"
    result = subprocess.run(
        [
            sys.executable,
            str(setup),
            "--wheel",
            "missing.whl",
            "--library-wheel",
            "missing.whl",
            "--mode",
            "tool",
            "--output",
            str(tmp_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 2 and "must be a new directory" in result.stderr


def test_shared_release_triggers_and_studio_channels():
    root = Path(__file__).resolve().parents[2]
    python = YAML(typ="safe").load((root / ".github/workflows/release.yml").read_text())
    assert "startsWith(github.event.release.tag_name, 'v')" in python["jobs"]["validate"]["if"]
    studio = YAML(typ="safe").load((root / ".github/workflows/publish-studio.yml").read_text())
    assert studio["concurrency"] == {
        "group": "publish-studio",
        "cancel-in-progress": False,
        "queue": "max",
    }
    publish = studio["jobs"]["publish"]
    assert studio["on"] == python["on"]
    assert studio["jobs"]["validate"]["if"] == python["jobs"]["validate"]["if"]
    assert publish["needs"] == "validate"
    assert publish["environment"]["name"] == "npm"
    assert publish["permissions"]["id-token"] == "write"
    assert publish["runs-on"] == "ubuntu-latest"  # npm OIDC rejects self-hosted runners.
    scripts = "\n".join(step.get("run", "") for step in publish["steps"])
    assert "npm publish" in scripts and "--ignore-scripts" in scripts and "--provenance" in scripts
    assert "npm ci" not in scripts and "npm pack" not in scripts and "npm run build" not in scripts
    assert any(
        step.get("uses") == "./.github/actions/release-artifact" for step in publish["steps"]
    )
    for workflow in (python, studio):
        validation = workflow["jobs"]["validate"]
        assert validation["runs-on"] == "ika-runner"
        assert validation["timeout-minutes"] == 120
        assert "environment" not in validation
        assert "id-token" not in validation.get("permissions", {})
        assert any(
            "scripts/release_candidate.py resolve" in step.get("run", "")
            for step in validation["steps"]
        )
    assert "npm install --global npm@11.21.0" in scripts
    candidate = next(step for step in publish["steps"] if "npm publish" in step.get("run", ""))
    assert (
        candidate["if"] == "github.event_name == 'push' || github.event_name == 'workflow_dispatch'"
    )
    assert "--tag next" in candidate["run"]
    promote = next(step for step in publish["steps"] if "npm dist-tag add" in step.get("run", ""))
    assert promote["if"] == "github.event_name == 'release'"
    assert "npm publish" not in promote["run"]
    assert 'npm dist-tag add "$package" latest' in promote["run"]
    assert any(
        step.get("run") == "python scripts/check-release-versions.py"
        for step in WORKFLOW["jobs"]["static"]["steps"]
    )


@pytest.mark.parametrize(
    "event,tag,prerelease,allowed",
    [
        ("push", "v0.2.3-rc.1", False, True),
        ("workflow_dispatch", "v0.2.3-rc.1", False, True),
        ("release", "v0.2.3-rc.1", True, False),
        ("release", "v0.2.3-rc.1", False, False),
        ("release", "v0.2.3", True, False),
        ("release", "v0.2.3", False, True),
    ],
)
def test_release_events_cannot_promote_rc_or_github_prereleases(event, tag, prerelease, allowed):
    root = Path(__file__).resolve().parents[2]
    github = SimpleNamespace(
        event_name=event,
        event=SimpleNamespace(
            deleted=False, release=SimpleNamespace(tag_name=tag, prerelease=prerelease)
        ),
    )
    for name in ("release.yml", "publish-studio.yml"):
        workflow = YAML(typ="safe").load((root / ".github/workflows" / name).read_text())
        condition = workflow["jobs"]["validate"]["if"].replace("&&", "and").replace("||", "or")
        condition = re.sub(r"!(?!=)", "not ", condition)
        assert (
            eval(
                condition,
                {"__builtins__": {}},
                {"github": github, "startsWith": str.startswith, "contains": lambda a, b: b in a},
            )
            is allowed
        )
    python = YAML(typ="safe").load((root / ".github/workflows/release.yml").read_text())
    assert python["jobs"]["validate"]["outputs"]["version"] == (
        "${{ steps.candidate.outputs.python-version }}"
    )


@pytest.fixture
def release_versions(tmp_path):
    root = Path(__file__).resolve().parents[2]
    (tmp_path / "scripts").mkdir()
    (tmp_path / "library").mkdir()
    (tmp_path / "studio").mkdir()
    script = tmp_path / "scripts/check-release-versions.py"
    shutil.copyfile(root / "scripts/check-release-versions.py", script)
    shutil.copyfile(root / "scripts/release_versions.py", tmp_path / "scripts/release_versions.py")
    for path in ("pyproject.toml", "library/pyproject.toml"):
        (tmp_path / path).write_text('[project]\nversion = "0.3.0"\n')
    (tmp_path / "studio/package.json").write_text(json.dumps({"version": "0.3.0"}))
    (tmp_path / "studio/package-lock.json").write_text(
        json.dumps({"version": "0.3.0", "packages": {"": {"version": "0.3.0"}}})
    )
    (tmp_path / "uv.lock").write_text(
        '[[package]]\nname = "nexuml"\nversion = "0.3.0"\nsource = { editable = "." }\n'
        '[[package]]\nname = "nexuml-library"\nversion = "0.3.0"\n'
        'source = { editable = "library" }\n'
    )
    return script


def test_shared_release_versions_and_tags(release_versions):
    for args, accepted in [
        ([], True),
        (["--tag", "v0.3.0"], True),
        (["--tag", "v0.3.1"], False),
        (["--tag", "v00.3.0"], False),
        (["--tag", "v0.3.0rc1"], False),
        (["--tag", "studio-v0.3.0"], False),
        (["--tag", "main"], False),
    ]:
        result = subprocess.run(
            [sys.executable, str(release_versions), *args], capture_output=True, text=True
        )
        assert (result.returncode == 0) is accepted, result.stderr


@pytest.mark.parametrize(
    "path",
    [
        "pyproject.toml",
        "library/pyproject.toml",
        "studio/package.json",
        "studio/package-lock.json",
        "lock-root",
    ],
)
def test_shared_release_rejects_version_drift(release_versions, path):
    root = release_versions.parents[1]
    target = root / ("studio/package-lock.json" if path == "lock-root" else path)
    if path.endswith(".toml"):
        target.write_text('[project]\nversion = "0.4.0"\n')
    else:
        value = json.loads(target.read_text())
        if path == "lock-root":
            value["packages"][""]["version"] = "0.4.0"
        else:
            value["version"] = "0.4.0"
        target.write_text(json.dumps(value))
    result = subprocess.run([sys.executable, str(release_versions)], capture_output=True, text=True)
    assert result.returncode != 0
    assert "Package versions must match" in result.stderr


@pytest.mark.parametrize("registry", ["matching", "different", "missing", "empty"])
def test_studio_promotion_requires_the_tested_registry_integrity(tmp_path, registry):
    if not shutil.which("node") or not shutil.which("bash"):
        pytest.skip("Promotion verifier uses Node and bash")
    root = Path(__file__).resolve().parents[2]
    workflow = YAML(typ="safe").load((root / ".github/workflows/publish-studio.yml").read_text())
    source = next(
        step["run"]
        for step in workflow["jobs"]["publish"]["steps"]
        if "npm dist-tag add" in step.get("run", "")
    )
    (tmp_path / "release-dist/studio").mkdir(parents=True)
    (tmp_path / "release-dist/studio/pack.json").write_text(
        json.dumps([{"integrity": "sha512-tested"}])
    )
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    npm = bin_dir / "npm"
    npm.write_text(
        f"#!{sys.executable}\n"
        "import json, os, sys\n"
        "with open(os.environ['NPM_CALLS'], 'a') as log:\n"
        "    log.write(json.dumps(sys.argv[1:]) + '\\n')\n"
        "if sys.argv[1] == 'view':\n"
        "    print(os.environ['REGISTRY_RESPONSE'])\n"
        "    sys.exit(1 if os.environ['REGISTRY_MODE'] == 'missing' else 0)\n"
    )
    npm.chmod(0o755)
    calls = tmp_path / "calls.jsonl"
    response = (
        '"sha512-tested"'
        if registry == "matching"
        else ('"sha512-other"' if registry == "different" else "")
    )
    result = subprocess.run(
        ["bash", "-e", "-c", source],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        env={
            **os.environ,
            "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
            "RUNNER_TEMP": str(tmp_path),
            "RELEASE_VERSION": "0.3.0",
            "NPM_CALLS": str(calls),
            "REGISTRY_MODE": registry,
            "REGISTRY_RESPONSE": response,
        },
    )
    commands = [json.loads(line) for line in calls.read_text().splitlines()]
    assert commands[0] == ["view", "@nexufed/nexuml-studio@0.3.0", "dist.integrity", "--json"]
    if registry == "matching":
        assert result.returncode == 0, result.stderr
        assert commands[1:] == [["dist-tag", "add", "@nexufed/nexuml-studio@0.3.0", "latest"]]
    else:
        assert result.returncode != 0
        assert len(commands) == 1


def test_robotics_discovery_runs_in_original_and_rebuilt_installed_library_smokes():
    steps = WORKFLOW["jobs"]["package"]["steps"]
    for name in ("Smoke test core and library wheels", "Smoke test rebuilt wheels"):
        command = next(step["run"] for step in steps if step.get("name") == name)
        assert "NEXUML_INSTALLED_DIST_TEST=1" in command
        library_check = next(
            line
            for line in command.splitlines()
            if "test_installed_distributions.py" in line and "library" in line.rsplit("-k ", 1)[-1]
        )
        assert "library" in library_check.rsplit("-k ", 1)[1].strip().strip('"').split(" or ")
    source = (Path(__file__).with_name("test_installed_distributions.py")).read_text()
    assert "def test_library_discovery_does_not_import_robotics(" in source
    metadata = Path(__file__).with_name("test_distribution_artifacts.py").read_text()
    assert "def test_wheel_discovery_does_not_import_robotics(" not in metadata


def test_required_ci_checks_every_job_and_fails_closed(tmp_path):
    if not shutil.which("bash"):
        pytest.skip("CI gate uses bash")
    jobs = WORKFLOW["jobs"]
    gate = jobs["required-ci"]
    assert set(gate["needs"]) == set(jobs) - {"required-ci"}
    assert gate["if"] == "${{ always() }}"
    assert gate["runs-on"] == "ika-runner"
    step = gate["steps"][0]
    result_env = {key: value for key, value in step["env"].items() if key.endswith("_RESULT")}
    assert set(result_env.values()) == {f"${{{{ needs.{name}.result }}}}" for name in gate["needs"]}
    results = dict.fromkeys(result_env, "success")
    env = {**os.environ, "GITHUB_STEP_SUMMARY": str(tmp_path / "summary.md")}

    def run(values):
        return subprocess.run(
            ["bash", "-e", "-c", step["run"]],
            env={**env, **values},
            capture_output=True,
            text=True,
            check=False,
        ).returncode

    assert run(results) == 0
    for name in result_env:
        for outcome in ("failure", "skipped", "cancelled"):
            assert run({**results, name: outcome}) == 1, (name, outcome)


def test_ci_identity_checks_tags_before_builds_and_tests():
    jobs = WORKFLOW["jobs"]
    identity = jobs["release-identity"]
    assert identity["runs-on"] == "ika-runner"
    assert identity["steps"][-1]["run"] == "python scripts/release_candidate.py eligibility"
    for name in ("static", "package", "studio-static", "studio-build"):
        assert jobs[name]["runs-on"] == "ika-runner"
    for name in ("static", "test", "studio-static", "docs-checks", "rl-simulators", "isaaclab"):
        assert jobs[name]["needs"] == "release-identity"
    assert set(jobs["docs-checks"]["with"]) == {"version"}


def test_python_release_tag_push_tests_before_release_publication():
    root = Path(__file__).resolve().parents[2]
    workflow = YAML(typ="safe").load((root / ".github/workflows/release.yml").read_text())
    assert workflow["on"]["push"] == {"tags": ["v*"]}
    assert workflow["on"]["release"] == {"types": ["published"]}
    assert "workflow_dispatch" in workflow["on"]
    jobs = workflow["jobs"]
    assert workflow["permissions"] == {"actions": "read", "contents": "read"}
    assert jobs["validate"]["runs-on"] == "ika-runner"
    for name, environment in (
        ("publish-testpypi-core", "testpypi"),
        ("publish-testpypi-library", "testpypi-library"),
        ("publish-pypi-core", "pypi"),
        ("publish-pypi-library", "pypi-library"),
    ):
        assert jobs[name]["runs-on"] == "ubuntu-latest"
        assert jobs[name]["environment"]["name"] == environment
        assert jobs[name]["permissions"] == {
            "actions": "read",
            "contents": "read",
            "id-token": "write",
        }
        if name.endswith("-core"):
            assert jobs[name]["needs"] == "validate"
        else:
            assert jobs[name]["needs"] == ["validate", name.replace("-library", "-core")]
        assert any(
            step.get("uses") == "pypa/gh-action-pypi-publish@release/v1"
            for step in jobs[name]["steps"]
        )
    for name, publisher in (
        ("verify-testpypi", "publish-testpypi-library"),
        ("github-release", "publish-pypi-library"),
    ):
        assert jobs[name]["runs-on"] == "ika-runner"
        assert jobs[name]["needs"] == ["validate", publisher]
        assert "id-token" not in jobs[name].get("permissions", {})
    assert jobs["validate"]["if"].startswith(
        "(github.event_name == 'push' && !github.event.deleted) ||"
    )
    for name in ("publish-testpypi-core", "publish-testpypi-library", "verify-testpypi"):
        assert jobs[name]["if"] == (
            "github.event_name == 'push' || github.event_name == 'workflow_dispatch'"
        )
    for name in ("publish-pypi-core", "publish-pypi-library", "github-release"):
        assert jobs[name]["if"] == "github.event_name == 'release'"
    validation = "\n".join(step.get("run", "") for step in jobs["validate"]["steps"])
    assert "scripts/release_candidate.py resolve" in validation
    assert "--require-testpypi" in validation
    assert jobs["publish-pypi-core"]["needs"] == "validate"
    assert "publish-pypi-library" in jobs["github-release"]["needs"]
    assert "publish-pypi-core" in jobs["publish-pypi-library"]["needs"]
    for name in (
        "publish-testpypi-core",
        "publish-testpypi-library",
        "publish-pypi-core",
        "publish-pypi-library",
        "github-release",
    ):
        download = next(
            step
            for step in jobs[name]["steps"]
            if step.get("uses") == "./.github/actions/release-artifact"
        )
        assert download["with"]["manifest-id"] == "${{ needs.validate.outputs.manifest-id }}"
        assert download["with"]["artifact-id"] == "${{ needs.validate.outputs.python-id }}"
        assert download["with"]["group"] == "python"
        assert not any("uv build" in step.get("run", "") for step in jobs[name]["steps"])
    verification = jobs["verify-testpypi"]
    assert verification["env"]["NEXUML_EXPECTED_VERSION"] == "${{ needs.validate.outputs.version }}"
    scripts = "\n".join(step.get("run", "") for step in verification["steps"])
    assert "--group wheels" in scripts
    assert "record-testpypi" in scripts
    assert scripts.index("--group wheels") < scripts.index("uv pip install")
    assert scripts.index("test_installed_distributions.py -k library") < scripts.index(
        "record-testpypi"
    )
    assert not any(step.get("continue-on-error") for step in verification["steps"])
    assert any(
        step.get("with", {}).get("name") == "testpypi-verification-${{ github.run_attempt }}"
        for step in verification["steps"]
    )


def test_tag_ci_prepares_every_package_checkout_before_use():
    root = Path(__file__).resolve().parents[2]
    assert WORKFLOW["on"]["push"]["tags"] == ["v*"]
    assert WORKFLOW["env"]["ARTIFACT_SUFFIX"] == (
        "${{ startsWith(github.ref, 'refs/tags/') && format('-{0}', github.run_attempt) || '' }}"
    )
    jobs = WORKFLOW["jobs"]
    assert jobs["release-identity"]["runs-on"] == "ika-runner"
    for name in ("static", "test", "studio-static", "docs-checks"):
        assert jobs[name]["needs"] == "release-identity"
    docs = YAML(typ="safe").load((root / ".github/workflows/docs-checks.yml").read_text())
    for job in [
        jobs[name]
        for name in ("static", "test", "package", "studio-static", "studio-build", "studio-package")
    ] + [docs["jobs"]["check"]]:
        steps = job["steps"]
        prepared = next(
            i
            for i, step in enumerate(steps)
            if step.get("uses") == "./.github/actions/prepare-release"
        )
        assert steps[prepared]["if"] == "startsWith(github.ref, 'refs/tags/')"
        for i, step in enumerate(steps):
            command = step.get("run", "")
            if any(
                value in command
                for value in (
                    "uv pip install",
                    "uv sync",
                    "uv build",
                    "npm ci",
                    "run check",
                    "studio-test-runtime.py",
                )
            ):
                assert i > prepared
            if step.get("with", {}).get("cache"):
                assert "!startsWith(github.ref" in step["with"]["cache"]
    gate = jobs["required-ci"]
    assert gate["runs-on"] == "ika-runner"
    assert gate["steps"][0]["name"] == "Verify required jobs"
    assert any(
        "scripts/release_candidate.py create" in step.get("run", "") for step in gate["steps"]
    )
    manifest = gate["steps"][-1]
    assert manifest["with"]["name"] == "release-candidate-${{ github.run_attempt }}"
    assert manifest["with"]["retention-days"] == 7
    action = YAML(typ="safe").load(
        (root / ".github/actions/release-artifact/action.yml").read_text()
    )
    assert "--group" in action["runs"]["steps"][-1]["run"]
    assert "scripts/release_candidate.py verify" in action["runs"]["steps"][-1]["run"]
