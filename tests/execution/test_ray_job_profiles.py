from __future__ import annotations

import json
import re
import shlex
import signal
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
from ruamel.yaml import YAML
from typer.testing import CliRunner

from nexuml.cli import main
from nexuml.core.config import ResolvedConfig
from nexuml.core.types import ScenarioSpec
from nexuml.execution import load_ray_job_profile, submit_ray_job
from nexuml.execution.definitions import LocalExecution, RayClusterExecution, RayJobsSDKExecution

PROFILE = Path("configs/execution/ray.yaml")
runner = CliRunner()


def test_profile_and_example_scenarios_survive_ray_upload_ignore_matching():
    pytest.importorskip("ray")
    from ray._private.thirdparty.pathspec import PathSpec

    patterns = Path(".gitignore").read_text().splitlines()
    spec = PathSpec.from_lines("gitwildmatch", patterns)
    # Ray walks directory paths without trailing slashes, unlike git's traversal.
    for path in (
        "configs",
        "configs/execution",
        str(PROFILE),
        "configs/lerobot",
        "library/src/nexuml_library/scenarios/reinforcement/isaaclab.py",
        "configs/lerobot/so101_public_bc.py",
    ):
        assert not spec.match_file(path)
    assert spec.match_file("configs/private.yaml")
    assert spec.match_file("configs/execution/private.yaml")
    assert spec.match_file("configs/robotics")
    assert spec.match_file("configs/lerobot/private.py")


@pytest.fixture(autouse=True)
def forbid_unmocked_training_and_submission(monkeypatch):
    import nexuml.core.compiler as compiler
    import nexuml.training.lightning as lightning

    monkeypatch.setattr(compiler, "compile", lambda *_: pytest.fail("compiled locally"))
    monkeypatch.setattr(lightning, "NexuSession", lambda **_: pytest.fail("trained locally"))
    try:
        import ray.job_submission as sdk
    except ImportError:
        return
    monkeypatch.setattr(
        sdk, "JobSubmissionClient", lambda *_, **__: pytest.fail("unmocked Ray SDK client")
    )


def test_project_profile_supplies_locked_setup_and_private_local_environments():
    assert YAML(typ="safe").load(PROFILE.read_text()) == {
        "type": "ray-jobs-sdk",
        "version": "1",
        "params": {
            "setup_command": [
                "uv",
                "sync",
                "--locked",
                "--python",
                "3.12",
                "--extra",
                "library",
                "--extra",
                "ray",
                "--extra",
                "reinforcement",
            ],
            "project_files": [
                "README.md",
                "LICENSE",
                "src/nexuml",
                "library/pyproject.toml",
                "library/README.md",
                "library/LICENSE",
                "library/src",
            ],
        },
    }
    first = load_ray_job_profile(PROFILE)
    second = load_ray_job_profile(PROFILE)

    assert isinstance(first, RayJobsSDKExecution)
    assert first.setup_command == [
        "uv",
        "sync",
        "--locked",
        "--python",
        "3.12",
        "--extra",
        "library",
        "--extra",
        "ray",
        "--extra",
        "reinforcement",
    ]
    assert first.entrypoint_num_gpus == 1
    assert first.entrypoint_resources == {}
    assert first.address is None and first.verify is True
    for profile in (first, second):
        env = profile.runtime_env["env_vars"]
        venv = Path(env["UV_PROJECT_ENVIRONMENT"])
        assert venv.parent == Path("/tmp/ray/nexuml-envs")
        assert venv.name == "{run_id}"
        assert shlex.split(profile.py_executable) == [
            str(venv / "bin/python"),
            "-u",
            "-X",
            "faulthandler",
        ]
        assert env["UV_CACHE_DIR"] == "/tmp/ray/uv-cache"
        assert env["UV_LINK_MODE"] == "hardlink"
        assert env["UV_HTTP_TIMEOUT"] == "600"
        assert env["UV_CONCURRENT_DOWNLOADS"] == "4"
    assert first == second
    assert first.runtime_env["working_dir"] == "."
    assert "UV_CACHE_DIR" not in PROFILE.read_text()  # Settings come from the Python class.


def test_cli_profile_keeps_the_scenarios_learner_topology(monkeypatch):
    import nexuml.execution as execution

    inner = RayClusterExecution(workers=2, resources_per_worker={"CPU": 1, "GPU": 1})
    recipe = ScenarioSpec(name="distributed", execution=inner)
    monkeypatch.setattr(main, "_get_scenario_fn", lambda _: lambda: recipe)
    submitted = []
    monkeypatch.setattr(execution, "run", lambda spec, **_: submitted.append(spec) or "job")
    result = runner.invoke(main.app, ["train", "distributed", "--execution-profile", str(PROFILE)])
    assert result.exit_code == 0, (result.output, result.exception)
    assert len(submitted) == 1
    outer = submitted[0].execution
    assert outer.inner == inner and outer.entrypoint_num_gpus == 0


@pytest.mark.parametrize(
    "content",
    [
        "",
        "[]",
        "kind: local",
        "kind: ray",
        "kind: ray_job",
        '{"type":"local","version":"1","params":{}}',
        '{"type":"ray-cluster","version":"1","params":{}}',
        '{"type":"ray-job","version":"1","params":{}}',
        '{"type":"ray-jobs-sdk","version":"1","params":{"unknown":true}}',
        '{"type":"ray-jobs-sdk","version":"1","params":{"entrypoint_num_gpus":-1}}',
        '{"type":"ray-jobs-sdk","version":"1","params":{"setup_command":[]}}',
        "type: ray-jobs-sdk\ntype: ray-jobs-sdk\nversion: '1'\nparams: {}",
        "type: ray-jobs-sdk\nversion: '1'\nparams: [",
        "!!python/object/apply:builtins.print [must-not-execute]",
    ],
)
def test_invalid_profile_fails_before_submission(tmp_path, monkeypatch, content):
    import nexuml.execution as execution

    path = tmp_path / "invalid.yaml"
    path.write_text(content)
    monkeypatch.setattr(main, "_get_scenario_fn", lambda _: lambda: ScenarioSpec(name="test"))
    monkeypatch.setattr(execution, "run", lambda *_, **__: pytest.fail("invalid profile submitted"))
    result = runner.invoke(main.app, ["train", "test", "--execution-profile", str(path)])
    assert result.exit_code == 1
    assert "Execution profile error" in result.output
    assert "Ray job submitted" not in result.output


def test_missing_profile_is_actionable(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "_get_scenario_fn", lambda _: lambda: ScenarioSpec(name="test"))
    result = runner.invoke(
        main.app, ["train", "test", "--execution-profile", str(tmp_path / "missing.yaml")]
    )
    assert result.exit_code == 1
    assert "Execution profile error" in result.output


@pytest.mark.parametrize(
    "configured, override, selected",
    [("headless", None, "headless"), ("viser", None, "viser"), ("viser", "headless", "headless")],
)
def test_play_with_trusted_profile_submits_before_loading_local_weights(
    tmp_path, monkeypatch, configured, override, selected
):
    from nexuml.core import export
    from nexuml.execution import ray_job
    from nexuml.interaction import playback

    config = tmp_path / "play.yaml"
    ResolvedConfig.from_scenario(ScenarioSpec(name="play-test", playback_viewer=configured)).save(
        config
    )
    monkeypatch.setattr(export, "load_inference_package", lambda *_: pytest.fail("weights read"))
    monkeypatch.setattr(playback, "play_policy", lambda *_, **__: pytest.fail("played locally"))
    submitted = []
    monkeypatch.setattr(
        ray_job, "submit_ray_job", lambda spec, **kwargs: submitted.append((spec, kwargs)) or "id"
    )
    result = runner.invoke(
        main.app,
        [
            "play",
            "/worker state/actor",
            "--config",
            str(config),
            "--execution-profile",
            str(PROFILE),
            "--device",
            "cuda:0",
            "--num-envs",
            "2",
            "--steps",
            "8",
            "--seed",
            "23",
            "--stochastic",
            "--real-time",
            "--record",
            "/worker state/video",
            "--record-frames",
            "3",
            "--record-format",
            "mp4",
            *(["--viewer", override] if override is not None else []),
        ],
    )
    assert result.exit_code == 0, result.output
    ((scenario, options),) = submitted
    assert isinstance(scenario.execution, RayJobsSDKExecution)
    assert options["operation"] == "play"
    assert options["model_package"] == Path("/worker state/actor")
    assert options["device"] == "cuda:0"
    assert options["playback"] == {
        "viewer": selected,
        "num_envs": 2,
        "steps": 8,
        "episodes": None,
        "seed": 23,
        "stochastic": True,
        "real_time": True,
        "record": Path("/worker state/video"),
        "record_frames": 3,
        "record_format": "mp4",
    }
    assert "Ray job submitted: id" in result.output
    assert "Worker recording output (not yet produced)" in result.output
    assert "Playback complete:" not in result.output


@pytest.mark.parametrize("source", ["name", "config", "file"])
def test_cli_profile_replaces_execution_then_applies_overrides(tmp_path, monkeypatch, source):
    import nexuml.execution as execution
    import nexuml.core.compiler as compiler
    import nexuml.training.lightning as lightning

    scenario = ScenarioSpec(name="profile-test")
    args = ["train"]
    if source == "name":
        monkeypatch.setattr(main, "_get_scenario_fn", lambda _: lambda: scenario)
        args += [scenario.name]
    elif source == "config":
        path = tmp_path / "scenario.yaml"
        ResolvedConfig.from_scenario(scenario).save(path)
        args += ["--config", str(path)]
    else:
        path = tmp_path / "scenario.py"
        path.write_text(
            "from nexuml.core.types import ScenarioSpec\n"
            "def scenario():\n    return ScenarioSpec(name='profile-test')\n"
        )
        args += ["--scenario-file", str(path), "--artifact-dir", str(tmp_path / "receipt")]
    submitted = []
    monkeypatch.setattr(execution, "run", lambda spec, **_: submitted.append(spec) or "ray_profile")
    monkeypatch.setattr(compiler, "compile", lambda *_: pytest.fail("compiled locally"))
    monkeypatch.setattr(lightning, "NexuSession", lambda **_: pytest.fail("trained locally"))
    setup = ["uv", "sync", "--locked", "--extra", "isaac", "--extra", "ray"]
    result = runner.invoke(
        main.app,
        [
            *args,
            "--execution-profile",
            str(PROFILE),
            "--max-epochs",
            "5",
            "-O",
            "training.max_epochs=2",
            "-O",
            f"execution.setup_command={json.dumps(setup)}",
            "-O",
            "execution.verify=/certs/private-ca.pem",
            "-O",
            'execution.entrypoint_resources={"pool_gpu_workers":2}',
            "-O",
            "execution.runtime_env.env_vars.NEXUML_LOGS_ROOT=/mnt/data/unique-run",
        ],
    )
    assert result.exit_code == 0, result.output
    assert len(submitted) == 1
    remote = submitted[0]
    assert isinstance(remote.execution, RayJobsSDKExecution)
    assert remote.training.max_epochs == 2
    assert remote.execution.setup_command == setup
    assert remote.execution.verify == "/certs/private-ca.pem"
    assert remote.execution.entrypoint_resources == {"pool_gpu_workers": 2}
    assert remote.execution.runtime_env["env_vars"]["UV_CACHE_DIR"] == "/tmp/ray/uv-cache"
    assert remote.execution.runtime_env["env_vars"]["NEXUML_LOGS_ROOT"] == "/mnt/data/unique-run"
    assert "Ray job submitted: ray_profile" in result.output
    assert "Training complete" not in result.output
    if source == "file":
        saved = ResolvedConfig.load(tmp_path / "receipt/resolved_scenario.yaml")
        assert saved.execution == remote.execution


def test_profile_requires_explicit_scenario_before_checkpoint_loading():
    result = runner.invoke(
        main.app,
        ["train", "--trainer-checkpoint", "worker-only.ckpt", "--execution-profile", str(PROFILE)],
    )
    assert result.exit_code == 1
    assert "requires a scenario/config/scenario-file" in result.output


def test_profile_submits_worker_checkpoint_without_local_session(monkeypatch):
    import nexuml.execution as execution
    import nexuml.training.lightning as lightning

    monkeypatch.setattr(main, "_get_scenario_fn", lambda _: lambda: ScenarioSpec(name="test"))
    submitted = []
    monkeypatch.setattr(execution, "run", lambda spec, **_: submitted.append(spec) or "resume_job")
    monkeypatch.setattr(lightning, "NexuSession", lambda **_: pytest.fail("resumed locally"))
    result = runner.invoke(
        main.app,
        [
            "train",
            "test",
            "--execution-profile",
            str(PROFILE),
            "--trainer-checkpoint",
            "/mnt/data/worker-only.ckpt",
        ],
    )
    assert result.exit_code == 0, result.output
    assert len(submitted) == 1
    assert isinstance(submitted[0].execution, RayJobsSDKExecution)
    assert "Ray job submitted: resume_job" in result.output


def test_profile_cpu_overrides_clear_gpu_and_pool(monkeypatch):
    import nexuml.execution as execution

    monkeypatch.setattr(main, "_get_scenario_fn", lambda _: lambda: ScenarioSpec(name="test"))
    submitted = []
    monkeypatch.setattr(execution, "run", lambda spec, **_: submitted.append(spec) or "cpu_job")
    result = runner.invoke(
        main.app,
        [
            "train",
            "test",
            "--execution-profile",
            str(PROFILE),
            "-O",
            "execution.entrypoint_num_gpus=0",
            "-O",
            "execution.entrypoint_resources={}",
            "-O",
            "training.accelerator=cpu",
        ],
    )
    assert result.exit_code == 0, result.output
    assert submitted[0].execution.entrypoint_num_gpus == 0
    assert submitted[0].execution.entrypoint_resources == {}
    assert submitted[0].training.accelerator == "cpu"
    assert submitted[0].execution.setup_command is not None


def test_profile_submission_failure_does_not_fall_back(monkeypatch):
    import nexuml.execution as execution
    import nexuml.training.lightning as lightning

    monkeypatch.setattr(main, "_get_scenario_fn", lambda _: lambda: ScenarioSpec(name="test"))

    def fail(*_, **__):
        raise RuntimeError("profile upload rejected")

    monkeypatch.setattr(execution, "run", fail)
    monkeypatch.setattr(lightning, "NexuSession", lambda **_: pytest.fail("fell back locally"))
    result = runner.invoke(main.app, ["train", "test", "--execution-profile", str(PROFILE)])
    assert result.exit_code == 1
    assert isinstance(result.exception, RuntimeError)
    assert "Ray job submitted" not in result.output


def test_profile_reaches_sdk_without_reentering_profile_selection(monkeypatch):
    sdk = pytest.importorskip("ray.job_submission")
    calls = []

    class Client:
        def __init__(self, address, **kwargs):
            assert address is None and kwargs == {"verify": True}

        def submit_job(self, **kwargs):
            root = Path(kwargs["runtime_env"]["working_dir"])
            assert (root / "uv.lock").is_file()
            assert (root / "src/nexuml/cli/main.py").is_file()
            assert (root / "library/pyproject.toml").is_file()
            assert not (root / "tests").exists()
            calls.append(kwargs)
            return "ray_profile"

    monkeypatch.setattr(sdk, "JobSubmissionClient", Client)

    def assert_remote_config(command):
        assert command[4:6] == ["-m", "nexuml.cli.main"]
        args = command[6:]
        assert args[:2] == ["train", "--config"]
        remote = ResolvedConfig.load(Path(args[2]))
        assert isinstance(remote.execution, LocalExecution)
        assert YAML(typ="safe").load(Path(args[2]).read_text())["execution"] == {
            "type": "local",
            "version": "1",
            "params": {},
        }
        return 0

    monkeypatch.setattr(signal, "signal", lambda *_: None)
    monkeypatch.setattr(
        subprocess,
        "Popen",
        lambda command: SimpleNamespace(wait=lambda: assert_remote_config(command)),
    )
    scenario = ScenarioSpec(name="test", execution=load_ray_job_profile(PROFILE))
    assert isinstance(scenario.execution, RayJobsSDKExecution)
    for _ in range(2):
        assert submit_ray_job(scenario) == "ray_profile"
        submitted = calls[-1]
        env = submitted["runtime_env"]["env_vars"]
        assert "{run_id}" not in env["UV_PROJECT_ENVIRONMENT"]
        assert env["UV_PROJECT_ENVIRONMENT"] + "/bin/python" in submitted["entrypoint"]
        assert "{run_id}" in scenario.execution.py_executable
        assert submitted["entrypoint_num_gpus"] == 1
        assert submitted["entrypoint_resources"] == {}
        assert submitted["entrypoint"].startswith("uv sync --locked ")
        assert " && exec /tmp/ray/nexuml-envs/" in submitted["entrypoint"]
        bootstrap = shlex.split(submitted["entrypoint"])[-1]
        with pytest.raises(SystemExit) as worker:
            exec(compile(bootstrap, "<profile-bootstrap>", "exec"), {})
        assert worker.value.code == 0
    assert (
        calls[0]["runtime_env"]["env_vars"]["UV_PROJECT_ENVIRONMENT"]
        != (calls[1]["runtime_env"]["env_vars"]["UV_PROJECT_ENVIRONMENT"])
    )


def test_ray_job_defaults_work_without_a_profile_and_local_default_stays_local():
    execution = RayJobsSDKExecution()
    assert execution.setup_command == ["uv", "sync", "--locked"]
    assert shlex.split(execution.py_executable)[0] == "/tmp/ray/nexuml-envs/{run_id}/bin/python"
    assert execution.entrypoint_num_gpus == 1
    assert execution.entrypoint_resources == {}
    assert execution.runtime_env["env_vars"]["UV_CACHE_DIR"] == "/tmp/ray/uv-cache"
    assert isinstance(ScenarioSpec(name="local-default").execution, LocalExecution)


def test_prepared_environment_opt_out_has_no_implicit_setup_or_uv_settings():
    execution = RayJobsSDKExecution(setup_command=None, entrypoint_num_gpus=0)
    assert execution.setup_command is None
    assert execution.py_executable == "python"
    assert execution.runtime_env == {"working_dir": "."}


def test_class_defaults_preserve_explicit_environment_and_interpreter():
    execution = RayJobsSDKExecution(
        runtime_env={
            "working_dir": ".",
            "env_vars": {
                "UV_CACHE_DIR": "/local/custom-cache",
                "UV_HTTP_TIMEOUT": "900",
                "UV_PROJECT_ENVIRONMENT": "/local/private venv",
                "TOKEN": "secret",
            },
        },
    )
    assert shlex.split(execution.py_executable)[0] == "/local/private venv/bin/python"
    assert execution.runtime_env["env_vars"]["UV_HTTP_TIMEOUT"] == "900"
    assert execution.runtime_env["env_vars"]["UV_CACHE_DIR"] == "/local/custom-cache"
    assert execution.runtime_env["env_vars"]["UV_LINK_MODE"] == "hardlink"
    assert execution.runtime_env["env_vars"]["TOKEN"] == "secret"
    explicit = RayJobsSDKExecution(py_executable="/prepared/python")
    assert explicit.py_executable == "/prepared/python"


def test_class_defaults_roundtrip_without_allocating_a_shared_environment():
    original = ScenarioSpec(name="roundtrip", execution=RayJobsSDKExecution())
    restored = ResolvedConfig.from_yaml(ResolvedConfig.from_scenario(original).to_yaml())
    assert isinstance(restored.execution, RayJobsSDKExecution)
    assert restored.execution == original.execution
    assert "{run_id}" in restored.execution.runtime_env["env_vars"]["UV_PROJECT_ENVIRONMENT"]


def test_documented_cartpole_submission_keeps_setup_and_outputs_explicit(monkeypatch):
    import nexuml.execution as execution
    import nexuml.core.compiler as compiler
    import nexuml.training.lightning as lightning

    guide = Path("docs/src/content/docs/how-to/isaac-cartpole.mdx").read_text()
    remote = guide.split("## Run remotely with Ray Jobs\n", 1)[1].split(
        "## Evaluate the exported policy\n", 1
    )[0]
    blocks = re.findall(r"```bash\n(.*?)```", remote, re.S)
    for block in blocks:
        subprocess.run(["bash", "-n"], input=block, text=True, check=True)
    block = next(block for block in blocks if "nexuml train" in block)
    assert block.index("RUN_ROOT=") < block.index("nexuml train")
    command = block[block.index("nexuml train") :]
    command = command.replace("$RAY_CA_BUNDLE", "/certs/ca.pem").replace(
        "$RUN_ROOT", "/mnt/data/doc-test"
    )
    submitted = []
    monkeypatch.setattr(execution, "run", lambda spec, **_: submitted.append(spec) or "doc_job")
    monkeypatch.setattr(compiler, "compile", lambda *_: pytest.fail("compiled locally"))
    monkeypatch.setattr(lightning, "NexuSession", lambda **_: pytest.fail("trained locally"))
    result = runner.invoke(main.app, shlex.split(command.replace("\\\n", ""))[1:])
    assert result.exit_code == 0, result.output
    scenario = ResolvedConfig.from_scenario(submitted[0])
    assert isinstance(scenario.execution, RayJobsSDKExecution)
    assert scenario.execution.setup_command == [
        "uv",
        "sync",
        "--locked",
        "--python",
        "3.12",
        "--extra",
        "isaac",
        "--extra",
        "ray",
    ]
    assert scenario.execution.verify == "/certs/ca.pem"
    assert scenario.execution.entrypoint_num_gpus == 1
    assert scenario.execution.entrypoint_resources == {"pool_gpu_workers": 1}
    assert scenario.execution.runtime_env["env_vars"]["NEXUML_LOGS_ROOT"] == "/mnt/data/doc-test"
    assert scenario.exports[0].output == "/mnt/data/doc-test/policy"
    from nexuml_library.environments.isaaclab import IsaacLabEnvironment

    assert scenario.interaction is not None
    assert isinstance(scenario.interaction.environment, IsaacLabEnvironment)
    assert scenario.interaction.environment.viewer is None
