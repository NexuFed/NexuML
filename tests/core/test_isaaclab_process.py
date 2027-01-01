"""CPU proofs that Kit's accepted fast exit cannot preempt job finalization."""

from pathlib import Path
import asyncio
import signal
import subprocess
import sys
from types import SimpleNamespace

import pytest

from nexuml_library.environments import _isaaclab_runtime as runtime


def test_process_close_follows_job_finalization_and_resets_scope(monkeypatch):
    events: list[object] = []
    launcher = SimpleNamespace(__exit__=lambda *args: events.append(("launcher.exit", args)))
    with runtime.isaaclab_process():
        monkeypatch.setattr(runtime, "_process_launcher", launcher)
        try:
            events.append("train.export")
        finally:
            events.append("logger.finalize")
        assert events == ["train.export", "logger.finalize"]
    assert events[-1] == ("launcher.exit", (None, None, None))
    assert not runtime._process_active and runtime._process_launcher is None


@pytest.mark.parametrize(
    "primary,code,message",
    [
        (RuntimeError("training failed"), 1, "training failed"),
        (KeyboardInterrupt(), 130, "KeyboardInterrupt"),
        (SystemExit(7), 7, ""),
        (SystemExit(0), 0, ""),
        (SystemExit(None), 0, ""),
        (SystemExit("bad job"), 1, "bad job"),
    ],
)
def test_process_shutdown_preserves_failures(monkeypatch, capsys, primary, code, message):
    events = []
    launcher = SimpleNamespace(__exit__=lambda *args: events.append(args))
    with pytest.raises(type(primary)) as caught, runtime.isaaclab_process():
        monkeypatch.setattr(runtime, "_process_launcher", launcher)
        raise primary
    assert caught.value is primary
    assert len(events) == 1 and events[0][:2] == (type(primary), primary)
    assert message in capsys.readouterr().err
    assert not runtime._process_active and runtime._process_launcher is None


def test_process_cleanup_failure_preserves_primary(monkeypatch):
    def fail_close(error_type, error, tb):
        assert error is primary and error_type is ValueError
        raise RuntimeError("Kit close failed")

    primary = ValueError("export failed")
    with pytest.raises(ValueError) as caught, runtime.isaaclab_process():
        monkeypatch.setattr(runtime, "_process_launcher", SimpleNamespace(__exit__=fail_close))
        raise primary
    assert caught.value is primary
    assert "Kit close failed" in "\n".join(primary.__notes__)


@pytest.mark.parametrize("primary", [ValueError("worker build failed"), KeyboardInterrupt()])
def test_rollout_scope_closes_native_app_and_returns_failure_to_worker(monkeypatch, primary):
    from nexuml_library.scenarios.reinforcement.isaaclab_state_task import reference_environment

    exits = []
    launcher = SimpleNamespace(__exit__=lambda *args: exits.append(args))
    definition = reference_environment()
    with pytest.raises(type(primary)) as caught, definition.rollout_scope():
        monkeypatch.setattr(runtime, "_process_launcher", launcher)
        raise primary
    assert caught.value is primary
    assert exits == [(None, None, None)]
    assert not runtime._process_active and not runtime._process_returning_close


def test_returning_scope_releases_physx_timeline_before_kit_close_and_reacquires(
    monkeypatch,
):
    events = []
    initial = object()
    replacement = object()
    manager = SimpleNamespace(_timeline=initial, _subscriptions={})
    monkeypatch.setitem(
        sys.modules, runtime._PHYSX_MANAGER_MODULE, SimpleNamespace(PhysxManager=manager)
    )
    timeline = SimpleNamespace(
        acquire_timeline_interface=lambda: SimpleNamespace(get_timeline=lambda _: replacement)
    )
    monkeypatch.setattr(runtime, "import_module", lambda name: {"omni.timeline": timeline}[name])
    owner = SimpleNamespace(device="cuda:0", _rendering=False)

    def launch(*args):
        return SimpleNamespace(
            __enter__=lambda: None,
            __exit__=lambda *exc: events.append((manager._timeline, exc)),
        )

    with runtime.isaaclab_process(returning_close=True):
        runtime._launch_environment(owner, None, launch, lambda: True)
        assert manager._timeline is initial
    assert manager._timeline is None

    with pytest.raises(RuntimeError, match="training failed"):
        with runtime.isaaclab_process(returning_close=True):
            runtime._launch_environment(owner, None, launch, lambda: True)
            assert manager._timeline is replacement
            raise RuntimeError("training failed")
    assert events == [(None, (None, None, None))] * 2
    assert manager._timeline is None


@pytest.mark.parametrize("primary", [asyncio.CancelledError(), BaseException("cancelled")])
def test_base_exception_cancellation_gets_nonzero_native_close_status(monkeypatch, primary):
    exits = []
    launcher = SimpleNamespace(__exit__=lambda kind, error, tb: exits.append((kind, error)))
    with pytest.raises(type(primary)) as caught, runtime.isaaclab_process():
        monkeypatch.setattr(runtime, "_process_launcher", launcher)
        raise primary
    assert caught.value is primary
    assert len(exits) == 1 and exits[0][0] is SystemExit and exits[0][1].code == 1


def test_no_app_is_allocated_for_a_job_that_never_builds_a_runtime():
    previous = signal.getsignal(signal.SIGTERM)
    with runtime.isaaclab_process():
        assert runtime._process_active and runtime._process_launcher is None
        assert signal.getsignal(signal.SIGTERM) is runtime._terminate_job
    assert signal.getsignal(signal.SIGTERM) is previous


def test_nested_process_scope_does_not_close_the_outer_app():
    with runtime.isaaclab_process():
        with runtime.isaaclab_process():
            assert runtime._process_active
        assert runtime._process_active


def test_native_allocation_requires_process_boundary_before_cuda_probe():
    with pytest.raises(RuntimeError, match="environment.job_scope"):
        runtime._create_environment(None, None, None)


def test_conflicting_nested_definitions_reject_before_native_allocation():
    from nexuml_library.scenarios.reinforcement.isaaclab_state_task import reference_environment

    first = reference_environment()
    second = reference_environment("Isaac-Reach-Franka")
    with first.job_scope():
        with first.job_scope():
            assert runtime._process_definition == first
        with pytest.raises(RuntimeError, match="Conflicting Isaac"):
            with second.job_scope():
                pytest.fail("conflicting scope executed")
    assert not runtime._process_active


def test_sigterm_unwinds_environment_and_logger_before_app_close(tmp_path):
    script = tmp_path / "sigterm.py"
    script.write_text(
        "from types import SimpleNamespace\nimport sys\n"
        "from nexuml_library.environments import _isaaclab_runtime as runtime\n"
        "with runtime.isaaclab_process():\n"
        "    runtime._process_launcher = SimpleNamespace(\n"
        "        __exit__=lambda kind, error, tb: print('APP_CLOSE', error.code, flush=True))\n"
        "    try:\n"
        "        print('READY', flush=True)\n"
        "        sys.stdin.readline()\n"
        "    finally:\n"
        "        print('ENV_CLOSE', flush=True)\n"
        "        print('LOGGER_FAILED', flush=True)\n"
    )
    process = subprocess.Popen(
        [sys.executable, str(script)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert process.stdout is not None
        assert process.stdout.readline().strip() == "READY"
        process.send_signal(signal.SIGTERM)
        stdout, stderr = process.communicate(timeout=15)
        assert process.returncode == 143, stderr
        assert stdout.splitlines() == ["ENV_CLOSE", "LOGGER_FAILED", "APP_CLOSE 143"]
    finally:
        if process.poll() is None:
            process.kill()
            process.communicate()


@pytest.mark.parametrize("module", [False, True])
def test_python_entrypoint_preserves_arguments_imports_and_exit_status(tmp_path, module):
    (tmp_path / "sibling.py").write_text("value = 17\n")
    script = tmp_path / "job.py"
    script.write_text(
        "import sys\nfrom sibling import value\n"
        "from nexuml_library.environments._isaaclab_runtime import _process_active\n"
        "assert _process_active and value == 17\n"
        "assert sys.argv[1:] == ['argument']\n"
        "print('JOB_FINALIZED', flush=True)\nraise SystemExit(7)\n"
    )
    entry = Path(__file__).resolve().parents[1] / "fixtures/isaaclab_run.py"
    target = ["-m", "job"] if module else [str(script)]
    result = subprocess.run(
        [sys.executable, str(entry), *target, "argument"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 7, result.stdout + result.stderr
    assert "JOB_FINALIZED" in result.stdout
