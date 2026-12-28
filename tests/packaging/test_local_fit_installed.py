"""Installed-wheel SDK proof with server and simulator imports unavailable."""

import importlib.abc
import importlib.util
import os
from pathlib import Path
import runpy
import sys

import pytest

pytestmark = pytest.mark.skipif(
    "NEXUML_INSTALLED_DIST_TEST" not in os.environ,
    reason="installed distribution environment was not requested",
)


def test_installed_library_fit_without_server_or_simulator(tmp_path, monkeypatch):
    forbidden = {"fastapi", "uvicorn", "grpc", "isaacsim", "isaaclab", "omni", "pxr"}

    class BlockOptional(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path=None, target=None):
            if fullname.split(".")[0] in forbidden:
                raise ModuleNotFoundError(f"optional dependency blocked: {fullname}")

    assert not forbidden.intersection(sys.modules)
    original_find_spec = importlib.util.find_spec

    def absent_spec(name, package=None):
        if name.split(".")[0] in forbidden:
            return None
        return original_find_spec(name, package)

    # Availability probes see genuine absence; actual optional imports still fail.
    monkeypatch.setattr(importlib.util, "find_spec", absent_spec)
    blocker = BlockOptional()
    sys.meta_path.insert(0, blocker)
    try:
        import nexuml
        import nexuml_library
        from nexuml.training import EpisodeAssignment, FitBudget, NexuSession

        roots = {Path("src").resolve(), Path("library/src").resolve()}
        assert roots.isdisjoint(Path(p).resolve() for p in sys.path if p)
        assert not any(
            str(Path(module.__file__).resolve()).startswith(str(root))
            for module in (nexuml, nexuml_library)
            for root in roots
        )
        test_dir = Path(__file__).resolve().parents[1] / "core"
        monkeypatch.syspath_prepend(str(test_dir))
        unit = runpy.run_path(str(test_dir / "test_local_fit.py"))
        session = NexuSession(unit["recipe"](tmp_path, robot=True))
        start = session.describe(include_source=False).start
        result = session.fit_once(
            EpisodeAssignment(), start=start, budget=FitBudget(steps=3), seed=7
        )
        assert result.train_windows == 8 and result.episodes == 2
        assert result.metrics["optimizer_steps"] == 3
        assert result.provenance["optimizer_mode"] == "reset"
        assert not forbidden.intersection(sys.modules)
    finally:
        sys.meta_path.remove(blocker)
