"""Training termination semantics with a fake trainer, never a real fit."""

import ast
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest


@pytest.mark.parametrize("code,expected", [(None, 143), (143, 143), (7, 7)])
@pytest.mark.parametrize("shutdown_error", [None, RuntimeError("collector already exited")])
def test_sigterm_preserves_nonzero_status_and_closes_owned_collection(
    monkeypatch, code, expected, shutdown_error
):
    class SIGTERMException(SystemExit):
        pass

    monkeypatch.setitem(
        sys.modules,
        "lightning.pytorch.utilities.exceptions",
        SimpleNamespace(SIGTERMException=SIGTERMException),
    )
    source = Path(__file__).resolve().parents[2] / "src/nexuml/training/lightning.py"
    tree = ast.parse(source.read_text())
    session = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "NexuSession")
    fit = next(n for n in session.body if isinstance(n, ast.FunctionDef) and n.name == "fit")

    class Module:
        def __init__(self):
            self.close_fit_resources = Mock(side_effect=shutdown_error)

    module_type = Module
    module = module_type()
    namespace: dict[str, Any] = {"NexuRLLightningModule": module_type}
    exec(compile(ast.Module(body=[fit], type_ignores=[]), str(source), "exec"), namespace)
    error = SIGTERMException(code)
    owner = SimpleNamespace(
        lightning_module=module,
        trainer=SimpleNamespace(fit=Mock(side_effect=error)),
        trainer_checkpoint=None,
    )
    with pytest.raises(SIGTERMException) as caught:
        namespace["fit"](owner)
    assert caught.value is error and caught.value.code == expected
    if shutdown_error:
        assert str(shutdown_error) in "\n".join(error.__notes__)
    module.close_fit_resources.assert_called_once()
