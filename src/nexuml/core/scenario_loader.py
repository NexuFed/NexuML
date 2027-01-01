"""Trusted Python scenario/tuning file loading."""

from __future__ import annotations

import ast
import hashlib
import inspect
import json
import sys
from contextlib import contextmanager
from dataclasses import dataclass, field
from importlib.machinery import PathFinder, SourceFileLoader
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from threading import RLock
from types import ModuleType
from typing import Any, Callable, Mapping, Sequence, get_type_hints

from pydantic import TypeAdapter, ValidationError

from nexuml.core.types import ScenarioSpec, TuningSpec

_IMPORT_LOCK = RLock()


class _ProjectSourceLoader(SourceFileLoader):
    def get_code(self, fullname):
        source = self.get_filename(fullname)
        return self.source_to_code(self.get_data(source), source)


class _ProjectSourceFinder:
    def __init__(self, root: Path, local_names: set[str]):
        self.root = root
        self.local_names = local_names

    def find_spec(self, fullname, path=None, target=None):
        name = fullname.partition(".")[0]
        if name not in self.local_names and not name.startswith("nexuml_scenario_file_"):
            return None
        spec = PathFinder.find_spec(fullname, path, target)
        if spec is not None and isinstance(spec.loader, SourceFileLoader):
            if Path(spec.loader.path).resolve().is_relative_to(self.root):
                spec.loader = _ProjectSourceLoader(fullname, spec.loader.path)
                return spec
        return None


@dataclass(frozen=True)
class LoadedScenarioFile:
    """Loaded trusted scenario file plus optional agent metadata."""

    path: Path
    scenario: ScenarioSpec
    source: str
    implementation_sha256: str | None = None
    hypothesis: str | None = None
    parent: str | None = None
    tags: list[str] = field(default_factory=list)
    search_space: dict[str, dict[str, Any]] | None = None
    tuning_spec: TuningSpec | None = None
    build_factory: Callable[..., ScenarioSpec] | None = None


def project_root_for(path: Path) -> Path:
    """Return the project root directory for a given path."""
    start = path if path.is_dir() else path.parent
    for candidate in [start, *start.parents]:
        if (candidate / ".git").exists() or (candidate / "pyproject.toml").exists():
            return candidate.resolve()
    return Path.cwd().resolve()


def _module_name_for_path(path: Path, source: str) -> str:
    digest = hashlib.sha256(f"{path.resolve()}\0{source}".encode("utf-8")).hexdigest()[:16]
    return f"nexuml_scenario_file_{path.stem}_{digest}"


@contextmanager
def _project_imports(root: Path, parent: Path):
    """Keep local module names bound to this project during factory execution.

    Yields:
        A function returning the project's imported module names.
    """
    roots = tuple(dict.fromkeys((parent, root)))
    local_names = {
        entry.stem if entry.suffix == ".py" else entry.name
        for directory in roots
        for entry in directory.iterdir()
        if entry.is_dir() or entry.suffix == ".py"
    } - sys.stdlib_module_names

    def local_modules():
        return {name for name in tuple(sys.modules) if name.partition(".")[0] in local_names}

    with _IMPORT_LOCK:
        displaced = {name: sys.modules.pop(name) for name in local_modules()}
        original_path = sys.path[:]
        sys.path[:0] = [str(directory) for directory in roots]
        finder = _ProjectSourceFinder(root, local_names)
        sys.meta_path.insert(sys.meta_path.index(PathFinder), finder)
        try:
            yield local_modules
        finally:
            for name in local_modules():
                sys.modules.pop(name, None)
            sys.modules.update(displaced)
            sys.meta_path.remove(finder)
            sys.path[:] = original_path


def _load_python_module(path: Path, source: str, root: Path | None = None) -> ModuleType:
    root = root or project_root_for(path)
    if not path.is_relative_to(root):
        root = path.parent
    module_name = _module_name_for_path(path, source)
    spec = spec_from_file_location(module_name, path)
    if spec is None:
        raise ValueError(f"Cannot load Python module from {path}")
    module = module_from_spec(spec)
    package_name = f"{module_name}_project"
    for name in tuple(sys.modules):
        if name.startswith(package_name + "."):
            del sys.modules[name]
    package_dir = root
    # Give a directly loaded file relative imports within its trusted project.
    for part in ("", *path.parent.relative_to(root).parts):
        if part:
            package_name += f".{part}"
            package_dir /= part
        package = ModuleType(package_name)
        package.__path__ = [str(package_dir)]
        sys.modules[package_name] = package
    module.__package__ = package_name
    sys.modules.pop(module_name, None)
    sys.modules[module_name] = module
    try:
        exec(compile(source, str(path), "exec"), module.__dict__)
    except Exception:
        sys.modules.pop(module_name, None)
        raise
    return module


def _handoff_sources(entry: Path, root: Path) -> set[Path]:
    """Find local Python dependencies of an evaluation handoff without importing it.

    Returns:
        Trusted Python sources reachable through local imports.
    """
    pending = [entry]
    sources: set[Path] = set()
    for path in pending:
        path = path.resolve()
        if path in sources or not path.is_relative_to(root) or not path.is_file():
            continue
        sources.add(path)
        if path.suffix != ".py":
            continue
        for node in ast.walk(ast.parse(path.read_bytes(), filename=str(path))):
            if isinstance(node, ast.Import):
                names = [entry.name for entry in node.names]
                bases = (path.parent, root)
            elif isinstance(node, ast.ImportFrom):
                imported = node.module or ""
                names = [imported, *(f"{imported}.{alias.name}".strip(".") for alias in node.names)]
                bases = (
                    (path.parents[node.level - 1],)
                    if 0 < node.level <= len(path.parents)
                    else (path.parent, root)
                )
            else:
                continue
            for base in bases:
                for name in names:
                    if name:
                        target = base.joinpath(*name.split("."))
                        pending.extend((target.with_suffix(".py"), target / "__init__.py"))
    return sources


def _implementation_identity(
    module: ModuleType,
    source: str,
    owner_root: Path,
    evaluation_file: str | None,
    local_names: set[str] | None = None,
) -> str:
    """Hash the trusted entry point and locally imported implementations without absolute paths.

    Returns:
        A relocation-independent implementation fingerprint.
    """
    digest = hashlib.sha256(source.encode())
    prefix = module.__name__ + "_project."
    modules = [module]
    for name, dependency in tuple(sys.modules.items()):
        if dependency is not None and (name.startswith(prefix) or name in (local_names or ())):
            modules.append(dependency)
    paths: set[Path] = set()
    seen: set[str] = set()
    for dependency in modules:
        if dependency.__name__ in seen:
            continue
        seen.add(dependency.__name__)
        filename = getattr(dependency, "__file__", None)
        if filename is not None:
            path = Path(filename).resolve()
            if path.is_relative_to(owner_root) and path.suffix == ".py" and path.is_file():
                paths.add(path)
        for value in vars(dependency).values():
            imported = (
                value
                if isinstance(value, ModuleType)
                else sys.modules.get(getattr(value, "__module__", ""))
            )
            if imported is None:
                continue
            filename = getattr(imported, "__file__", None)
            if filename is not None:
                path = Path(filename).resolve()
                if path.is_relative_to(owner_root) and path.suffix == ".py" and path.is_file():
                    paths.add(path)
                    if imported.__name__ not in seen:
                        modules.append(imported)
    if evaluation_file is not None:
        paths.update(_handoff_sources(Path(evaluation_file), owner_root))
    for path in sorted(paths):
        digest.update(path.relative_to(owner_root).as_posix().encode() + b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def scenario_factory_identity(factory: Callable[..., object]) -> str | None:
    """Fingerprint an importable factory and its local implementation dependencies.

    Returns:
        The implementation digest, or None without a Python source module.
    """
    module = inspect.getmodule(factory)
    filename = getattr(module, "__file__", None)
    if module is None or not filename:
        return None
    package = sys.modules.get(module.__name__.partition(".")[0], module)
    path = Path(filename).resolve()
    root = Path(getattr(package, "__file__", None) or path).resolve().parent
    return _implementation_identity(module, path.read_text(encoding="utf-8"), root, None)


def _export(module: ModuleType, constant: str, function: str) -> Any:
    value = getattr(module, constant, None)
    if value is None:
        value = getattr(module, function, None)
    return value() if callable(value) else value


def _tags(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    return [str(tag) for tag in list(value or [])]


def _search_space(value: Any, path: Path) -> dict[str, dict[str, Any]] | None:
    """Validate Python scenario-file SEARCH_SPACE.

    Scalar dotted-path entries stay plain dictionaries and remain YAML-exportable.
    Conditional ``when`` branches and ``derived`` entries are Python-only.

    Returns:
        Validated search space dict, or ``None`` if *value* is ``None``.

    Raises:
        TypeError: If *value* is not a dict or an entry has an invalid type.
        ValueError: If a search space key is empty or entry type is unknown.
    """
    if value is None:
        return None
    if not isinstance(value, dict):
        raise TypeError(f"Search space in {path} must be a dict, got {type(value).__name__}")
    for key, spec in value.items():
        if not isinstance(key, str) or not key:
            raise ValueError(f"Search space keys in {path} must be non-empty strings")
        _validate_search_space_entry(key, spec, path)
    return {str(key): dict(spec) for key, spec in value.items()}


def _validate_search_space_entry(key: str, spec: Any, path: Path) -> None:
    if not isinstance(spec, dict):
        raise TypeError(f"Search space entry for {key!r} must be a dict")

    if "derived" in spec:
        rule = spec["derived"]
        if not isinstance(rule, str) and not callable(rule):
            raise TypeError(f"Search space derived entry for {key!r} must be a string or callable")
        return

    suggest_type = spec.get("type")
    if suggest_type is None and "choices" in spec:
        suggest_type = "categorical"
    if suggest_type not in {"float", "int", "categorical"}:
        raise ValueError(
            f"Search space entry for {key!r} must have type 'float', 'int', or 'categorical'"
        )

    if "when" in spec:
        when = spec["when"]
        if not isinstance(when, dict):
            raise TypeError(f"Search space 'when' for {key!r} must be a dict")
        for choice, subspace in when.items():
            if not isinstance(subspace, dict):
                raise TypeError(f"Search space 'when' branch {key!r}={choice!r} must be a dict")
            for child_key, child_spec in subspace.items():
                if not isinstance(child_key, str) or not child_key:
                    raise ValueError(f"Search space keys in {path} must be non-empty strings")
                _validate_search_space_entry(child_key, child_spec, path)


def _build_factory(value: Any, path: Path) -> Callable[..., ScenarioSpec] | None:
    if value is None:
        return None
    if not callable(value):
        raise TypeError(f"build in {path} must be callable")

    def checked_build(**params: Any) -> ScenarioSpec:
        scenario = value(**params)
        if not isinstance(scenario, ScenarioSpec):
            raise ValueError(
                f"build() in {path} must return ScenarioSpec, got {type(scenario).__name__}"
            )
        return scenario

    return checked_build


def _tuning_spec(value: Any, path: Path) -> TuningSpec | None:
    if value is None:
        return None
    if isinstance(value, TuningSpec):
        return value
    if isinstance(value, dict):
        return TuningSpec.model_validate(value)
    raise TypeError(f"Tuning spec in {path} must be TuningSpec or dict, got {type(value).__name__}")


def _bind_parameters(
    factory: Callable[..., ScenarioSpec], parameters: Mapping[str, Any] | Sequence[str]
) -> tuple[dict[str, Any], dict[str, Any]]:
    signature = inspect.signature(factory)
    hints = get_type_hints(factory, include_extras=True)
    arguments: dict[str, Any] = {}
    recorded: dict[str, Any] = {}
    typed = isinstance(parameters, Mapping)
    if isinstance(parameters, Mapping):
        inputs = list(parameters.items())
    else:
        inputs = []
        for argument in parameters:
            name, separator, raw = argument.partition("=")
            if not separator or not name:
                raise ValueError("Expected --param NAME=VALUE")
            inputs.append((name, raw))
    for name, raw in inputs:
        if name == "fetch_missing":
            raise ValueError("Use --fetch-missing to request an approved resource download")
        parameter = signature.parameters.get(name)
        if parameter is None or parameter.kind not in (
            inspect.Parameter.KEYWORD_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        ):
            raise ValueError(f"Unknown scenario parameter {name!r}")
        if name in arguments:
            raise ValueError(f"Duplicate scenario parameter {name!r}")
        if name not in hints:
            raise ValueError(f"Scenario parameter {name!r} needs a type annotation")
        adapter = TypeAdapter(hints[name])
        try:
            if typed:
                try:
                    value = adapter.validate_python(raw, strict=True)
                except ValidationError:
                    value = adapter.validate_json(json.dumps(raw, allow_nan=False), strict=True)
            else:
                try:
                    # Preserve numeric-looking strings, but accept structured CLI values.
                    value = adapter.validate_python(raw)
                except ValidationError:
                    value = adapter.validate_python(json.loads(raw))
        except (ValueError, TypeError):
            raise ValueError(
                f"Invalid value for scenario parameter {name!r} (expected {hints[name]})"
            ) from None
        arguments[name] = value
        recorded[name] = adapter.dump_python(value, mode="json")
    return arguments, recorded


def bind_scenario(
    factory: Callable[..., ScenarioSpec],
    *,
    parameters: Mapping[str, Any] | Sequence[str] = (),
    fetch_missing: bool = False,
    input_root: str | Path | None = None,
    validate=None,
) -> ScenarioSpec:
    """Build a trusted scenario with typed parameters or existing CLI arguments.

    With a trusted input root, explicitly supplied top-level Path arguments must
    select existing inputs under that root, without a working-directory fallback.
    Their recorded values remain relative. Omitted arguments use the provider's
    defaults unchanged, and the root does not restrict I/O inside the factory.
    A factory returning anything other than a scenario raises TypeError.

    Returns:
        The scenario with effective supplied parameters recorded.

    Raises:
        ValueError: If a supplied Path parameter is outside its input root or does not exist.
    """
    arguments, recorded = _bind_parameters(factory, parameters) if parameters else ({}, {})
    signature = inspect.signature(factory)
    legacy_acquisition = fetch_missing and "fetch_missing" in signature.parameters
    if validate is None and legacy_acquisition:
        arguments["fetch_missing"] = True
    signature.bind(**arguments)
    if input_root is not None:
        try:
            root = Path(input_root).resolve(strict=True)
            if not root.is_dir():
                raise ValueError
        except (OSError, RuntimeError, TypeError, ValueError):
            raise ValueError("Scenario input root must be an existing directory") from None
        for name, value in arguments.items():
            if not isinstance(value, Path):
                continue
            if value.anchor or ".." in value.parts:
                raise ValueError(
                    f"Scenario Path parameter {name!r} must be relative without traversal"
                )
            try:
                path = (root / value).resolve(strict=True)
                if not path.is_relative_to(root) or not (path.is_file() or path.is_dir()):
                    raise ValueError
            except (OSError, RuntimeError, ValueError):
                raise ValueError(
                    f"Scenario Path parameter {name!r} must select an existing input "
                    "within its root"
                ) from None
            arguments[name] = path

    def declare():
        scenario = factory(**arguments)
        if not isinstance(scenario, ScenarioSpec):
            raise TypeError(f"scenario() must return ScenarioSpec, got {type(scenario).__name__}")
        if recorded:
            scenario.scenario_parameters = recorded
        if validate is not None:
            validate(scenario)
        return scenario

    scenario = declare()
    if validate is not None and legacy_acquisition and scenario._input_preparation is None:
        arguments["fetch_missing"] = True
        scenario = declare()
    scenario.prepare_inputs(fetch_missing=fetch_missing)
    return scenario


def load_scenario_file(
    path: str | Path,
    *,
    parameters: Mapping[str, Any] | Sequence[str] = (),
    fetch_missing: bool = False,
    project_root: str | Path | None = None,
    validate=None,
) -> LoadedScenarioFile:
    """Load a trusted Python file exposing ``scenario() -> ScenarioSpec``.

    Returns:
        Loaded scenario file with metadata, search space, and tuning spec.

    Raises:
        FileNotFoundError: If *path* does not exist.
        ValueError: If the file is not a ``.py`` file or lacks a callable ``scenario()``.
    """
    module_path = Path(path).expanduser()
    if project_root is None:
        module_path = module_path.resolve()
        root = project_root_for(module_path)
        if not module_path.is_relative_to(root):
            root = module_path.parent
    else:
        root = Path(project_root).expanduser().resolve(strict=True)
        module_path = (root / module_path).resolve()
        if not module_path.is_relative_to(root):
            raise ValueError("Scenario file is outside the trusted project")
    if not module_path.exists():
        raise FileNotFoundError(f"Python file not found: {module_path}")
    if module_path.suffix != ".py":
        raise ValueError(f"Expected a .py file: {module_path}")

    source = module_path.read_text(encoding="utf-8")
    with _project_imports(root, module_path.parent) as local_modules:
        module = _load_python_module(module_path, source, root)
        scenario_fn = getattr(module, "scenario", None)
        if not callable(scenario_fn):
            raise ValueError(f"Scenario file must define callable scenario(): {module_path}")

        scenario = bind_scenario(
            scenario_fn, parameters=parameters, fetch_missing=fetch_missing, validate=validate
        )
        if scenario.policy_handoff is not None:
            handoff = scenario.policy_handoff
            handoff.evaluation_file = str((module_path.parent / handoff.evaluation_file).resolve())

        return LoadedScenarioFile(
            path=module_path,
            scenario=scenario,
            source=source,
            implementation_sha256=_implementation_identity(
                module,
                source,
                root,
                scenario.policy_handoff.evaluation_file if scenario.policy_handoff else None,
                local_modules(),
            ),
            hypothesis=getattr(module, "HYPOTHESIS", None),
            parent=getattr(module, "PARENT", None),
            tags=_tags(getattr(module, "TAGS", [])),
            search_space=_search_space(
                _export(module, "SEARCH_SPACE", "search_space"), module_path
            ),
            tuning_spec=_tuning_spec(_export(module, "TUNING_SPEC", "tuning_spec"), module_path),
            build_factory=_build_factory(getattr(module, "build", None), module_path),
        )
