"""Source-level aggregate-extra coverage without installing optional packages."""

from pathlib import Path
import tomllib

from packaging.requirements import Requirement


def test_all_combines_classic_and_robotics():
    root = Path(__file__).resolve().parents[2]
    for manifest in (root / "pyproject.toml", root / "library/pyproject.toml"):
        project = tomllib.loads(manifest.read_text())["project"]
        (aggregate,) = map(Requirement, project["optional-dependencies"]["all"])
        assert aggregate.name == project["name"]
        assert aggregate.extras == {"classic", "robotics"}
