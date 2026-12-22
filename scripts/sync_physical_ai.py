"""Install the locked Physical AI group with the approved source builds."""

import argparse
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import tomllib


ROOT = Path(__file__).resolve().parents[1]
SOURCE_BUILDS = {"idna-ssl", "docopt", "moviepy", "nflows", "imgui"}


def main() -> None:
    """Run one uv sync against the explicitly selected environment."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("environment", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--dev", action="store_true", help="Include the project's test tools.")
    args = parser.parse_args()

    with (ROOT / "uv.lock").open("rb") as file:
        lock = tomllib.load(file)
    registry = {entry["name"] for entry in lock["package"] if "registry" in entry["source"]}
    command = ["uv", "sync", "--locked", "--python", "3.12", "--group", "physical-ai"]
    if args.dev:
        command.extend(["--extra", "dev"])
    for package in sorted(registry - SOURCE_BUILDS):
        command.extend(["--no-build-package", package])
    if args.dry_run:
        command.append("--dry-run")

    env = {**os.environ, "UV_PROJECT_ENVIRONMENT": str(args.environment.resolve())}
    env.pop("VIRTUAL_ENV", None)
    # Recursive AutoData → Arena clones on Ray lost the command-scope URL rewrite.
    with TemporaryDirectory() as directory:
        config = Path(directory) / "gitconfig"
        xdg = Path(env.get("XDG_CONFIG_HOME") or Path.home() / ".config")
        inherited = [xdg / "git/config", Path.home() / ".gitconfig"]
        if "GIT_CONFIG_GLOBAL" in env:
            inherited = [Path(env["GIT_CONFIG_GLOBAL"]).absolute()]
        for path in inherited:
            if path.is_file():
                subprocess.run(
                    ["git", "config", "--file", config, "--add", "include.path", path], check=True
                )
        with config.open("a") as stream:
            stream.write('[url "https://github.com/"]\n\tinsteadOf = git@github.com:\n')
        env["GIT_CONFIG_GLOBAL"] = str(config)
        subprocess.run(command, cwd=ROOT, env=env, check=True)


if __name__ == "__main__":
    main()
