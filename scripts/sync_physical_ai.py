"""Install the locked Physical AI group with the approved source builds."""

import argparse
import os
from pathlib import Path
import subprocess
import tomllib


ROOT = Path(__file__).resolve().parents[1]
SOURCE_BUILDS = {"idna-ssl", "docopt", "moviepy", "nflows", "imgui"}


def main() -> None:
    """Run one uv sync against the explicitly selected environment."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("environment", type=Path)
    parser.add_argument("--group", choices=("physical-ai", "isaac-image"), default="physical-ai")
    parser.add_argument("--python", default="3.12")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--dev", action="store_true", help="Include the project's test tools.")
    args = parser.parse_args()

    with (ROOT / "uv.lock").open("rb") as file:
        lock = tomllib.load(file)
    registry = {entry["name"] for entry in lock["package"] if "registry" in entry["source"]}
    command = ["uv", "sync", "--locked", "--python", args.python, "--group", args.group]
    if args.group == "isaac-image":
        command.extend(["--no-install-workspace", "--no-cache"])
    if args.dev:
        command.extend(["--extra", "dev"])
    for package in sorted(registry - SOURCE_BUILDS):
        command.extend(["--no-build-package", package])
    if args.dry_run:
        command.append("--dry-run")

    env = {**os.environ, "UV_PROJECT_ENVIRONMENT": str(args.environment.resolve())}
    env.pop("VIRTUAL_ENV", None)
    # Arena declares its public submodules with SSH URLs. Use HTTPS for this sync only.
    index = int(env.get("GIT_CONFIG_COUNT", "0"))
    env["GIT_CONFIG_COUNT"] = str(index + 1)
    env[f"GIT_CONFIG_KEY_{index}"] = "url.https://github.com/.insteadOf"
    env[f"GIT_CONFIG_VALUE_{index}"] = "git@github.com:"
    subprocess.run(command, cwd=ROOT, env=env, check=True)


if __name__ == "__main__":
    main()
