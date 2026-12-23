"""Stream a versioned source into a mounted volume and publish it after verification."""

import argparse
import json
import os
import shutil
import tarfile
import zipfile
from hashlib import file_digest
from pathlib import Path, PurePosixPath
from urllib.parse import urlsplit
from urllib.request import urlopen


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _extract(archive: Path, destination: Path, prefix: str, max_bytes: int) -> int:
    compressed_tar = archive.name.endswith(".tar.gz")
    open_archive = tarfile.open if compressed_tar else zipfile.ZipFile
    files = 0
    total = 0
    with open_archive(archive) as source:
        members = source if compressed_tar else source.infolist()
        for member in members:
            path = PurePosixPath(member.name if compressed_tar else member.filename)
            if path.is_absolute() or ".." in path.parts:
                raise ValueError(f"unsafe archive member: {path}")
            if path.parts[:1] == (prefix,):
                relative = path
            elif path.parts[1:2] == (prefix,):
                relative = PurePosixPath(*path.parts[1:])
            else:
                continue
            if member.isdir() if compressed_tar else member.is_dir():
                continue
            if compressed_tar and not member.isfile():
                raise ValueError(f"non-regular archive member: {path}")
            if not compressed_tar and member.external_attr >> 28 not in {0, 8}:
                raise ValueError(f"non-regular archive member: {path}")
            size = member.size if compressed_tar else member.file_size
            total += size
            files += 1
            if total > max_bytes or files > 100_000:
                raise ValueError("archive exceeds the configured extraction limit")
            output = destination / str(relative)
            output.parent.mkdir(parents=True, exist_ok=True)
            entry = source.extractfile(member) if compressed_tar else source.open(member)
            with entry, output.open("xb") as stream:
                shutil.copyfileobj(entry, stream, length=1024 * 1024)
            if output.stat().st_size != size:
                raise OSError(f"incomplete extraction: {path}")
    if not files:
        raise ValueError(f"archive contains no files under {prefix!r}")
    return files


def acquire(
    *,
    url: str,
    revision: str,
    destination: Path,
    filename: str,
    max_bytes: int,
    sha256: str | None = None,
    extract_prefix: str | None = None,
    max_expanded_bytes: int = 0,
) -> dict:
    """Keep the original payload and selected files; publish the receipt last."""
    parsed = urlsplit(url)
    if parsed.scheme != "https" or parsed.query or parsed.fragment or parsed.username:
        raise ValueError("supply a public HTTPS source URL without credentials or query parameters")
    if not revision or filename in {"", ".", "..", "source.json", "extracted"}:
        raise ValueError("supply a revision and a distinct archive filename")
    if Path(filename).name != filename or max_bytes <= 0:
        raise ValueError("supply a simple filename and positive download limit")
    if extract_prefix and (
        Path(extract_prefix).name != extract_prefix
        or extract_prefix in {".", ".."}
        or not filename.endswith((".tar.gz", ".zip"))
        or max_expanded_bytes <= 0
    ):
        raise ValueError("extraction requires a top-level prefix and a bounded tar.gz or zip")
    identity = {
        "url": url,
        "revision": revision,
        "filename": filename,
        "extract_prefix": extract_prefix,
    }

    def readback() -> dict:
        marker = destination / "source.json"
        if not marker.is_file():
            raise ValueError(f"source version has no completion receipt: {destination}")
        receipt = json.loads(marker.read_text())
        payload = destination / filename
        if (
            any(receipt.get(key) != value for key, value in identity.items())
            or payload.stat().st_size != receipt["bytes"]
            or _sha256(payload) != receipt["sha256"]
            or (sha256 is not None and receipt["sha256"] != sha256)
            or (extract_prefix and not (destination / "extracted" / extract_prefix).is_dir())
        ):
            raise ValueError(
                f"existing source does not match the requested identity: {destination}"
            )
        return receipt

    if destination.exists():
        return readback()
    if shutil.disk_usage(destination.parent).free < max_bytes + max_expanded_bytes:
        raise OSError(f"not enough capacity under {destination.parent}")
    lock = destination.with_name(destination.name + ".acquiring")
    lock.mkdir()
    try:
        if destination.exists():
            return readback()
        destination.mkdir()
        try:
            payload = destination / filename
            with urlopen(url, timeout=60) as response, payload.open("xb") as output:
                if urlsplit(response.url).scheme != "https":
                    raise ValueError("source redirected away from HTTPS")
                length = response.headers.get("Content-Length")
                count = 0
                while chunk := response.read(1024 * 1024):
                    count += len(chunk)
                    if count > max_bytes:
                        raise ValueError(f"download exceeds the configured limit: {url}")
                    output.write(chunk)
                output.flush()
                os.fsync(output.fileno())
            if not count or (length is not None and count != int(length)):
                raise OSError(f"incomplete download: {url}")
            digest = _sha256(payload)
            if sha256 is not None and digest != sha256:
                raise ValueError(f"SHA-256 mismatch for {url}: {digest}")
            extracted = (
                _extract(payload, destination / "extracted", extract_prefix, max_expanded_bytes)
                if extract_prefix
                else 0
            )
            receipt = {**identity, "bytes": count, "sha256": digest, "extracted_files": extracted}
            temporary = destination / ".source.json"
            with temporary.open("x") as marker:
                marker.write(json.dumps(receipt, indent=2) + "\n")
                marker.flush()
                os.fsync(marker.fileno())
            temporary.rename(destination / "source.json")
        except Exception:
            shutil.rmtree(destination)
            raise
        return receipt
    finally:
        lock.rmdir()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--filename", required=True)
    parser.add_argument("--max-bytes", type=int, required=True)
    parser.add_argument("--sha256")
    parser.add_argument("--extract-prefix")
    parser.add_argument("--max-expanded-bytes", type=int, default=0)
    args = parser.parse_args()
    print(json.dumps(acquire(**vars(args)), sort_keys=True))


if __name__ == "__main__":
    main()
