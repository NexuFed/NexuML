import io
import tarfile
from hashlib import sha256

import pytest

from nexuml.data import acquisition


class Response(io.BytesIO):
    url = "https://example.test/data"
    headers = {}


def test_source_repeat_and_changed_expected_digest(monkeypatch, tmp_path):
    payload = b"example source"
    calls = []

    def download(url, timeout):
        calls.append(url)
        return Response(payload)

    monkeypatch.setattr(acquisition, "urlopen", download)
    spec = dict(
        url=Response.url,
        revision="v1",
        destination=tmp_path / "v1",
        filename="source.txt",
        max_bytes=1024,
        sha256=sha256(payload).hexdigest(),
    )
    assert acquisition.acquire(**spec) == acquisition.acquire(**spec)
    assert calls == [Response.url]
    with pytest.raises(ValueError, match="existing source"):
        acquisition.acquire(**{**spec, "sha256": "0" * 64})
    assert (spec["destination"] / "source.txt").read_bytes() == payload


def test_archive_rejects_path_traversal_without_publication(monkeypatch, tmp_path):
    payload = io.BytesIO()
    with tarfile.open(fileobj=payload, mode="w:gz") as archive:
        info = tarfile.TarInfo("repository/data/../../escape")
        info.size = 4
        archive.addfile(info, io.BytesIO(b"data"))
    monkeypatch.setattr(acquisition, "urlopen", lambda *_, **__: Response(payload.getvalue()))
    with pytest.raises(ValueError, match="unsafe archive member"):
        acquisition.acquire(
            url=Response.url,
            revision="v1",
            destination=tmp_path / "v1",
            filename="source.tar.gz",
            max_bytes=1024,
            extract_prefix="data",
            max_expanded_bytes=1024,
        )
    assert list(tmp_path.iterdir()) == []
