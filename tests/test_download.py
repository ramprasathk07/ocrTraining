import hashlib
import io
import json
import urllib.error
import urllib.request
import zipfile

import pytest

from dataEngine.download import download


def _archive(path, member: str, text: str) -> str:
    with zipfile.ZipFile(path, "w") as z:
        z.writestr(member, text)
    return path.resolve().as_uri()


def _entry(dest, url: str, **archive) -> dict:
    return {
        "name": "x",
        "dest": str(dest),
        "licence": "CC BY 4.0",
        "archives": [{"url": url, **archive}],
    }


def test_download_unpacks_records_provenance_and_skips_on_rerun(repo_tmp):
    url = _archive(repo_tmp / "train.zip", "train/train_gt.txt", "images/a.png\tक")
    dest = repo_tmp / "dest"

    assert download(_entry(dest, url))

    assert (dest / "train" / "train_gt.txt").read_text(encoding="utf-8") == "images/a.png\tक"
    assert not (dest / "train.zip").exists()
    (record,) = json.loads((dest / "provenance.json").read_text(encoding="utf-8"))
    assert record["url"] == url and len(record["sha256"]) == 64 and record["licence"] == "CC BY 4.0"
    (repo_tmp / "train.zip").unlink()  # listed in provenance.json: a rerun must not fetch it
    assert download(_entry(dest, url))


def test_download_keeps_a_file_that_is_not_an_archive(repo_tmp):
    source = repo_tmp / "train.parquet"
    source.write_bytes(b"PAR1 not an archive")
    dest = repo_tmp / "dest"

    assert download(_entry(dest, source.resolve().as_uri()))

    assert (dest / "train.parquet").read_bytes() == b"PAR1 not an archive"


def test_download_refuses_a_wrong_sha256(repo_tmp):
    url = _archive(repo_tmp / "val.zip", "val/val_gt.txt", "x")
    dest = repo_tmp / "dest"

    with pytest.raises(SystemExit, match="SHA-256"):
        download(_entry(dest, url, sha256="0" * 64))
    assert list(dest.iterdir()) == []  # nothing unpacked, nothing recorded


def _response(payload, length, status=200, **headers):
    response = io.BytesIO(payload)
    response.status = status
    response.headers = {"Content-Length": str(length), **headers}
    return response


def test_download_refuses_a_truncated_stream(repo_tmp, monkeypatch):
    monkeypatch.setattr("dataEngine.download.ATTEMPTS", 1)
    response = _response(b"PK only 29 bytes of 100......", 100)
    monkeypatch.setattr(urllib.request, "urlopen", lambda url, timeout: response)
    dest = repo_tmp / "dest"

    with pytest.raises(SystemExit, match="got 29 of 100 bytes"):
        download(_entry(dest, "https://example.org/train.zip"))
    assert (dest / "train.zip.part").stat().st_size == 29
    assert not (dest / "provenance.json").exists()
    assert not (dest / "train.zip").exists()


@pytest.mark.parametrize("resume", [True, False])
def test_retry_range_or_full_response(tmp_path, monkeypatch, resume):
    requests = []

    def serve(req, timeout):
        requests.append(req)
        if len(requests) == 1:
            return _response(b"abc", 6, ETag='"id"')
        assert req.get_header("Range") == "bytes=3-"
        assert req.get_header("If-range") == '"id"'
        if resume:
            return _response(b"def", 3, 206, **{"Content-Range": "bytes 3-5/6"})
        return _response(b"abcdef", 6)

    monkeypatch.setattr(urllib.request, "urlopen", serve)
    monkeypatch.setattr("dataEngine.download.time.sleep", lambda _: None)
    assert download(
        _entry(
            tmp_path,
            "https://example.org/test.parquet",
            sha256=hashlib.sha256(b"abcdef").hexdigest(),
        )
    )
    assert (tmp_path / "test.parquet").read_bytes() == b"abcdef"
    assert len(requests) == 2
    assert not list(tmp_path.glob("*.part*"))


def test_resume_after_restart_rejects_wrong_range(tmp_path, monkeypatch):
    (tmp_path / "test.parquet.part").write_bytes(b"abc")
    responses = iter(
        [
            _response(b"cdef", 4, 206, **{"Content-Range": "bytes 2-5/6"}),
            _response(b"def", 3, 206, **{"Content-Range": "bytes 3-5/6"}),
        ]
    )

    def serve(req, timeout):
        assert req.get_header("Range") == "bytes=3-"
        return next(responses)

    monkeypatch.setattr(urllib.request, "urlopen", serve)
    monkeypatch.setattr("dataEngine.download.time.sleep", lambda _: None)
    assert download(
        _entry(
            tmp_path,
            "https://example.org/test.parquet",
            sha256=hashlib.sha256(b"abcdef").hexdigest(),
        )
    )
    assert (tmp_path / "test.parquet").read_bytes() == b"abcdef"


def test_stale_range_restarts(tmp_path, monkeypatch):
    (tmp_path / "test.parquet.part").write_bytes(b"stale")

    def serve(req, timeout):
        if req.has_header("Range"):
            raise urllib.error.HTTPError(req.full_url, 416, "Out of range", {}, None)
        return _response(b"abc", 3)

    monkeypatch.setattr(urllib.request, "urlopen", serve)
    monkeypatch.setattr("dataEngine.download.time.sleep", lambda _: None)
    assert download(
        _entry(
            tmp_path, "https://example.org/test.parquet", sha256=hashlib.sha256(b"abc").hexdigest()
        )
    )
    assert (tmp_path / "test.parquet").read_bytes() == b"abc"


def test_manual_download_is_ready_only_once_files_are_there(repo_tmp):
    dest = repo_tmp / "iam"
    entry = {"name": "iam", "dest": str(dest), "licence": "research", "manual": "register first"}

    assert not download(entry)
    dest.mkdir()
    (dest / "lines.txt").write_text("x", encoding="utf-8")
    assert download(entry)
