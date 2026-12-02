import json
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


def test_download_refuses_a_truncated_stream(repo_tmp, monkeypatch):
    import io
    import urllib.request

    response = io.BytesIO(b"PK only 29 bytes of 100......")
    response.headers = {"Content-Length": "100"}
    monkeypatch.setattr(urllib.request, "urlopen", lambda url, timeout: response)
    dest = repo_tmp / "dest"

    with pytest.raises(SystemExit, match="got 29 of 100 bytes"):
        download(_entry(dest, "https://example.org/train.zip"))
    assert list(dest.iterdir()) == []  # the partial file is gone, nothing recorded


def test_manual_download_is_ready_only_once_files_are_there(repo_tmp):
    dest = repo_tmp / "iam"
    entry = {"name": "iam", "dest": str(dest), "licence": "research", "manual": "register first"}

    assert not download(entry)
    dest.mkdir()
    (dest / "lines.txt").write_text("x", encoding="utf-8")
    assert download(entry)
