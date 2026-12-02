"""Official dataset files → their `dest` folder: fetch, check SHA-256, unpack, record provenance.

Each `[[downloads]]` block in configs/data/training_data.toml is one dataset:
    name, dest, licence, and either `archives` (list of {url, sha256?}) or `manual` (instructions
    for sets behind a registration or a host we cannot script).
Archives (zip, tar, ...) are unpacked and deleted; other files (e.g. Parquet) are kept as they are.
dest/provenance.json lists every file with its URL, SHA-256, size and date (plan rule: record them
at download). A file already listed there is skipped, so a rerun is safe.
A configured sha256 must match; without one, the measured value is recorded for the config.
"""

import hashlib
import json
import logging
import shutil
import urllib.request
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlparse

log = logging.getLogger("dataEngine.download")

CHUNK = 1 << 20
LOG_EVERY = 256 * CHUNK


def _fetch(url: str, path: Path) -> tuple[str, int]:
    """Stream `url` to `path`; returns (sha256, bytes)."""
    digest, size, next_log = hashlib.sha256(), 0, LOG_EVERY
    with urllib.request.urlopen(url, timeout=120) as response, path.open("wb") as out:
        total = int(response.headers.get("Content-Length") or 0)
        while chunk := response.read(CHUNK):
            out.write(chunk)
            digest.update(chunk)
            size += len(chunk)
            if size >= next_log:
                log.info("  %s: %d / %d MB", path.name, size >> 20, total >> 20)
                next_log += LOG_EVERY
    if total and size != total:  # a dropped connection ends the stream early without an error
        path.unlink()
        raise SystemExit(f"{url}: got {size} of {total} bytes; run the download again")
    return digest.hexdigest(), size


def _is_archive(path: Path) -> bool:
    return any(
        path.name.endswith(ext) for _, exts, _ in shutil.get_unpack_formats() for ext in exts
    )


def download(entry: dict) -> bool:
    """Fetch and unpack one dataset. False when it needs a manual step that is not done yet."""
    dest = Path(entry["dest"])
    if "manual" in entry:
        ready = dest.is_dir() and any(dest.iterdir())
        if not ready:
            log.warning(
                "%s needs a manual download (%s):\n  %s", entry["name"], dest, entry["manual"]
            )
        return ready

    provenance_path = dest / "provenance.json"
    provenance = json.loads(provenance_path.read_text("utf-8")) if provenance_path.is_file() else []
    done = {p["url"] for p in provenance}
    dest.mkdir(parents=True, exist_ok=True)
    for archive in entry["archives"]:
        url = archive["url"]
        if url in done:
            log.info("%s: already have %s", entry["name"], url)
            continue
        path = dest / Path(urlparse(url).path).name
        log.info("%s: downloading %s", entry["name"], url)
        sha256, size = _fetch(url, path)
        if archive.get("sha256", sha256) != sha256:
            path.unlink()
            raise SystemExit(f"{url}: SHA-256 {sha256} != configured {archive['sha256']}")
        if _is_archive(path):
            shutil.unpack_archive(path, dest)
            path.unlink()  # unpacked; the archive itself is not needed again
        provenance.append(
            {
                "url": url,
                "sha256": sha256,
                "bytes": size,
                "licence": entry["licence"],
                "downloaded_at": datetime.now(UTC).isoformat(),
            }
        )
        provenance_path.write_text(json.dumps(provenance, indent=2), encoding="utf-8")
        log.info("%s: got %s (sha256 %s)", entry["name"], path.name, sha256)
    return True
