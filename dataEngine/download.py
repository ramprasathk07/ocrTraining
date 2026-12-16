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
import re
import shutil
import time
import urllib.error
import urllib.request
from datetime import UTC, datetime
from http.client import HTTPException
from pathlib import Path
from urllib.parse import urlparse

log = logging.getLogger("dataEngine.download")

CHUNK = 1 << 20
LOG_EVERY = 256 * CHUNK
ATTEMPTS = 8


def _transfer(url: str, part: Path, validator: Path, expected: str | None) -> int:
    """Append only an exact range. A full response replaces any old partial bytes."""
    offset = part.stat().st_size if part.exists() else 0
    tag = validator.read_text("utf8") if validator.exists() else ""
    request = urllib.request.Request(url)
    if offset and (expected or tag) and request.type in {"http", "https"}:
        request.add_header("Range", f"bytes={offset}-")
        if tag:
            request.add_header("If-Range", tag)
    if_range = request.has_header("Range")
    with urllib.request.urlopen(request, timeout=120) as response:
        length = int(response.headers.get("Content-Length") or 0)
        if getattr(response, "status", None) == 206:
            match = re.fullmatch(
                r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", "")
            )
            if not match or not if_range:
                raise ConnectionError("Unexpected partial response")
            start, end, total = map(int, match.groups())
            if (
                start != offset
                or not start <= end < total
                or (length and end - start + 1 != length)
            ):
                raise ConnectionError("Server returned an inconsistent byte range")
            log.info("Resuming %s at byte %d", part.name, offset)
        else:
            if offset:
                log.info("Restarting %s from byte zero", part.name)
            offset, total = 0, length
            tag = response.headers.get("ETag", "")
            if not tag or tag.startswith("W/"):
                tag = response.headers.get("Last-Modified", "")
        size = offset
        next_log = (size // LOG_EVERY + 1) * LOG_EVERY
        with part.open("ab" if offset else "wb") as out:
            if not offset:
                validator.write_text(tag, "utf8")
            while chunk := response.read(CHUNK):
                out.write(chunk)
                size += len(chunk)
                if size >= next_log:
                    log.info("  %s: %d / %d MB", part.name, size >> 20, total >> 20)
                    next_log += LOG_EVERY
    if total and size != total:
        raise ConnectionError(f"got {size} of {total} bytes")
    return size


def _fetch(url: str, path: Path, expected: str | None = None) -> tuple[str, int]:
    """Retry dropped streams and keep resumable data across process restarts."""
    part = path.with_name(path.name + ".part")
    validator = part.with_name(part.name + ".validator")
    for attempt in range(1, ATTEMPTS + 1):
        try:
            size = _transfer(url, part, validator, expected)
            break
        except (urllib.error.URLError, ConnectionError, TimeoutError, HTTPException) as exc:
            if isinstance(exc, urllib.error.HTTPError):
                exc.close()
                if exc.code == 416:
                    part.unlink(missing_ok=True)
                    validator.unlink(missing_ok=True)
                elif exc.code not in (408, 429) and exc.code < 500:
                    raise
            if attempt == ATTEMPTS:
                raise SystemExit(f"{url}: {exc} after {attempt} attempts. Rerun to retry.") from exc
            delay = min(2**attempt, 60)
            log.warning(
                "%s: %s (attempt %d/%d), retrying in %ds", path.name, exc, attempt, ATTEMPTS, delay
            )
            time.sleep(delay)
    with part.open("rb") as stream:
        sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
    validator.unlink(missing_ok=True)
    if expected and expected != sha256:
        part.unlink()
        raise SystemExit(f"{url}: SHA-256 {sha256} != configured {expected}")
    part.replace(path)
    return sha256, size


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
        sha256, size = _fetch(url, path, archive.get("sha256"))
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
