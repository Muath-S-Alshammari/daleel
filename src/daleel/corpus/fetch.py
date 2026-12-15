"""Download the official source documents into data/raw/ and record their provenance."""

import argparse
import hashlib
import json
import re
import ssl
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import truststore

from daleel import __version__

LAW_TITLE = "نظام العمل"
MIN_ARTICLE_BLOCKS = 240
MIN_PDF_BYTES = 500 * 1024
ARTICLE_BLOCK = re.compile(r'class="article_item[ "]')


class FetchError(Exception):
    pass


def check_boe_html(content: bytes) -> None:
    text = content.decode("utf-8", errors="replace")
    if LAW_TITLE not in text:
        raise FetchError(f"law title {LAW_TITLE!r} not found; possibly a bot-challenge page")
    blocks = len(ARTICLE_BLOCK.findall(text))
    if blocks < MIN_ARTICLE_BLOCKS:
        raise FetchError(f"only {blocks} article_item blocks, expected >= {MIN_ARTICLE_BLOCKS}")


def check_pdf(content: bytes) -> None:
    if not content.startswith(b"%PDF"):
        raise FetchError("not a PDF (missing %PDF header); possibly a bot-challenge page")
    if len(content) < MIN_PDF_BYTES:
        raise FetchError(f"PDF is {len(content)} bytes, expected >= {MIN_PDF_BYTES}")


@dataclass(frozen=True)
class Source:
    id: str
    title: str
    publisher: str
    url: str
    role: str
    filename: str
    check: Callable[[bytes], None] | None = None


SOURCES: tuple[Source, ...] = (
    Source(
        id="boe-labor-law",
        title="نظام العمل",
        publisher="هيئة الخبراء بمجلس الوزراء",
        url="https://laws.boe.gov.sa/BoeLaws/Laws/LawDetails/08381293-6388-48e2-8ad2-a9a700f2aa94/1",
        role="text",
        filename="boe_labor_law.html",
        check=check_boe_html,
    ),
    Source(
        id="hrsd-labor-law-consolidated",
        title="نظام العمل (نسخة محدثة)",
        publisher="وزارة الموارد البشرية والتنمية الاجتماعية",
        url="https://www.hrsd.gov.sa/sites/default/files/2025-11/labor-law.pdf",
        role="reference",
        filename="hrsd_labor_law.pdf",
        check=check_pdf,
    ),
)

DEFAULT_DATA_DIR = Path("data")
USER_AGENT = f"daleel/{__version__} (corpus fetcher; official-source research)"
TIMEOUT = httpx.Timeout(60.0, connect=15.0)
MAX_ATTEMPTS = 2
RETRY_DELAY_SECONDS = 2.0


def raw_dir(data_dir: Path) -> Path:
    return data_dir / "raw"


def manifest_path(data_dir: Path) -> Path:
    return data_dir / "sources.json"


def make_ssl_context() -> ssl.SSLContext:
    return truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)


def make_client(transport: httpx.BaseTransport | None = None) -> httpx.Client:
    return httpx.Client(
        verify=make_ssl_context(),
        headers={"User-Agent": USER_AGENT},
        timeout=TIMEOUT,
        follow_redirects=False,
        transport=transport,
    )


def utc_now() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def download(
    client: httpx.Client,
    url: str,
    attempts: int = MAX_ATTEMPTS,
    retry_delay: float = RETRY_DELAY_SECONDS,
) -> bytes:
    last_error = ""
    for attempt in range(1, attempts + 1):
        try:
            response = client.get(url)
        except httpx.TransportError as exc:
            last_error = f"{type(exc).__name__}: {exc}"
        else:
            if response.status_code == 200:
                return response.content
            last_error = f"HTTP {response.status_code}"
        if attempt < attempts:
            time.sleep(retry_delay)
    raise FetchError(f"{url}: failed after {attempts} attempts ({last_error})")


def manifest_entry(source: Source, content: bytes, retrieved_at: str) -> dict[str, Any]:
    return {
        "id": source.id,
        "title": source.title,
        "publisher": source.publisher,
        "url": source.url,
        "role": source.role,
        "retrieved_at": retrieved_at,
        "sha256": sha256_hex(content),
        "bytes": len(content),
    }


def fetch_all(
    client: httpx.Client,
    sources: Sequence[Source],
    target_dir: Path,
    now: Callable[[], str] = utc_now,
    retry_delay: float = RETRY_DELAY_SECONDS,
) -> list[dict[str, Any]]:
    downloaded = []
    for source in sources:
        content = download(client, source.url, retry_delay=retry_delay)
        if source.check is not None:
            try:
                source.check(content)
            except FetchError as exc:
                raise FetchError(f"{source.id}: content check failed: {exc}") from exc
        downloaded.append((source, content, now()))

    target_dir.mkdir(parents=True, exist_ok=True)
    entries = []
    for source, content, retrieved_at in downloaded:
        (target_dir / source.filename).write_bytes(content)
        entries.append(manifest_entry(source, content, retrieved_at))
    return entries


def write_manifest(entries: Sequence[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps({"sources": list(entries)}, ensure_ascii=False, indent=2) + "\n"
    path.write_text(text, encoding="utf-8", newline="\n")


def check_file(entry: dict[str, Any], file: Path) -> str | None:
    if not file.is_file():
        return f"{entry['id']}: file missing: {file}"
    content = file.read_bytes()
    if sha256_hex(content) != entry["sha256"] or len(content) != entry["bytes"]:
        return f"{entry['id']}: sha256 mismatch: {file}"
    return None


def load_manifest(path: Path) -> list[dict[str, Any]]:
    return json.loads(path.read_text(encoding="utf-8"))["sources"]


def verify(path: Path, target_dir: Path, sources: Sequence[Source] = SOURCES) -> list[str]:
    if not path.is_file():
        return [f"manifest not found: {path}"]
    entries = load_manifest(path)
    filenames = {source.id: source.filename for source in sources}

    problems = []
    recorded = {entry["id"] for entry in entries}
    problems += [f"{sid}: missing from manifest" for sid in filenames if sid not in recorded]
    for entry in entries:
        sid = entry["id"]
        if sid not in filenames:
            problems.append(f"{sid}: not a known source")
            continue
        problem = check_file(entry, target_dir / filenames[sid])
        if problem:
            problems.append(problem)
    return problems


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m daleel.corpus.fetch", description=__doc__)
    parser.add_argument(
        "--verify",
        action="store_true",
        help="check files in data/raw against data/sources.json instead of downloading",
    )
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    args = parser.parse_args(argv)

    if args.verify:
        problems = verify(manifest_path(args.data_dir), raw_dir(args.data_dir), SOURCES)
        for problem in problems:
            print(problem, file=sys.stderr)
        if problems:
            return 1
        print(f"ok: {len(SOURCES)} sources match {manifest_path(args.data_dir)}")
        return 0

    try:
        with make_client() as client:
            entries = fetch_all(client, SOURCES, raw_dir(args.data_dir))
    except FetchError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    write_manifest(entries, manifest_path(args.data_dir))
    for entry in entries:
        print(f"{entry['id']}: {entry['bytes']} bytes, sha256 {entry['sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
