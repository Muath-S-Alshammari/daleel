import hashlib
import json
import ssl
from pathlib import Path

import httpx
import pytest
import truststore

from daleel.corpus import fetch
from daleel.corpus.fetch import FetchError, Source

FIXED_TIME = "2026-01-01T00:00:00Z"

TEXT = Source(
    id="law-text",
    title="نظام العمل",
    publisher="جهة",
    url="https://example.test/law",
    role="text",
    filename="law.html",
)
REFERENCE = Source(
    id="law-reference",
    title="نظام العمل (نسخة محدثة)",
    publisher="جهة",
    url="https://example.test/law.pdf",
    role="reference",
    filename="law.pdf",
)
TEST_SOURCES = (TEXT, REFERENCE)
BODIES = {TEXT.url: "<html>المادة الأولى</html>".encode(), REFERENCE.url: b"%PDF-1.7 test"}


def client_for(handler) -> httpx.Client:
    return fetch.make_client(transport=httpx.MockTransport(handler))


def serve_bodies(request: httpx.Request) -> httpx.Response:
    return httpx.Response(200, content=BODIES[str(request.url)])


def fetch_into(tmp_path: Path) -> list[dict]:
    with client_for(serve_bodies) as client:
        entries = fetch.fetch_all(
            client, TEST_SOURCES, fetch.raw_dir(tmp_path), now=lambda: FIXED_TIME
        )
    fetch.write_manifest(entries, fetch.manifest_path(tmp_path))
    return entries


def test_ssl_context_uses_os_trust_store_and_verifies() -> None:
    ctx = fetch.make_ssl_context()
    assert isinstance(ctx, truststore.SSLContext)
    assert ctx.verify_mode == ssl.CERT_REQUIRED
    assert ctx.check_hostname


def test_fetch_writes_files_and_manifest(tmp_path: Path) -> None:
    fetch_into(tmp_path)

    for source in TEST_SOURCES:
        assert (tmp_path / "raw" / source.filename).read_bytes() == BODIES[source.url]

    manifest = json.loads((tmp_path / "sources.json").read_text(encoding="utf-8"))
    assert [entry["id"] for entry in manifest["sources"]] == ["law-text", "law-reference"]
    text_entry = manifest["sources"][0]
    assert text_entry == {
        "id": "law-text",
        "title": "نظام العمل",
        "publisher": "جهة",
        "url": "https://example.test/law",
        "role": "text",
        "retrieved_at": FIXED_TIME,
        "sha256": hashlib.sha256(BODIES[TEXT.url]).hexdigest(),
        "bytes": len(BODIES[TEXT.url]),
    }
    assert manifest["sources"][1]["role"] == "reference"


def test_manifest_keeps_arabic_readable(tmp_path: Path) -> None:
    fetch_into(tmp_path)
    assert "نظام العمل" in (tmp_path / "sources.json").read_text(encoding="utf-8")


def test_requests_send_user_agent(tmp_path: Path) -> None:
    agents = []

    def handler(request: httpx.Request) -> httpx.Response:
        agents.append(request.headers["User-Agent"])
        return serve_bodies(request)

    with client_for(handler) as client:
        fetch.fetch_all(client, TEST_SOURCES, tmp_path, retry_delay=0)
    assert agents == [fetch.USER_AGENT, fetch.USER_AGENT]


def test_download_retries_once_after_failure() -> None:
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        if len(calls) == 1:
            raise httpx.ConnectError("refused", request=request)
        return httpx.Response(200, content=b"ok")

    with client_for(handler) as client:
        assert fetch.download(client, TEXT.url, retry_delay=0) == b"ok"
    assert len(calls) == 2


@pytest.mark.parametrize("status", [301, 404, 503])
def test_download_fails_on_non_200_after_two_attempts(status: int) -> None:
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(status, headers={"Location": "https://example.test/elsewhere"})

    with client_for(handler) as client, pytest.raises(FetchError, match=f"HTTP {status}"):
        fetch.download(client, TEXT.url, retry_delay=0)
    assert len(calls) == 2


def test_failed_fetch_writes_nothing(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if str(request.url) == REFERENCE.url:
            return httpx.Response(404)
        return serve_bodies(request)

    target = tmp_path / "raw"
    with client_for(handler) as client, pytest.raises(FetchError):
        fetch.fetch_all(client, TEST_SOURCES, target, retry_delay=0)
    assert not target.exists()


def boe_page(
    title: str = "نظام العمل", blocks: int = 240, block_class: str = "article_item"
) -> bytes:
    body = f'<div class="{block_class} no_alternate">نص</div>' * blocks
    return f"<html><h1>{title}</h1>{body}</html>".encode()


def test_boe_check_accepts_law_page() -> None:
    fetch.check_boe_html(boe_page())


@pytest.mark.parametrize(
    ("page", "message"),
    [
        (boe_page(title="Request Rejected"), "law title"),
        (boe_page(blocks=239), "only 239 article_item blocks"),
        (boe_page(block_class="article_item_popup"), "only 0 article_item blocks"),
    ],
)
def test_boe_check_rejects_bad_page(page: bytes, message: str) -> None:
    with pytest.raises(FetchError, match=message):
        fetch.check_boe_html(page)


def test_pdf_check_accepts_pdf() -> None:
    fetch.check_pdf(b"%PDF-1.7" + b"\0" * fetch.MIN_PDF_BYTES)


@pytest.mark.parametrize(
    ("content", "message"),
    [
        (b"<html>challenge</html>" + b"\0" * fetch.MIN_PDF_BYTES, "missing %PDF header"),
        (b"%PDF-1.7" + b"\0" * 1000, "expected >= 512000"),
    ],
)
def test_pdf_check_rejects_bad_content(content: bytes, message: str) -> None:
    with pytest.raises(FetchError, match=message):
        fetch.check_pdf(content)


def test_failed_content_check_writes_nothing(tmp_path: Path) -> None:
    checked = Source("law-pdf", "t", "p", REFERENCE.url, "reference", "law.pdf", fetch.check_pdf)
    target = tmp_path / "raw"
    with client_for(serve_bodies) as client, pytest.raises(FetchError, match="law-pdf: content"):
        fetch.fetch_all(client, (TEXT, checked), target, retry_delay=0)
    assert not target.exists()


def test_every_real_source_has_a_content_check() -> None:
    assert all(source.check is not None for source in fetch.SOURCES)


def test_verify_passes_when_files_match(tmp_path: Path) -> None:
    fetch_into(tmp_path)
    assert fetch.verify(tmp_path / "sources.json", tmp_path / "raw", TEST_SOURCES) == []


def test_verify_reports_mismatch(tmp_path: Path) -> None:
    fetch_into(tmp_path)
    (tmp_path / "raw" / TEXT.filename).write_bytes(b"<html>changed</html>")
    problems = fetch.verify(tmp_path / "sources.json", tmp_path / "raw", TEST_SOURCES)
    assert problems == [f"law-text: sha256 mismatch: {tmp_path / 'raw' / TEXT.filename}"]


def test_verify_reports_missing_file(tmp_path: Path) -> None:
    fetch_into(tmp_path)
    (tmp_path / "raw" / REFERENCE.filename).unlink()
    problems = fetch.verify(tmp_path / "sources.json", tmp_path / "raw", TEST_SOURCES)
    assert problems == [f"law-reference: file missing: {tmp_path / 'raw' / REFERENCE.filename}"]


def test_verify_reports_missing_manifest(tmp_path: Path) -> None:
    problems = fetch.verify(tmp_path / "sources.json", tmp_path / "raw", TEST_SOURCES)
    assert problems == [f"manifest not found: {tmp_path / 'sources.json'}"]


def test_verify_reports_source_missing_from_manifest(tmp_path: Path) -> None:
    fetch_into(tmp_path)
    extra = Source("extra", "t", "p", "https://example.test/x", "reference", "x.pdf")
    problems = fetch.verify(tmp_path / "sources.json", tmp_path / "raw", (*TEST_SOURCES, extra))
    assert problems == ["extra: missing from manifest"]


def test_main_verify_exit_codes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(fetch, "SOURCES", TEST_SOURCES)
    fetch_into(tmp_path)
    assert fetch.main(["--verify", "--data-dir", str(tmp_path)]) == 0

    (tmp_path / "raw" / TEXT.filename).write_bytes(b"tampered")
    assert fetch.main(["--verify", "--data-dir", str(tmp_path)]) == 1
