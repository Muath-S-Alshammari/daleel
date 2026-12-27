import dataclasses
import importlib
import importlib.util
import logging
import sys
from pathlib import Path

import pytest

from daleel.generation.prompt import REFUSAL

gr = pytest.importorskip("gradio")
pytest.importorskip("spaces")

DEMO = Path(__file__).resolve().parent.parent / "demo"
sys.path.insert(0, str(DEMO))
app = importlib.import_module("app")
live = importlib.import_module("live")
data = importlib.import_module("data")

ARTICLE = {
    "article_id": "art-109",
    "number": 109,
    "bis": False,
    "status": "in_force",
    "part": "الباب السادس",
    "text": "يستحق العامل إجازة سنوية.",
}


@pytest.fixture(scope="module")
def results():
    return data.load_results()


def record(results, key, name=None):
    return next(r for r in results.records[name or results.default] if r.key == key)


class FakeSearch:
    def __init__(self, hits=None, error=None):
        self.hits = hits if hits is not None else [(ARTICLE, 0.9254)]
        self.error = error
        self.calls = []

    def __call__(self, question):
        self.calls.append(question)
        if self.error:
            raise self.error
        return self.hits


def test_every_key_has_an_arabic_label():
    assert set(app.SET_LABELS) == set(data.RECORD_SETS)
    assert set(app.OUTCOME_LABELS) == set(data.OUTCOMES) == set(app.OUTCOME_TONES)
    assert set(app.REASON_LABELS) == set(data.REASONS)
    assert set(app.HEADLINE_LABELS) == set(data.HEADLINE)


def test_headline_shows_the_report_numbers(results):
    page = app.headline_html(results)
    for s, m in data.HEADLINE:
        for name in results.names:
            rate = results.reports[name]["metrics"][s][m]
            lo, hi = rate["ci95"]
            assert app.rate_html(rate) in page
            assert f"{rate['value'] * 100:.1f}%" in page
            assert f"{rate['hits']}/{rate['n']}" in page
            assert f"[{lo * 100:.1f}, {hi * 100:.1f}]" in page
    assert results.config["metrics"]["interval"] in page
    for name in results.names:
        assert results.reports[name]["generator"]["model_id"] in page


def test_headline_has_the_mcnemar_line(results):
    page = app.headline_html(results)
    test = data.comparison(results)
    assert "McNemar" in page
    assert f'<bdi dir="ltr">{test["pairs"]}</bdi> سؤالاً' in page
    assert f"p = {app.pvalue(test['p_value'])}" in page


def test_empty_rate_has_no_percent():
    assert "%" not in app.rate_html({"hits": 0, "n": 0, "value": None, "ci95": [0.0, 0.0]})


def test_browse_lists_matching_records(results):
    name = results.names[0]
    choices, key, count, detail = app.browse(results, name, data.TWIN_SET, app.ALL, "low_verify")
    expected = data.filter_records(results.records[name], data.TWIN_SET, reason="low_verify")
    assert [k for _, k in choices] == [r.key for r in expected]
    assert key == expected[0].key
    assert f'<bdi dir="ltr">{len(expected)}</bdi> سجلاً' in count
    assert app.esc(expected[0].data["question"]) in detail


def test_browse_with_no_match(results):
    choices, key, _, detail = app.browse(
        results, results.default, data.UNANSWERABLE_SET, data.CORRECT, app.ALL
    )
    assert (choices, key) == ([], None)
    assert app.NO_RECORDS in detail


def test_show_finds_a_record_by_key(results):
    r = record(results, "q001/twin")
    assert app.show(results, results.default, "q001/twin") == app.record_html(r, results.corpus)
    assert app.NO_RECORDS in app.show(results, results.default, "nope")


def test_record_shows_every_part(results):
    r = record(results, "q001/original")
    page = app.record_html(r, results.corpus)
    assert app.esc(r.data["question"]) in page
    assert app.esc(r.data["output"]) in page
    assert "المادة 53" in page
    assert app.esc(results.corpus["art-053"]["text"]) in page
    assert f"{r.outcome.verify:.3f}" in page
    assert f"{r.outcome.support:.3f}" in page
    for hit in r.data["retrieved"]:
        assert f"{hit['score']:.3f}" in page
    assert app.OUTCOME_LABELS[r.kind] in page
    assert app.REASON_LABELS[data.PASSED] in page


def test_record_shows_the_gate_reason_and_ungrounded_numbers(results):
    [r] = data.filter_records(results.records[results.default], reason="number_not_grounded")[:1]
    page = app.record_html(r, results.corpus)
    assert "G4 " + app.REASON_LABELS["number_not_grounded"] in page
    assert "أرقام غير مسندة" in page
    assert "رفض" in page


def test_record_text_is_escaped(results):
    r = record(results, "q001/original")
    changed = dataclasses.replace(r, data={**r.data, "output": "<b>x</b>"})
    page = app.record_html(changed, results.corpus)
    assert "&lt;b&gt;x&lt;/b&gt;" in page
    assert "<b>x</b>" not in page


def test_find_shows_articles():
    fake = FakeSearch()
    page = app.find("  كم يوم إجازة؟ ", fake)
    assert fake.calls == ["كم يوم إجازة؟"]
    assert "المادة 109" in page
    assert "سارية" in page
    assert '<bdi dir="ltr">0.925</bdi>' in page
    assert app.esc(ARTICLE["text"]) in page
    assert "زمن البحث" in page


@pytest.mark.parametrize("question", ["", "   \n", None])
def test_empty_query_does_not_search(question):
    fake = FakeSearch()
    assert app.EMPTY_QUERY in app.find(question, fake)
    assert fake.calls == []


def test_too_long_query_does_not_search():
    fake = FakeSearch()
    assert str(app.MAX_QUERY_CHARS) in app.find("ا" * (app.MAX_QUERY_CHARS + 1), fake)
    assert fake.calls == []


def test_search_error_shows_arabic_message(caplog):
    fake = FakeSearch(error=RuntimeError("encoder crashed"))
    page = app.find("سؤال خاص", fake)
    assert 'role="alert"' in page
    assert app.SEARCH_ERROR in page
    assert "encoder crashed" not in page
    assert "search failed: RuntimeError at test_demo_app.py" in caplog.text
    assert "encoder crashed" not in caplog.text
    assert "سؤال خاص" not in caplog.text


def test_launch_options():
    options = app.LAUNCH_OPTIONS
    assert options["run_history"] is False
    assert options["ssr_mode"] is False
    assert options["footer_links"] == []
    assert options["theme"] is app.THEME
    assert options["css"] == app.CSS


def reply(status, reason=None, answer=None, cited=(), hits=((ARTICLE, 0.9),)):
    return live.Reply(status, reason, answer, list(cited), hits)


def test_every_reason_has_an_arabic_text():
    assert set(app.REFUSAL_REASONS) == set(data.REASONS) - {data.PASSED}
    assert set(app.FAILURE_MESSAGES) == set(live.FAILURES)


def test_answer_shows_text_and_full_cited_articles(results):
    text = "**المدة** 180 يوماً <b> [المادة 53]"
    page = app.reply_html(reply(live.ANSWERED, answer=text, cited=["art-053"]), results.corpus)
    assert "<strong>المدة</strong> 180 يوماً &lt;b&gt; [المادة 53]" in page
    assert app.esc(results.corpus["art-053"]["text"]) in page
    assert '<details class="dl-details"><summary>' in page
    assert page.index(app.esc(results.corpus["art-053"]["text"])) < page.index("<details")


@pytest.mark.parametrize("reason", list(app.REFUSAL_REASONS))
def test_refusal_shows_the_sentence_and_its_reason(results, reason):
    page = app.reply_html(reply(live.REFUSED, reason, REFUSAL), results.corpus)
    assert REFUSAL in page
    assert app.esc(app.REFUSAL_REASONS[reason]) in page
    assert "نص المواد المستشهد بها" not in page
    assert '<details class="dl-details"><summary>' in page


@pytest.mark.parametrize("reason", [live.QUOTA, live.QUEUE_TIMEOUT, live.GPU_ERROR])
def test_gpu_failure_shows_a_message_and_the_open_articles(results, reason):
    page = app.reply_html(reply(live.ERROR, reason), results.corpus)
    assert 'role="alert"' in page
    assert app.esc(app.FAILURE_MESSAGES[reason]) in page
    assert '<details class="dl-details" open>' in page
    assert app.esc(ARTICLE["text"]) in page


def test_invalid_question_shows_only_a_message(results):
    page = app.reply_html(reply(live.INVALID, live.EMPTY_QUESTION, hits=()), results.corpus)
    assert app.EMPTY_QUERY in page
    assert "<details" not in page


def test_about_takes_its_numbers_from_the_results(results):
    metrics = results.reports[results.default]["metrics"]
    page = app.about_html(results)
    for rate in (metrics["answerable"]["correct"], metrics["should_refuse"]["correctly_refused"]):
        assert f"{rate['hits']}/{rate['n']}" in page
    changed = {**metrics, "answerable": {"correct": {"hits": 3, "n": 4}}}
    report = {**results.reports[results.default], "metrics": changed}
    other = dataclasses.replace(results, reports={**results.reports, results.default: report})
    assert "3/4" in app.about_html(other)


def textboxes(demo):
    return [b for b in demo.blocks.values() if isinstance(b, gr.Textbox)]


def public_endpoints(demo):
    return [f.api_name for f in demo.fns.values() if f.api_visibility == "public" and f.api_name]


def test_live_tab_when_available(results):
    demo = app.build_demo(results, FakeSearch(), lambda q, ids: None, concurrency=4)
    ask, _ = textboxes(demo)
    assert ask.interactive
    assert ask.max_length == live.MAX_QUESTION_CHARS
    samples = [b.samples for b in demo.blocks.values() if isinstance(b, gr.Dataset)][0]
    assert samples == [[q] for q in data.example_questions()]
    assert {f.concurrency_limit for f in demo.fns.values() if f.concurrency_id == "ask"} == {4}
    assert public_endpoints(demo) == ["ask"]
    assert demo.analytics_enabled is False


def test_live_tab_when_unavailable(results):
    demo = app.build_demo(results, FakeSearch())
    ask, search_box = textboxes(demo)
    assert not ask.interactive
    assert search_box.interactive is not False
    page = " ".join(b.value for b in demo.blocks.values() if isinstance(b, gr.HTML))
    assert app.LIVE_OFF in page
    assert app.ASK_GUIDANCE not in page
    assert public_endpoints(demo) == ["ask"]


def test_ask_endpoint_returns_json(results):
    decision = live.Decision("نص [المادة 53]", ["art-053"], None)
    demo = app.build_demo(results, FakeSearch(), lambda q, ids: decision)
    [fn] = [f.fn for f in demo.fns.values() if f.api_name == "ask"]
    found = fn("سؤال")
    assert list(found) == ["status", "reason", "answer", "cited_articles", "retrieved"]
    assert (found["status"], found["retrieved"]) == ("answered", ["art-109"])
    assert found["cited_articles"][0]["text"] == results.corpus["art-053"]["text"]


def test_no_models_load_outside_zerogpu():
    assert app.MODELS is None


@pytest.mark.parametrize("zero_gpu", [True, False])
def test_the_driver_fix_comes_before_the_models(monkeypatch, results, zero_gpu):
    calls = []
    monkeypatch.setattr(app.spaces.config.Config, "zero_gpu", zero_gpu)
    monkeypatch.setattr(data, "load_results", lambda: results)
    monkeypatch.setattr(live, "keep_driver_untouched", lambda on: calls.append(("fix", on)))
    monkeypatch.setattr(live, "load_models", lambda on: calls.append(("load", on)))
    spec = importlib.util.spec_from_file_location("app_again", DEMO / "app.py")
    spec.loader.exec_module(importlib.util.module_from_spec(spec))
    assert calls == [("fix", zero_gpu), ("load", zero_gpu)]


def test_logging_setup_drops_httpx_request_lines(caplog):
    caplog.set_level(logging.INFO)
    caplog.set_level(logging.NOTSET, logger="httpx")
    httpx_logger = logging.getLogger("httpx")
    httpx_logger.info("before")
    app.setup_logging()
    httpx_logger.info("HTTP Request: POST http://device-api/schedule?token=secret")
    httpx_logger.warning("a warning")
    app.logger.info("a demo line")
    assert caplog.messages == ["before", "a warning", "a demo line"]


def test_page_has_every_tab_footer_and_first_record(results):
    demo = app.build_demo(results, FakeSearch())
    blocks = list(demo.blocks.values())
    tabs = [b.label for b in blocks if isinstance(b, gr.Tab)]
    assert tabs == ["اسأل دليل", "نتائج التقييم", "البحث في النظام"]
    page = " ".join(b.value for b in blocks if isinstance(b, gr.HTML))
    assert app.DISCLAIMER in page
    assert f'href="{app.REPO_URL}"' in page
    assert app.headline_html(results) in page
    first = results.records[results.default][0]
    assert app.record_html(first, results.corpus) in page
    assert app.SEARCH_GUIDANCE in page
    for text in textboxes(demo):
        assert text.rtl
        assert text.max_length == app.MAX_QUERY_CHARS
