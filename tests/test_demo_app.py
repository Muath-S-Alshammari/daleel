import dataclasses
import importlib
import sys
from pathlib import Path

import pytest

gr = pytest.importorskip("gradio")

DEMO = Path(__file__).resolve().parent.parent / "demo"
sys.path.insert(0, str(DEMO))
app = importlib.import_module("app")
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
    assert "encoder crashed" in caplog.text
    assert "سؤال خاص" not in caplog.text


def test_launch_options():
    options = app.LAUNCH_OPTIONS
    assert options["run_history"] is False
    assert options["ssr_mode"] is False
    assert options["footer_links"] == []
    assert options["theme"] is app.THEME
    assert options["css"] == app.CSS


def test_page_has_both_tabs_footer_and_first_record(results):
    demo = app.build_demo(results, FakeSearch())
    blocks = list(demo.blocks.values())
    tabs = [b.label for b in blocks if isinstance(b, gr.Tab)]
    assert tabs == ["نتائج التقييم", "البحث في النظام"]
    page = " ".join(b.value for b in blocks if isinstance(b, gr.HTML))
    assert app.DISCLAIMER in page
    assert f'href="{app.REPO_URL}"' in page
    assert app.headline_html(results) in page
    first = results.records[results.default][0]
    assert app.record_html(first, results.corpus) in page
    assert app.SEARCH_GUIDANCE in page
    [text] = [b for b in blocks if isinstance(b, gr.Textbox)]
    assert text.rtl
    assert text.max_length == app.MAX_QUERY_CHARS
