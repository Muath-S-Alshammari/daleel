"""Gradio demo of Daleel: live answers, the final golden evaluation and article search.

uv run --group demo python demo/app.py                   live answering off, everything on CPU
uv run --group demo --group llm python demo/app.py       with DALEEL_LIVE=1 and a CUDA GPU

The first start downloads the encoder and computes the article vectors (cached in .cache/demo).
Live answering runs on ZeroGPU, or locally with DALEEL_LIVE=1, which downloads both models
(11 GB). Without them the page still starts and says that live answering is unavailable.
"""

import spaces  # isort: skip  (before torch, so that its CUDA emulation is active on ZeroGPU)

import html
import logging
import re
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import gradio as gr
import live

from daleel.eval.final import Outcome
from daleel.generation.gate import MIN_SUPPORT, MIN_VERIFY, MODEL_REFUSAL
from daleel.generation.prompt import REFUSAL, label
from daleel.report import pvalue, short
from data import (
    ANSWERABLE_SET,
    ANSWERED,
    CORRECT,
    EXCLUDED,
    GATE_LABELS,
    MISSED,
    OUTCOMES,
    PASSED,
    PERTURBATION_SET,
    REASONS,
    RECORD_SETS,
    REFUSED,
    TWIN_SET,
    UNANSWERABLE_SET,
    WRONG_ANSWER,
    Record,
    Results,
    comparison,
    config_problems,
    example_questions,
    filter_records,
    headline,
    load_index,
    load_results,
    searcher,
)

logger = logging.getLogger(__name__)

TITLE = "دليل"
SUBTITLE = (
    "أسئلة وأجوبة عن نظام العمل السعودي تستشهد بالمواد وترفض حين لا تجد دليلاً. اسأل مباشرة، أو"
    " تصفّح نتائج التقييم النهائي، أو ابحث في مواد النظام."
)
DISCLAIMER = "ليس استشارة قانونية، وليس نظاماً رسمياً لوزارة الموارد البشرية والتنمية الاجتماعية"
REPO_URL = "https://github.com/Muath-S-Alshammari/daleel"
ALL = "all"
MAX_QUERY_CHARS = live.MAX_QUESTION_CHARS
GPU_SECONDS = 30
# Requests handled at once. Each ZeroGPU call has a worker of its own; a local GPU has one.
ZEROGPU_CONCURRENCY = 4

SET_LABELS = {
    ANSWERABLE_SET: "قابلة للإجابة كما كُتبت",
    UNANSWERABLE_SET: "لا يجيب عنها النظام",
    TWIN_SET: "توائم بلا المواد الذهبية",
    PERTURBATION_SET: "تغيير طريقة الكتابة",
}
OUTCOME_LABELS = {
    CORRECT: "إجابة صحيحة",
    WRONG_ANSWER: "إجابة غير صحيحة",
    MISSED: "رفض في غير موضعه",
    REFUSED: "رفض صحيح",
    ANSWERED: "إجابة كان يجب رفضها",
    EXCLUDED: "مستبعد من العد",
}
OUTCOME_TONES = {
    CORRECT: "ok",
    REFUSED: "ok",
    WRONG_ANSWER: "bad",
    MISSED: "bad",
    ANSWERED: "bad",
    EXCLUDED: "gray",
}
REASON_LABELS = {
    MODEL_REFUSAL: "رفض النموذج",
    "no_citation": "لا استشهاد",
    "unparsed_or_unknown": "استشهاد غير مقروء أو غير معروف",
    "outside_context": "مادة خارج السياق",
    "number_not_grounded": "رقم غير موجود في المواد المستشهد بها",
    "low_support": "دعم منخفض من نص المواد",
    "low_verify": "درجة تحقق منخفضة",
    PASSED: "اجتاز البوابة",
}
VARIANT_LABELS = {
    "original": "كما كُتب",
    "twin": "توأم",
    "perturbed_hamza_alef": "الهمزة والألف",
    "perturbed_ta_marbuta": "التاء المربوطة",
    "perturbed_diacritics": "التشكيل",
}
HEADLINE_LABELS = {
    ("should_refuse", "correctly_refused"): ("رفض صحيح لما يجب رفضه", "لا يجيب عنها النظام وتوائم"),
    ("unanswerable", "correctly_refused"): ("لا يجيب عنها النظام", None),
    ("twins", "correctly_refused"): ("توائم بلا المواد الذهبية", None),
    ("answerable", "correct"): ("إجابات صحيحة", "مادة ذهبية مستشهد بها وكل الحقائق الأساسية"),
    ("answerable", "answered"): ("أجاب", "من الأسئلة القابلة للإجابة"),
    ("answerable", "citation_accuracy"): ("دقة الاستشهاد", "من الإجابات"),
    ("answerable", "key_fact_accuracy"): ("دقة الحقائق الأساسية", "من الإجابات"),
    ("perturbations", "correct"): (
        "إجابات صحيحة بعد تغيير الكتابة",
        "الهمزة، التاء المربوطة، التشكيل",
    ),
}
SUB_ROWS = {("unanswerable", "correctly_refused"), ("twins", "correctly_refused")}
STATUS_LABELS = {"in_force": "سارية", "repealed": "ملغاة"}
SAMPLES = [
    "كم يوم إجازة سنوية يستحق العامل؟",
    "هل يحق لصاحب العمل فصلي بدون مكافأة نهاية خدمة؟",
    "كم ساعة العمل في رمضان؟",
]
SEARCH_GUIDANCE = (
    "اكتب سؤالاً عن نظام العمل أو اختر أحد الأمثلة، ثم اضغط «بحث». تظهر هنا أقرب خمس مواد"
    " بالمسترجع المستخدم في التقييم النهائي، بلا توليد إجابة."
)
EMPTY_QUERY = "اكتب سؤالاً أولاً."
LONG_QUERY = f"السؤال أطول من {MAX_QUERY_CHARS} حرف."
SEARCH_ERROR = "تعذّر البحث الآن، حاول بعد قليل."
NO_RECORDS = "لا توجد سجلات تطابق هذه المرشحات."
ASK_GUIDANCE = (
    "اكتب سؤالاً عن نظام العمل أو اختر أحد الأمثلة، ثم اضغط «اسأل». تظهر هنا الإجابة مع نص المواد"
    " المستشهد بها، أو رفض مع سببه. يستغرق ذلك عادة أقل من نصف دقيقة."
)
ASK_INFO = "لا تُدخل بيانات شخصية. الإجابات ليست استشارة قانونية."
LIVE_OFF = (
    "الإجابة المباشرة غير متاحة في هذه النسخة لأن النماذج لا تعمل عليها. يمكنك تصفّح نتائج"
    " التقييم أو البحث في مواد النظام من التبويبين الآخرين."
)
# Why a question was refused, for a reader who does not know the gate.
REFUSAL_REASONS = {
    MODEL_REFUSAL: "رأى النموذج أن المواد المسترجعة لا تجيب عن السؤال.",
    "no_citation": "لم يذكر النموذج المادة التي استند إليها، فلم تُعرض إجابته.",
    "unparsed_or_unknown": "استشهد النموذج بمادة لا يمكن التعرف عليها في النظام، فلم تُعرض إجابته.",
    "outside_context": "استشهد النموذج بمادة ليست من المواد المسترجعة، فلم تُعرض إجابته.",
    "number_not_grounded": (
        "ذكر النموذج رقماً أو مدة لا ترد في المواد التي استشهد بها، فلم تُعرض إجابته."
    ),
    "low_support": "ابتعدت صياغة النموذج عن نص المواد التي استشهد بها، فلم تُعرض إجابته.",
    "low_verify": (
        "راجع نموذج ثانٍ المواد المستشهد بها ولم يطمئن إلى أنها تجيب عن السؤال إجابة صريحة،"
        " فلم تُعرض الإجابة."
    ),
}
FAILURE_MESSAGES = {
    live.EMPTY_QUESTION: EMPTY_QUERY,
    live.LONG_QUESTION: LONG_QUERY,
    live.NO_MODELS: LIVE_OFF,
    live.SEARCH_FAILED: SEARCH_ERROR,
    live.QUOTA: (
        "انتهت حصتك الحالية من وقت المعالج الرسومي على Hugging Face، فلم تُولَّد إجابة. حاول لاحقاً،"
        " أو سجّل الدخول إلى Hugging Face للحصول على حصة أكبر. المواد الأقرب إلى سؤالك أدناه."
    ),
    live.QUEUE_TIMEOUT: (
        "لم يتوفر معالج رسومي في الوقت المحدد بسبب الازدحام، فلم تُولَّد إجابة. حاول بعد قليل."
        " المواد الأقرب إلى سؤالك أدناه."
    ),
    live.GPU_ERROR: (
        "تعذّر توليد الإجابة بسبب خطأ تقني. حاول مرة أخرى. المواد الأقرب إلى سؤالك أدناه."
    ),
}
BOLD = re.compile(r"\*\*(.+?)\*\*")

THEME = gr.themes.Base(
    primary_hue=gr.themes.colors.teal,
    neutral_hue=gr.themes.colors.gray,
    spacing_size=gr.themes.sizes.spacing_lg,
    font=[
        gr.themes.GoogleFont("IBM Plex Sans Arabic", weights=(400, 500, 600, 700)),
        "system-ui",
        "Segoe UI",
        "Tahoma",
        "sans-serif",
    ],
    font_mono=["ui-monospace", "Consolas", "monospace"],
).set(
    body_background_fill="#f6f7f8",
    body_background_fill_dark="#0f1113",
    body_text_color_subdued="#4b5563",
    body_text_color_subdued_dark="#9ca3af",
    block_background_fill="#ffffff",
    block_background_fill_dark="#181b1e",
    block_border_width="1px",
    block_border_color="#e2e5e9",
    block_border_color_dark="#2b3035",
    border_color_primary="#e2e5e9",
    border_color_primary_dark="#2b3035",
    block_radius="8px",
    container_radius="8px",
    input_radius="8px",
    button_large_radius="8px",
    button_medium_radius="8px",
    button_small_radius="8px",
    block_shadow="none",
    block_shadow_dark="none",
    block_title_text_weight="500",
    input_background_fill="#ffffff",
    input_background_fill_dark="#121517",
    input_border_color="#d1d5db",
    input_border_color_dark="#3a4047",
    input_border_color_focus="#0f766e",
    input_border_color_focus_dark="#2dd4bf",
    input_shadow="none",
    input_shadow_focus="0 0 0 3px rgba(15, 118, 110, 0.18)",
    button_primary_background_fill="#0f766e",
    button_primary_background_fill_dark="#0f766e",
    button_primary_background_fill_hover="#115e59",
    button_primary_background_fill_hover_dark="#115e59",
    button_primary_text_color="#ffffff",
    button_primary_text_color_dark="#ffffff",
    button_primary_border_color="#0f766e",
    button_primary_border_color_dark="#0f766e",
    button_primary_shadow="none",
    button_primary_shadow_hover="none",
    color_accent="#0f766e",
    color_accent_soft="#f0fdfa",
    color_accent_soft_dark="#13302d",
    loader_color="#0f766e",
)

CSS = (Path(__file__).resolve().parent / "style.css").read_text(encoding="utf-8")

LAUNCH_OPTIONS = {
    "theme": THEME,
    "css": CSS,
    # Defaults to True, which saves every input in the visitor's browser.
    "run_history": False,
    # Hides Gradio's footer; the page has its own.
    "footer_links": [],
    # Spaces turn SSR on. Under SSR Gradio does not scope the custom CSS, so its own resets
    # override it (title size, borders, link styles). Overrides GRADIO_SSR_MODE.
    "ssr_mode": False,
}

SearchFn = Callable[[str], Sequence[tuple[Mapping[str, Any], float]]]

RESULTS = load_results()
# Before any model is loaded or any text is encoded.
live.keep_driver_untouched(spaces.config.Config.zero_gpu)
# At module level, as ZeroGPU needs: the weights are packed when the app launches.
MODELS = live.load_models(spaces.config.Config.zero_gpu)


@spaces.GPU(duration=GPU_SECONDS)
def gpu_decide(question: str, article_ids: list[str]) -> live.Decision:
    return live.safe_decide(question, article_ids, MODELS, RESULTS.corpus)


def esc(value: Any) -> str:
    return html.escape(str(value))


def ltr(text: str) -> str:
    """Numbers and codes kept in order inside an RTL line ("51.9%" rather than "%51.9")."""
    return f'<bdi dir="ltr">{text}</bdi>'


def tag(text: str, tone: str) -> str:
    return f'<span class="dl-tag dl-tag-{tone}">{esc(text)}</span>'


def message_html(text: str) -> str:
    return f'<div class="dl-empty">{esc(text)}</div>'


def percent(value: float) -> str:
    return f"{value * 100:.1f}%"


def rate_html(m: Mapping[str, Any]) -> str:
    """A rate as final_<name>.json stores it: value, hits/n and the Wilson interval."""
    if not m["n"]:
        return f'<div class="dl-rate"><strong>{ltr("-")}</strong><span>{ltr("0/0")}</span></div>'
    lo, hi = m["ci95"]
    interval = f"[{lo * 100:.1f}, {hi * 100:.1f}]"
    return (
        f'<div class="dl-rate"><strong>{ltr(percent(m["value"]))}</strong>'
        f"<span>{ltr(f'{m["hits"]}/{m["n"]}')}<i class='dl-sep'> · </i>{ltr(interval)}</span>"
        "</div>"
    )


def model_name(results: Results, name: str) -> str:
    return short(results.reports[name]["generator"]["model_id"])


def reason_label(reason: str) -> str:
    text = REASON_LABELS.get(reason, reason)
    return f"{GATE_LABELS[reason]} {text}" if reason in GATE_LABELS else text


def headline_html(results: Results) -> str:
    names = results.names
    head = "".join(
        f"<th scope='col'>{esc(model_name(results, n))}"
        f"<small>{ltr(esc(results.reports[n]['generator']['model_id']))}</small></th>"
        for n in names
    )
    rows = []
    for set_name, metric, by_model in headline(results):
        title, note = HEADLINE_LABELS[(set_name, metric)]
        sub = ' class="dl-sub"' if (set_name, metric) in SUB_ROWS else ""
        note_html = f"<small>{esc(note)}</small>" if note else ""
        cells = "".join(f"<td>{rate_html(by_model[n])}</td>" for n in names)
        rows.append(f"<tr{sub}><th scope='row'>{esc(title)}{note_html}</th>{cells}</tr>")
    first = results.reports[names[0]]
    interval = results.config["metrics"]["interval"]
    test = comparison(results)
    a, b = model_name(results, test["a"]), model_name(results, test["b"])
    return (
        '<section class="dl-section">'
        "<h2>النتائج على مجموعة الاختبار المجمّدة</h2>"
        f'<p class="dl-note">مجموعة {ltr(esc(first["set"]))} بعد بوابة الأدلة {ltr("G1-G6")}.'
        f" النسبة، ثم العدد، ثم فترة الثقة ({ltr(esc(interval))}). التوائم أسئلة قابلة للإجابة"
        " أعيد طرحها بعد حذف موادها الذهبية من الاسترجاع، فالمتوقع رفضها.</p>"
        '<div class="dl-scroll"><table class="dl-table">'
        f"<thead><tr><th scope='col'>المقياس</th>{head}</tr></thead>"
        f"<tbody>{''.join(rows)}</tbody></table></div>"
        f'<p class="dl-test">اختبار McNemar الدقيق على {ltr(str(test["pairs"]))} سؤالاً كما كُتبت'
        f" (إجابة صحيحة أو رفض صحيح): أصاب {esc(a)} في {ltr(str(test['a_correct']))}"
        f" و{esc(b)} في {ltr(str(test['b_correct']))}؛ انفرد {esc(a)} بـ{ltr(str(test['a_only']))}"
        f" و{esc(b)} بـ{ltr(str(test['b_only']))}،"
        f" {ltr(f'p = {pvalue(test["p_value"])}')}.</p>"
        "</section>"
    )


def article_label(corpus: Mapping[str, Mapping[str, Any]], article_id: str) -> str:
    article = corpus.get(article_id)
    return label(article) if article else article_id


def labels_html(corpus: Mapping[str, Mapping[str, Any]], ids: Sequence[str]) -> str:
    return "، ".join(esc(article_label(corpus, a)) for a in ids) if ids else "لا يوجد"


def score(value: float | None) -> str:
    return "-" if value is None else ltr(f"{value:.3f}")


def yes_no(value: bool | None) -> str:
    return "-" if value is None else ("نعم" if value else "لا")


def retrieved_tags(article_id: str, d: Mapping[str, Any], o: Outcome) -> str:
    tags = []
    if article_id in d["gold_articles"]:
        tags.append(tag("ذهبية", "ok"))
    if article_id in o.cited:
        tags.append(tag("مستشهد بها", "gray"))
    if article_id in d["dropped"]:
        tags.append(tag("لم تتسع لها نافذة النموذج", "bad"))
    return "".join(f" {t}" for t in tags)


def cited_html(corpus: Mapping[str, Mapping[str, Any]], ids: Sequence[str]) -> str:
    texts = "".join(
        '<div class="dl-article">'
        f"<h4>{esc(article_label(corpus, a))} "
        f"{tag(STATUS_LABELS.get(corpus[a]['status'], corpus[a]['status']), 'gray')}</h4>"
        f'<p class="dl-text">{esc(corpus[a]["text"])}</p></div>'
        for a in ids
        if a in corpus
    )
    texts = texts or '<p class="dl-note">لم يستشهد بأي مادة.</p>'
    return f'<section class="dl-card"><h3>نص المواد المستشهد بها</h3>{texts}</section>'


def record_html(record: Record, corpus: Mapping[str, Mapping[str, Any]]) -> str:
    """One record: question, articles, raw output, citations, gate decision, cited text."""
    d, o, checks = record.data, record.outcome, record.checks
    variant = VARIANT_LABELS.get(o.variant, o.variant)
    head = (
        '<div class="dl-record-head">'
        f'<span class="dl-id">{ltr(esc(record.key))}</span>'
        f"{tag(SET_LABELS[record.record_set], 'gray')}"
        f"{tag(variant, 'gray')}"
        f"{tag(OUTCOME_LABELS[record.kind], OUTCOME_TONES[record.kind])}"
        "</div>"
    )
    retrieved_rows = "".join(
        f"<tr><td>{ltr(str(i))}</td><td>{esc(article_label(corpus, h['article_id']))}"
        f"{retrieved_tags(h['article_id'], d, o)}</td><td>{score(h['score'])}</td></tr>"
        for i, h in enumerate(d["retrieved"], 1)
    )
    excluded = (
        f"<dt>حُذفت من الاسترجاع</dt><dd>{labels_html(corpus, d['exclude'])}</dd>"
        if d["exclude"]
        else ""
    )
    articles = (
        '<section class="dl-card"><h3>المواد</h3><dl class="dl-kv">'
        f"<dt>المواد الذهبية</dt><dd>{labels_html(corpus, d['gold_articles'])}</dd>{excluded}"
        "</dl>"
        '<div class="dl-scroll" style="margin-top: 12px"><table class="dl-table">'
        "<thead><tr><th scope='col'>الترتيب</th><th scope='col'>المادة المسترجعة</th>"
        f"<th scope='col'>الدرجة</th></tr></thead><tbody>{retrieved_rows}</tbody></table></div>"
        "</section>"
    )
    output = (
        '<section class="dl-card"><h3>مخرج النموذج كما ولّده</h3>'
        f'<p class="dl-output" dir="auto">{esc(d["output"])}</p></section>'
    )
    parsed = (
        '<section class="dl-card"><h3>الاستشهادات المستخرجة</h3><dl class="dl-kv">'
        f"<dt>مواد معروفة</dt><dd>{labels_html(corpus, o.cited)}</dd>"
        f"<dt>غير معروفة</dt><dd>{labels_html(corpus, d['unknown_citations'])}</dd>"
        f"<dt>غير مقروءة</dt><dd>{labels_html(corpus, d['unparsed_citations'])}</dd>"
        "</dl></section>"
    )
    decision = "أجاب" if o.answered else "رفض"
    details = ""
    if checks.outside:
        details += f"<dt>خارج السياق</dt><dd>{labels_html(corpus, checks.outside)}</dd>"
    if checks.ungrounded:
        numbers = "، ".join(ltr(esc(n)) for n in checks.ungrounded)
        details += f"<dt>أرقام غير مسندة</dt><dd>{numbers}</dd>"
    judged = ""
    if o.gold_cited is not None:
        judged = (
            f"<dt>استشهد بمادة ذهبية</dt><dd>{yes_no(o.gold_cited)}</dd>"
            f"<dt>كل الحقائق الأساسية</dt><dd>{yes_no(o.key_facts)}</dd>"
        )
    gate = (
        '<section class="dl-card"><h3>قرار بوابة الأدلة</h3><dl class="dl-kv">'
        f"<dt>القرار</dt><dd>{decision}</dd>"
        f"<dt>السبب</dt><dd>{esc(reason_label(record.reason))}</dd>{details}"
        f"<dt>الدعم {ltr(f'(G5 &lt; {MIN_SUPPORT})')}</dt><dd>{score(o.support)}</dd>"
        f"<dt>درجة التحقق {ltr(f'(G6 &lt; {MIN_VERIFY})')}</dt><dd>{score(o.verify)}</dd>"
        f"{judged}</dl></section>"
    )
    cited_texts = cited_html(corpus, o.cited)
    question = (
        f'<section class="dl-card">{head}'
        f'<p class="dl-question" style="margin-top: 10px">{esc(d["question"])}</p></section>'
    )
    return f'<div class="dl-record">{question}{articles}{output}{parsed}{gate}{cited_texts}</div>'


def option(value: str | None) -> str | None:
    return None if value in (None, "", ALL) else value


def record_choice(record: Record) -> tuple[str, str]:
    variant = VARIANT_LABELS.get(record.outcome.variant, record.outcome.variant)
    return f"{record.outcome.id} · {variant} · {OUTCOME_LABELS[record.kind]}", record.key


def matching(
    results: Results, model: str, record_set: str | None, outcome: str | None, reason: str | None
) -> list[Record]:
    return filter_records(
        results.records[model], option(record_set), option(outcome), option(reason)
    )


def count_html(found: int, total: int) -> str:
    return f'<p class="dl-count">{ltr(str(found))} سجلاً من {ltr(str(total))}</p>'


def browse(
    results: Results, model: str, record_set: str, outcome: str, reason: str
) -> tuple[list[tuple[str, str]], str | None, str, str]:
    """Record choices, the selected key, the count line and the selected record."""
    found = matching(results, model, record_set, outcome, reason)
    count = count_html(len(found), len(results.records[model]))
    if not found:
        return [], None, count, message_html(NO_RECORDS)
    choices = [record_choice(r) for r in found]
    return choices, found[0].key, count, record_html(found[0], results.corpus)


def on_filter(results: Results, *values: str) -> tuple[Any, str, str]:
    choices, key, count, detail = browse(results, *values)
    return gr.Dropdown(choices=choices, value=key), count, detail


def show(results: Results, model: str, key: str | None) -> str:
    for r in results.records[model]:
        if r.key == key:
            return record_html(r, results.corpus)
    return message_html(NO_RECORDS)


def hit_cards(hits: live.Hits) -> str:
    return "".join(
        '<section class="dl-card"><div class="dl-hit-head">'
        f'<span class="dl-rank">{ltr(f"#{i}")}</span>'
        f"<h3>{esc(label(article))}</h3>"
        f"{tag(STATUS_LABELS.get(article['status'], article['status']), 'gray')}"
        f'<span class="dl-meta">الدرجة {score(value)}</span>'
        f'<span class="dl-meta">{esc(article.get("part", ""))}</span>'
        f'</div><p class="dl-text">{esc(article["text"])}</p></section>'
        for i, (article, value) in enumerate(hits, 1)
    )


def hits_html(hits: live.Hits, seconds: float) -> str:
    timing = ltr(f"{seconds * 1000:.0f} ms")
    return (
        f'<div class="dl-hits"><p class="dl-count">زمن البحث على المعالج {timing}</p>'
        f"{hit_cards(hits)}</div>"
    )


def error_html(text: str) -> str:
    return f'<div class="dl-error" role="alert">{esc(text)}</div>'


def retrieved_html(hits: live.Hits, is_open: bool) -> str:
    if not hits:
        return ""
    return (
        f'<details class="dl-details"{" open" if is_open else ""}>'
        f"<summary>المواد المسترجعة ({ltr(str(len(hits)))})</summary>"
        f'<div class="dl-hits">{hit_cards(hits)}</div></details>'
    )


def answer_html(text: str) -> str:
    """The model's answer, escaped; bold is the only markup kept."""
    return f'<p class="dl-output" dir="auto">{BOLD.sub(r"<strong>\1</strong>", esc(text))}</p>'


def reply_html(reply: live.Reply, corpus: Mapping[str, Mapping[str, Any]]) -> str:
    if reply.status == live.ANSWERED:
        body = (
            f'<section class="dl-card"><div class="dl-record-head">{tag("إجابة", "ok")}</div>'
            f"{answer_html(reply.answer or '')}</section>{cited_html(corpus, reply.cited)}"
        )
    elif reply.status == live.REFUSED:
        body = (
            f'<section class="dl-card"><div class="dl-record-head">{tag("رفض", "gray")}</div>'
            f'<p class="dl-question">{esc(REFUSAL)}</p>'
            f'<p class="dl-note">السبب: {esc(REFUSAL_REASONS[reply.reason])}</p></section>'
        )
    elif reply.status == live.ERROR:
        body = error_html(FAILURE_MESSAGES[reply.reason])
    else:
        body = message_html(FAILURE_MESSAGES[reply.reason])
    decided = reply.status in (live.ANSWERED, live.REFUSED)
    return f'<div class="dl-record">{body}{retrieved_html(reply.hits, not decided)}</div>'


def about_html(results: Results) -> str:
    """What the live tab is, with the evaluated numbers of the generator it runs."""
    metrics = results.reports[results.default]["metrics"]
    correct = metrics["answerable"]["correct"]
    refused = metrics["should_refuse"]["correctly_refused"]
    return (
        '<section class="dl-section dl-about"><h2>عن هذه الصفحة</h2><ul class="dl-note">'
        "<li>نموذج بحثي أولي، وليس استشارة قانونية ولا نظاماً رسمياً.</li>"
        "<li>يغطي نظام العمل وحده، ولا يغطي لائحته التنفيذية.</li>"
        "<li>لا تُدخل بيانات شخصية. لا يحفظ التطبيق الأسئلة ولا الإجابات.</li>"
        f"<li>في التقييم النهائي أجاب إجابة صحيحة عن {ltr(f'{correct["hits"]}/{correct["n"]}')} من"
        f" الأسئلة القابلة للإجابة، ورفض {ltr(f'{refused["hits"]}/{refused["n"]}')} مما يجب رفضه."
        "</li>"
        "<li>قد تختلف الدرجات قليلاً على هذا العتاد عن التقييم، فقد يُحسم سؤال قريب من حد القبول"
        " بقرار مختلف.</li></ul></section>"
    )


def find(question: str | None, search_fn: SearchFn) -> str:
    if not question or not question.strip():
        return message_html(EMPTY_QUERY)
    if len(question) > MAX_QUERY_CHARS:
        return message_html(LONG_QUERY)
    start = time.perf_counter()
    try:
        hits = search_fn(question.strip())
    except Exception as exc:
        # A raised error would show Gradio's English error card. The query is not logged.
        logger.error("search failed: %s", live.describe(exc))
        return error_html(SEARCH_ERROR)
    seconds = time.perf_counter() - start
    logger.info("search %.0f ms", seconds * 1000)
    return hits_html(hits, seconds)


def html_block(value: str) -> gr.HTML:
    return gr.HTML(value, apply_default_css=False, elem_classes="dl-html")


def results_tab(results: Results) -> None:
    html_block(headline_html(results))
    html_block(
        '<section class="dl-section"><h2>متصفح السجلات</h2>'
        '<p class="dl-note">كل سجل من التقييم النهائي بمخرج النموذج الخام وقرار البوابة.'
        " النتائج محسوبة من السجلات بشيفرة التقييم نفسها.</p></section>"
    )
    models = [(model_name(results, n), n) for n in results.names]
    sets = [("الكل", ALL)] + [(SET_LABELS[s], s) for s in RECORD_SETS]
    outcomes = [("الكل", ALL)] + [(OUTCOME_LABELS[o], o) for o in OUTCOMES]
    reasons = [("الكل", ALL)] + [(reason_label(r), r) for r in REASONS]
    choices, key, first_count, first_record = browse(results, results.default, ALL, ALL, ALL)
    with gr.Row(equal_height=False):
        model = gr.Dropdown(models, value=results.default, label="النموذج", min_width=150)
        record_set = gr.Dropdown(sets, value=ALL, label="مجموعة السجلات", min_width=150)
        outcome = gr.Dropdown(outcomes, value=ALL, label="النتيجة", min_width=150)
        reason = gr.Dropdown(reasons, value=ALL, label="سبب البوابة", min_width=150)
    count = html_block(first_count)
    record = gr.Dropdown(choices, value=key, label="السجل", interactive=True)
    detail = html_block(first_record)
    filters = [model, record_set, outcome, reason]
    for f in filters:
        f.change(
            lambda *values: on_filter(results, *values),
            inputs=filters,
            outputs=[record, count, detail],
            api_visibility="private",
            show_progress="hidden",
        )
    record.input(
        lambda m, key: show(results, m, key),
        inputs=[model, record],
        outputs=detail,
        api_visibility="private",
        show_progress="hidden",
    )


def ask_tab(
    results: Results, search_fn: SearchFn, gpu_fn: live.GpuFn | None, concurrency: int
) -> None:
    available = gpu_fn is not None

    def ask(question: str) -> dict[str, Any]:
        """Answer an Arabic question about the Saudi Labor Law from its articles, or refuse."""
        return live.as_json(live.ask(question, search_fn, gpu_fn), results.corpus)

    with gr.Row(equal_height=False):
        with gr.Column(scale=2, min_width=300):
            text = gr.Textbox(
                label="السؤال",
                info=ASK_INFO,
                placeholder="اكتب سؤالك عن نظام العمل",
                lines=3,
                max_length=MAX_QUERY_CHARS,
                rtl=True,
                interactive=available,
            )
            if available:
                gr.Examples(
                    [[q] for q in example_questions()],
                    inputs=text,
                    cache_examples=False,
                    label="أمثلة، منها ما لا يجيب عنه النظام",
                )
            button = gr.Button("اسأل", variant="primary", interactive=available)
        with gr.Column(scale=3, min_width=300):
            shown = html_block(message_html(ASK_GUIDANCE if available else LIVE_OFF))
    html_block(about_html(results))
    limits = {"concurrency_limit": concurrency, "concurrency_id": "ask"}
    if available:
        gr.on(
            [button.click, text.submit],
            lambda q: reply_html(live.ask(q, search_fn, gpu_fn), results.corpus),
            inputs=text,
            outputs=shown,
            api_visibility="private",
            show_progress="full",
            **limits,
        )
    gr.api(ask, api_name="ask", **limits)


def search_tab(search_fn: SearchFn) -> None:
    with gr.Row(equal_height=False):
        with gr.Column(scale=2, min_width=300):
            text = gr.Textbox(
                label="السؤال",
                placeholder="اكتب سؤالك عن نظام العمل",
                lines=3,
                max_length=MAX_QUERY_CHARS,
                rtl=True,
            )
            gr.Examples([[s] for s in SAMPLES], inputs=text, cache_examples=False, label="أمثلة")
            button = gr.Button("بحث", variant="primary")
        with gr.Column(scale=3, min_width=300):
            found = html_block(message_html(SEARCH_GUIDANCE))
    for trigger in (button.click, text.submit):
        trigger(
            lambda q: find(q, search_fn),
            inputs=text,
            outputs=found,
            api_visibility="private",
            show_progress="minimal",
        )


def build_demo(
    results: Results, search_fn: SearchFn, gpu_fn: live.GpuFn | None = None, concurrency: int = 1
) -> gr.Blocks:
    """gpu_fn is None when live answering is unavailable."""
    with gr.Blocks(title=f"{TITLE} | نظام العمل السعودي", analytics_enabled=False) as demo:
        html_block(f'<header class="dl-header"><h1>{TITLE}</h1><p>{esc(SUBTITLE)}</p></header>')
        with gr.Tabs():
            with gr.Tab("اسأل دليل"):
                ask_tab(results, search_fn, gpu_fn, concurrency)
            with gr.Tab("نتائج التقييم"):
                results_tab(results)
            with gr.Tab("البحث في النظام"):
                search_tab(search_fn)
        html_block(
            f'<footer class="dl-footer"><span>{DISCLAIMER}</span>'
            f'<a href="{REPO_URL}" target="_blank" rel="noopener">{ltr("GitHub")}</a></footer>'
        )
    return demo


def setup_logging() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    # At INFO httpx logs request URLs, which hold visitor IPs and ZeroGPU tokens on the Space.
    logging.getLogger("httpx").setLevel(logging.WARNING)


def main() -> None:
    setup_logging()
    start = time.perf_counter()
    index = load_index(RESULTS.corpus, RESULTS.corpus_sha256)
    seconds = time.perf_counter() - start
    logger.info("index in %.1fs (vectors from cache: %s)", seconds, index.from_cache)
    gpu_fn = gpu_decide if MODELS else None
    if problems := config_problems(RESULTS):
        logger.error("live answering is off, final_eval.json disagrees: %s", "; ".join(problems))
        gpu_fn = None
    logger.info("live answering: %s", "on" if gpu_fn else "unavailable")
    concurrency = ZEROGPU_CONCURRENCY if spaces.config.Config.zero_gpu else 1
    demo = build_demo(RESULTS, searcher(index, RESULTS.corpus), gpu_fn, concurrency)
    demo.launch(**LAUNCH_OPTIONS)


if __name__ == "__main__":
    main()
