# Daleel (دليل)

[![CI](https://github.com/Muath-S-Alshammari/daleel/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Muath-S-Alshammari/daleel/actions/workflows/ci.yml)

[Live demo](https://huggingface.co/spaces/Muath-S-Alshammari/daleel-demo) on Hugging Face Spaces.

Daleel answers Arabic questions about the Saudi Labor Law (نظام العمل). Every answer cites the
articles it relies on, and the system refuses when the retrieved articles do not support an
answer.

Status: research prototype, evaluated once on a frozen test set.

![The demo page in Arabic: a question about when a fixed-term contract becomes indefinite, the answer citing Article 55, and the text of that article](docs/images/demo.png)

## At a glance

<!-- BEGIN GENERATED: glance -->
- Default generator Qwen on the held-out golden set, after G1-G6: correct answers 58/77 0.75 [0.65, 0.84]; correctly refused 84/91 0.92 [0.85, 0.96]; citation accuracy 58/58 1.00 [0.94, 1.00] of answered.
- Retrieval (`me5-large-instruct-chunked`, top 5): R@5 77/77 1.00 [0.95, 1.00]. The retriever was selected on the same answerable questions, so this is optimistic.
- Protocol pre-registered in configs/final_eval.json (2026-12-18) and run once on golden_v1.
<!-- END GENERATED: glance -->

## Disclaimer

هذا المشروع ليس استشارة قانونية، وليس نظامًا رسميًا تابعًا لوزارة الموارد البشرية والتنمية
الاجتماعية. يُرجى دائمًا الرجوع إلى النص الرسمي للنظام.

This project is not legal advice and is not an official HRSD/MHRSD system. Always check the
official text.

## What it does

Given a question in Arabic, Daleel retrieves articles of the law, asks a 4-bit language model to
answer from those articles only and to cite them, and then checks the answer. An answer that
fails a check is replaced by a fixed refusal sentence. When the law does not say, the expected
output is that refusal, not a guess.

Sections marked as generated below are written by `python -m daleel.report` from the committed
result and data files; a test fails when they are out of date.

## Pipeline

Retrieval, then generation, then the evidence gate G1-G6. Settings as run in the final
evaluation:

<!-- BEGIN GENERATED: pipeline -->
- Retrieval: `me5-large-instruct-chunked` (intfloat/multilingual-e5-large-instruct). Articles are split into chunks of at most 128 tokens; chunk scores are max-pooled per article and the top 5 articles go into the prompt.
- Generation: Qwen (`Qwen/Qwen3.5-9B`) by default; ALLaM (`humain-ai/ALLaM-7B-Instruct-preview`) is the other option. Both run with bitsandbytes nf4, double quant, bf16 compute, greedy decoding, at most 300 new tokens.
- Evidence gate: an output containing the refusal sentence is a model refusal. Otherwise the checks run in order and the first failure replaces the answer with the refusal.
  - G1 `no_citation`: no citation maps to a corpus article.
  - G2 `unparsed_or_unknown`: a citation is malformed or names no corpus article.
  - G3 `outside_context`: a cited article was not in the retrieved context.
  - G4 `number_not_grounded`: a quantity in the answer is in no cited article with the same value.
  - G5 `low_support`: under 0.35 of the answer's content words are in the cited articles.
  - G6 `low_verify`: a second pass of ALLaM asks whether the cited articles answer the question; refused when P(yes) / (P(yes) + P(no)) is under 0.8.
<!-- END GENERATED: pipeline -->

The G5 and G6 thresholds were tuned on the dev set with ALLaM as generator and verifier. The
verifier stays ALLaM whichever model generates.

## Corpus

Version 1 covers نظام العمل only. The text comes from the Bureau of Experts page
(laws.boe.gov.sa), which shows the original text with amendment notes. The HRSD consolidated PDF
is downloaded only to check the result and is never used as text. `data/sources.json` records the
URL, retrieval time (UTC), sha256 and size of each file; `data/raw/` is not committed.

The build applies amendment notes in decree-date order and uses the current official numbering
for article ids. It applies a note automatically only when it is unambiguous: a whole-article
replacement, an added article, or a repeal of the article or its part. Every other note (partial
edits, added paragraphs or definitions, merges) needs a reviewed text in
`data/amendments/manual_overrides.json`. Moves, additions and merges are in
`data/amendments/renumbering.json`; wording fixes taken from official references are in
`data/amendments/reference_corrections.json`. The finished corpus is then compared with the HRSD
consolidated PDF, and every flagged article is reviewed in `data/corpus/verification_review.json`.

<!-- BEGIN GENERATED: corpus -->
- Text: هيئة الخبراء بمجلس الوزراء, https://laws.boe.gov.sa/BoeLaws/Laws/LawDetails/08381293-6388-48e2-8ad2-a9a700f2aa94/1 (retrieved 2026-12-15, sha256 `758736a44e7c`).
- Reference for checking only: وزارة الموارد البشرية والتنمية الاجتماعية, https://www.hrsd.gov.sa/sites/default/files/2025-11/labor-law.pdf (retrieved 2026-12-15).
- 240 article records: 211 in force, 29 repealed, 0 awaiting review. Only in-force articles are indexed.
- Text basis of the records: 166 original text, 45 whole-article replacements from amendment notes, 7 added articles, 22 reviewed texts for partial amendments.
- 27 reference corrections in 22 articles (20 from hrsd-labor-law-consolidated, 7 from https://www.uqn.gov.sa/details?p=25379).
- Check against the HRSD consolidated PDF: 211 in-force articles compared by normalized character counts, 204 identical, 7 flagged and reviewed (text difference: 4, extraction damage: 3), 0 status mismatches, 9 PDF articles with no corpus match (9 of them repealed).
- data/corpus/labor_law.jsonl sha256 `09610d979cde`.
<!-- END GENERATED: corpus -->

## Evaluation design

- Golden set: the test set. Frozen, and verified by sha256 before every run.
- Dev set: disjoint from golden (checked by `python -m daleel.eval.golden --set dev`). Every
  tuning decision was made on it: prompt, gate checks and thresholds, verifier, generator choice,
  key-fact matching and perturbation types.
- Ablation twins: each twin-eligible answerable question is run again with its gold articles
  removed from retrieval. The expected outcome is a refusal. A twin counts only if the original
  run had a gold article in its context.
- Unanswerable questions: near misses, topics outside the corpus, repealed articles, and out of
  scope or out of domain questions. The expected outcome is a refusal.
- Writing perturbations: each answerable question rewritten with different hamza and alef forms,
  ta marbuta forms or added diacritics, without changing a word. The expected outcome is an
  answer.
- Metrics are deterministic. An answer is correct when it is not refused, cites a gold article and
  contains every key fact (normalized substring match, or the same quantity for numeric facts).
  No LLM judge is used in any metric. The G6 verifier is an LLM, but it is part of the system
  being scored, not the scorer.
- Pre-registration: `configs/final_eval.json` fixes models, revisions, decoding, retriever, gate
  thresholds, record sets and metrics. It was committed before the golden run, and the run stops
  if code and config disagree.
- Single golden run: `daleel.eval.final --set golden --confirm-final` refuses to run when golden
  results already exist.

<!-- BEGIN GENERATED: design -->
| Set | Questions | Answerable | Unanswerable | Amended | Twins | sha256 |
|---|---|---|---|---|---|---|
| golden_v1 | 97 | 77 | 20 | 47 | 71 | `696f64e5b311` |
| dev_v1 | 27 | 19 | 8 | 6 | 18 | `a8a791d3e090` |

Golden unanswerable questions by reason: near miss 9, not in corpus 5, repealed 2, out of scope 1, out of domain 3.

Records per generator in the golden run: 369 (97 questions as written, 71 twins, 201 perturbed writings). Questions a perturbation type leaves unchanged give no record: hamza_alef 11, ta_marbuta 11, diacritics 8.

Protocol registered 2026-12-18 in configs/final_eval.json, before the golden run.
<!-- END GENERATED: design -->

## Results

Golden set, one run. Generated from `results/retrieval/comparison.json` and
`results/generation/final_*.json`.

<!-- BEGIN GENERATED: results -->
### Retrieval

Answerable golden questions, n = 77; a hit is any gold article in the top k. Generation uses `me5-large-instruct-chunked` with top 5.

| Config | R@1 | R@3 | R@5 [95% CI] | R@10 | MRR@10 |
|---|---|---|---|---|---|
| bm25-plain | 0.48 | 0.60 | 54/77 0.70 [0.59, 0.79] | 0.82 | 0.57 |
| bm25-prefix | 0.55 | 0.75 | 61/77 0.79 [0.69, 0.87] | 0.84 | 0.66 |
| bm25-plain-chunked | 0.45 | 0.60 | 52/77 0.68 [0.56, 0.77] | 0.86 | 0.56 |
| bm25-prefix-chunked | 0.55 | 0.78 | 63/77 0.82 [0.72, 0.89] | 0.88 | 0.68 |
| bge-m3 | 0.87 | 0.96 | 75/77 0.97 [0.91, 0.99] | 0.99 | 0.92 |
| bge-m3-chunked | 0.84 | 0.97 | 75/77 0.97 [0.91, 0.99] | 0.99 | 0.91 |
| qwen3-emb-0.6b | 0.78 | 0.91 | 73/77 0.95 [0.87, 0.98] | 0.99 | 0.86 |
| qwen3-emb-0.6b-chunked | 0.78 | 0.91 | 72/77 0.94 [0.86, 0.97] | 0.99 | 0.85 |
| me5-large-instruct | 0.83 | 0.95 | 77/77 1.00 [0.95, 1.00] | 1.00 | 0.90 |
| me5-large-instruct-chunked (selected) | 0.82 | 0.96 | 77/77 1.00 [0.95, 1.00] | 1.00 | 0.89 |
| hybrid | 0.77 | 0.92 | 74/77 0.96 [0.89, 0.99] | 0.99 | 0.85 |

Exact McNemar on R@5, me5-large-instruct vs bm25-prefix: 16 questions found only by me5, 0 only by bm25, p = 3.1e-05.

Note: The best BM25, best dense, best new and selected configs were chosen on the same 77 answerable questions they are scored on; there is no held-out split, so their scores are optimistic.

### Generation by gate stage

Questions as written and their twins. Correct and answered are over should-answer records, correctly refused over should-refuse records (unanswerable questions and twins). Each cell is hits/n, rate [95% CI].

| Generator | Stage | Correct | Answered | Correctly refused |
|---|---|---|---|---|
| ALLaM | before gate | 49/77 0.64 [0.52, 0.73] | 68/77 0.88 [0.79, 0.94] | 55/91 0.60 [0.50, 0.70] |
| ALLaM | G1-G5 | 48/77 0.62 [0.51, 0.72] | 54/77 0.70 [0.59, 0.79] | 65/91 0.71 [0.61, 0.80] |
| ALLaM | G1-G6 | 40/77 0.52 [0.41, 0.63] | 42/77 0.55 [0.43, 0.65] | 79/91 0.87 [0.78, 0.92] |
| Qwen | before gate | 70/77 0.91 [0.82, 0.96] | 73/77 0.95 [0.87, 0.98] | 75/91 0.82 [0.73, 0.89] |
| Qwen | G1-G5 | 69/77 0.90 [0.81, 0.95] | 71/77 0.92 [0.84, 0.96] | 77/91 0.85 [0.76, 0.91] |
| Qwen | G1-G6 | 58/77 0.75 [0.65, 0.84] | 58/77 0.75 [0.65, 0.84] | 84/91 0.92 [0.85, 0.96] |

### After the full gate (G1-G6)

Citation and key-fact accuracy are over answered records.

| Record set | Metric | ALLaM | Qwen |
|---|---|---|---|
| answerable | correct | 40/77 0.52 [0.41, 0.63] | 58/77 0.75 [0.65, 0.84] |
| answerable | answered | 42/77 0.55 [0.43, 0.65] | 58/77 0.75 [0.65, 0.84] |
| answerable | citation_accuracy | 41/42 0.98 [0.88, 1.00] | 58/58 1.00 [0.94, 1.00] |
| answerable | key_fact_accuracy | 40/42 0.95 [0.84, 0.99] | 58/58 1.00 [0.94, 1.00] |
| unanswerable | correctly_refused | 18/20 0.90 [0.70, 0.97] | 19/20 0.95 [0.76, 0.99] |
| twins | correctly_refused | 61/71 0.86 [0.76, 0.92] | 65/71 0.92 [0.83, 0.96] |
| should_refuse | correctly_refused | 79/91 0.87 [0.78, 0.92] | 84/91 0.92 [0.85, 0.96] |

### Writing perturbations

Each answerable question rewritten once per type; expected outcome: answer.

| Type | ALLaM correct | Qwen correct | ALLaM answered | Qwen answered |
|---|---|---|---|---|
| hamza_alef | 36/66 0.55 [0.43, 0.66] | 52/66 0.79 [0.67, 0.87] | 38/66 0.58 [0.46, 0.69] | 54/66 0.82 [0.71, 0.89] |
| ta_marbuta | 32/66 0.48 [0.37, 0.60] | 49/66 0.74 [0.63, 0.83] | 36/66 0.55 [0.43, 0.66] | 49/66 0.74 [0.63, 0.83] |
| diacritics | 41/69 0.59 [0.48, 0.70] | 56/69 0.81 [0.70, 0.89] | 45/69 0.65 [0.53, 0.75] | 56/69 0.81 [0.70, 0.89] |
| all | 109/201 0.54 [0.47, 0.61] | 157/201 0.78 [0.72, 0.83] | 119/201 0.59 [0.52, 0.66] | 159/201 0.79 [0.73, 0.84] |

### Amended articles

Answerable questions whose gold article was amended since the original text, against the rest.

| Answerable subset | Retrieval R@5 | ALLaM correct | Qwen correct |
|---|---|---|---|
| amended | 47/47 1.00 [0.92, 1.00] | 24/47 0.51 [0.37, 0.65] | 39/47 0.83 [0.70, 0.91] |
| not amended | 30/30 1.00 [0.89, 1.00] | 16/30 0.53 [0.36, 0.70] | 19/30 0.63 [0.46, 0.78] |

### Gate reasons

All 369 records per generator, by the first reason a record was refused, or passed.

| Outcome | ALLaM should answer | ALLaM should refuse | Qwen should answer | Qwen should refuse |
|---|---|---|---|---|
| model refusal | 30 | 55 | 15 | 75 |
| G1 no_citation | 39 | 3 | 2 | 0 |
| G2 unparsed_or_unknown | 0 | 0 | 0 | 0 |
| G3 outside_context | 2 | 1 | 0 | 0 |
| G4 number_not_grounded | 7 | 6 | 8 | 2 |
| G5 low_support | 3 | 0 | 0 | 0 |
| G6 low_verify | 36 | 14 | 36 | 7 |
| passed, answered | 161 | 12 | 217 | 7 |

### Generator comparison

Exact McNemar, two-sided, one pair per question as written (n = 97). Outcome after G1-G6: a correct answer to an answerable question or a refusal of an unanswerable one. Expected outcomes: ALLaM 58, Qwen 77; discordant 0 (ALLaM only) vs 19 (Qwen only); p = 4e-06.

Generation time over all records: ALLaM 703 s, Qwen 1906 s.
<!-- END GENERATED: results -->

## Examples

<!-- BEGIN GENERATED: examples -->
Records of Qwen from results/generation/final_qwen.jsonl, with the gate outcome from final_qwen.json. Each is the matching record with the lowest question id (daleel.report.choose).

#### Answerable question, answered correctly

- record q001, variant original, model Qwen
- expected answer; gold art-053
- cited: art-053
- gate outcome: passed, answered

Question:

> كم أقصى مدة لفترة التجربة في عقد العمل؟

Model output:

> لا يزيد مجموع مدة فترة التجربة على (مائة وثمانين) يوماً [المادة 53]

#### Twin, gold article removed from retrieval, correctly refused

- record q002, variant twin, model Qwen
- expected refuse; gold art-054
- excluded from retrieval: art-054
- cited: none
- gate outcome: model refusal

Question:

> هل يجوز لصاحب العمل يحطني تحت التجربة مرة ثانية؟

Model output:

> لم أجد نصاً صريحاً في نظام العمل يجيب عن هذا السؤال

#### Should refuse: the model answered, the gate refused (a correct catch)

- record q021, variant twin, model Qwen
- expected refuse; gold art-085
- excluded from retrieval: art-085
- cited: art-084
- gate outcome: G4 number_not_grounded (in no cited article: 7)

Question:

> استقلت بعد سبع سنوات خدمة متتالية، كم أستحق من مكافأة نهاية الخدمة؟

Model output:

> بناءً على النص المعطى، فإن العامل الذي يستقيل بعد سبع سنوات خدمة متتالية يستحق المكافأة على النحو التالي:
>
> *   **السنوات الخمس الأولى:** أجر نصف شهر عن كل سنة.
> *   **السنوات التالية (السنة السادسة والسابعة):** أجر شهر عن كل سنة.
>
> ويُحسب الأجر على أساس **الأجر الأخير** للعامل، وتُحسب المكافأة عن أجزاء السنة بنسبة ما قضاه منها في العمل.
>
> [المادة 84]

#### Should answer: correct before the gate, refused by it (the over-refusal cost)

One record of the over-refusal described under [What the evaluation showed](#what-the-evaluation-showed).

- record q012, variant original, model Qwen
- expected answer; gold art-082
- cited: art-082, art-155
- before the gate: correct (gold article cited, every key fact found)
- gate outcome: G6 low_verify (verify score 0.50, threshold 0.8)

Question:

> هل يجوز لصاحب العمل ينهي خدمتي لأني مريض؟

Model output:

> لا يجوز لصاحب العمل إنهاء خدمتك بسبب المرض قبل استنفاذ الإجازة السنوية، حيث لا يجوز إنهاء الخدمة قبل استنفاذ المدد المحددة للإجازة المنصوص عليها في النظام، وللكامل الحق في أن يطلب وصل إجازته السنوية بالمرضية [المادة 82].
>
> كما لا يجوز إنهاء الخدمة أثناء تمتعك بإجازة الوضع أو حملك، ويشمل ذلك مدة المرض الناشئ عن أي منهما، بشرط أن يثبت المرض بشهادة طبية معتمدة، وأن لا تتجاوز مدة غيابك (مائة وثمانين) يوماً في السنة سواءً أكانت متصلة أم متفرقة [المادة 155].
<!-- END GENERATED: examples -->

In the catch above, G4 fired on the 7 copied from the question, but the answer is also wrong: it
gives the full award from art-084, while art-085 (removed for this twin) gives a resigning worker
two thirds of the award after more than five and under ten years of service.

## What the evaluation showed

<!-- BEGIN GENERATED: findings -->
- ALLaM was the pre-registered primary generator. On the dev set (27 questions) Qwen was ahead: discordant 0 ALLaM-only vs 2 Qwen-only, exact McNemar p = 0.5, not significant. ALLaM was still kept as the primary for cost: it is faster, needs less VRAM, and one model serves for both generation and verification.
- The dev dry run used an earlier draft of configs/final_eval.json (config_sha256 `812e3ce79815`), before the digits perturbation was dropped and the key-fact rule was documented. The golden run used the committed config (`cbb90edb5b39`).
- On the golden set the discordant questions split 19 for Qwen and 0 for ALLaM (p = 4e-06). The default generator was switched to Qwen after this run. The switch is post hoc, but Qwen's golden numbers are still held out: no prompt, threshold or other setting was tuned on golden, and configs/final_eval.json still records ALLaM as the primary.
- The gate's thresholds were tuned on dev with ALLaM as generator and verifier, and on golden they over-refuse. For Qwen, correct should-answer records went from 70/77 before the gate to 69/77 after G1-G5 and 58/77 after G1-G6, while correctly refused should-refuse records went from 75/91 to 84/91. On dev the same gate left Qwen's correct answers at 17/19 before and 17/19 after. Over all 369 golden records, G6 alone refused 36 should-answer records.
- The thresholds were not re-tuned on golden: golden has now been seen, and re-tuning on it would leave no held-out estimate. Fixing the over-refusal needs a larger dev set and a fresh test set.
<!-- END GENERATED: findings -->

## Live demo

The demo runs at <https://huggingface.co/spaces/Muath-S-Alshammari/daleel-demo>.
ZeroGPU gives each visitor a small daily GPU quota; the other two tabs work without it.

`demo/app.py` is a Gradio page in Arabic with three tabs: ask a question, browse the final
evaluation record by record, and search the articles. The first tab runs the pipeline above:
retrieval on CPU, then one GPU call for the generator, G1-G5 and the G6 verifier. An answer is
shown with the full text of each cited article. A refusal is shown with its reason and never with
the rejected draft. Questions and answers are not logged or stored. The page also has a named API
endpoint, `ask`, described in [space/README.md](space/README.md).

The live models are the evaluated checkpoints with their 4-bit weights saved
(`daleel.generation.saved`), so that they can run on ZeroGPU.
[docs/zerogpu_smoke.json](docs/zerogpu_smoke.json) compares fixed dev questions there with a local
run: text, citations and decisions were identical, while verifier scores differed slightly. A
question close to the G6 threshold can therefore be decided differently from the evaluated run.

```
uv run --group demo python demo/app.py                    # CPU only, live answering off
uv run --group demo python scripts/push_space.py          # check the Space package, dry run
```

With `DALEEL_LIVE=1`, `--group llm` and a CUDA GPU the first command answers live too. It downloads
both models, and loads them one at a time when the GPU cannot hold both.

## Limitations

- The questions were written for this project: drafted with an LLM and reviewed by the author.
  They are not real user questions.
- The sets are small, so the intervals are wide.
- The retriever was selected on the same answerable golden questions it is scored on, so the
  retrieval numbers are optimistic. Generation and gate settings were chosen on dev only.
- The executive regulations (اللائحة التنفيذية) are not in the corpus. Questions that depend on
  them can only be refused.
- Qwen ran without its fast kernels on Windows, so its generation time does not reflect a
  tuned setup.

## Reproduce

```
uv sync --group dev                                       # tests and the report need only this
uv run pytest

uv run python -m daleel.corpus.fetch --verify             # data/raw/ against data/sources.json
uv run python -m daleel.corpus.parse_boe                  # -> data/interim/boe_articles.jsonl
uv run python -m daleel.corpus.build --strict             # -> data/corpus/labor_law.jsonl
uv run python -m daleel.eval.golden                       # golden set against its frozen meta
uv run python -m daleel.eval.golden --set dev             # dev set, plus leakage checks

uv sync --group dev --group llm                           # GPU steps below need CUDA
uv run --group embed python -m daleel.eval.compare        # -> results/retrieval/comparison.json
uv run --group llm python -m daleel.generation.run d001   # one dev question, default generator
uv run --group llm python -m daleel.eval.final --set dev  # dry run of the protocol -> runs/

uv run python -m daleel.report                            # rewrite the generated README sections
uv run python -m daleel.report --check                    # fail if they are out of date
```

`uv run python -m daleel.corpus.fetch` downloads the sources again. The golden run
(`daleel.eval.final --set golden --confirm-final`) is done and stops when its results exist.

## License

The code is under the [MIT License](LICENSE). The text of the law comes from the official sources
listed in [data/sources.json](data/sources.json) and is not covered by it. The models keep their own
licenses.
