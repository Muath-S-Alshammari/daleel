# Daleel (دليل)

Daleel is an Arabic question-answering system over the Saudi Labor Law (نظام العمل) and its
executive regulations. Every answer cites the articles it relies on, and the system declines to
answer when the retrieved text does not support one.

Status: Work in progress.

## Disclaimer

هذا المشروع ليس استشارة قانونية، وليس نظامًا رسميًا تابعًا لوزارة الموارد البشرية والتنمية
الاجتماعية. يُرجى دائمًا الرجوع إلى النص الرسمي للنظام.

This project is not legal advice and is not an official HRSD/MHRSD system. Always check the
official text.

## Corpus

Version 1 covers نظام العمل only. The text comes from the Bureau of Experts page
(laws.boe.gov.sa), which shows the original 1426H text with amendment notes. The HRSD
consolidated PDF is downloaded as a reference for checking and is never used as text.

```
uv run python -m daleel.corpus.fetch           # download into data/raw/, write data/sources.json
uv run python -m daleel.corpus.fetch --verify  # check data/raw/ against data/sources.json
```

`data/sources.json` records the URL, retrieval time (UTC), sha256 and size of each file.
`data/raw/` is not committed.

## Method

## Evaluation

## Results

## Quickstart

```
uv sync --group dev
uv run pytest
```
