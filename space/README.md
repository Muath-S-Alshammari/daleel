---
title: Daleel
sdk: gradio
sdk_version: 6.34.0
python_version: "3.12.12"
app_file: demo/app.py
short_description: Arabic Q&A over the Saudi Labor Law with cited articles
models:
  - Muath-S-Alshammari/daleel-qwen3.5-9b-nf4
  - Muath-S-Alshammari/daleel-allam-7b-instruct-nf4
  - intfloat/multilingual-e5-large-instruct
preload_from_hub:
  - Muath-S-Alshammari/daleel-qwen3.5-9b-nf4 chat_template.jinja,config.json,generation_config.json,model.safetensors,tensor_hashes.json,tokenizer.json,tokenizer_config.json 3d556a29f84d86e3bbe7cb4cc578a1ac4d80c108
  - Muath-S-Alshammari/daleel-allam-7b-instruct-nf4 chat_template.jinja,config.json,generation_config.json,model.safetensors,tensor_hashes.json,tokenizer.json,tokenizer_config.json 33449fe4cd2075467a004fb0dcf791b750d934c6
  - intfloat/multilingual-e5-large-instruct 1_Pooling/config.json,config.json,config_sentence_transformers.json,model.safetensors,modules.json,sentence_xlm-roberta_config.json,sentencepiece.bpe.model,special_tokens_map.json,tokenizer.json,tokenizer_config.json 274baa43b0e13e37fafa6428dbc7938e62e5c439
---

# Daleel (دليل)

Arabic questions about the Saudi Labor Law (نظام العمل), answered only from its articles. Every
answer cites the articles it relies on. When they do not support an answer, Daleel refuses and says
why. The other two tabs show the final evaluation and search the law.

This is a research prototype. It is not legal advice and not an official HRSD system. It covers the
Labor Law only, not its executive regulations. Do not enter personal data.

The app does not log or store questions or answers.

The files here are copied from https://github.com/Muath-S-Alshammari/daleel, which has the code,
the corpus sources and the evaluation protocol.

## API

The endpoint `/ask` takes one string, `question`, of at most 500 characters and returns JSON:

- `status`: `answered`, `refused`, `invalid`, `unavailable` or `error`
- `reason`: null for an answer; otherwise the check that refused (`model_refusal`, `no_citation`,
  `unparsed_or_unknown`, `outside_context`, `number_not_grounded`, `low_support`, `low_verify`) or
  the failure (`empty_question`, `question_too_long`, `live_unavailable`, `search_failed`,
  `quota_exceeded`, `queue_timeout`, `gpu_error`)
- `answer`: the answer, or the standard refusal sentence, or null
- `cited_articles`: `id`, `label` and full `text` of each article an answer cites
- `retrieved`: ids of the retrieved articles, best first
