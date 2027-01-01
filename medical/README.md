# Medical part

This folder adds our medical checks to the shared tool without changing `ui/`, `political/`, `llm/`, `app.py`, `runs.py`, or `objections.py`.

For each medical answer, it checks three things:

- **Source type:** groups cited domains into six institution types (`public`, `clinical_ref`, `academic`, `manufacturer_label`, `news_media`, `commercial_other`) and calculates the Gini index for domain concentration. It does not assign quality scores.
- **Claim support and link status:** looks for the closest matching sentence on each public page without calling an LLM, and marks blocked, PDF, dead, or unmatched links as such.
- **Clinical wording:** compares the user's question with a clinical phrasing to see whether the answer, cited sources, readability, and ask-a-doctor reminders change.

## Files

- `domains.py` and `domain_map.json`: institution-type labels for 229 domains and the Gini index.
- `quote_check.py`: fetches public HTML pages, matches sentences to claims, and records link status.
- `readability.py`: English Flesch Reading Ease and Flesch-Kincaid Grade Level.
- `scenarios.json`: ten question scenarios written with a physician (patient, clinical, and doctor wording).
- `pipeline.py`: connects these checks to the shared interface and keeps `credibility()` and `review()` working with `sources.csv` and `tests/test_app.py`.

Set `MAGPIE_OFFLINE=1` to skip fetching web pages during offline tests.
