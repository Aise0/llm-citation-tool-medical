"""Serve the 60 saved English medical evaluation runs (30 DeepSeek V4.1 Flash + 30 Gemini 3.8 Flash)
through Magpie's exact answer/steps contract without requiring any API key.
"""

import json
import re
from pathlib import Path

from llm import show
from llm.citations import number_citations, quote_link
from medical.domains import INSTITUTION_LABELS, classify_domain, gini_index
from medical.pipeline import (
    GROUPS,
    build_prompt,
    credibility,
    finished,
    has_consult_reminder,
    is_readable,
    name_of,
)
from medical.quote_check import STATUS_LABELS
from medical.readability import score_english

SAVED_PATH = Path(__file__).with_name("saved_runs.json")
_CACHE = None

MODEL_LABELS = {
    "deepseek": ("DeepSeek V4.1 Flash", "DeepSeek"),
    "gemini": ("Gemini 3.8 Flash", "Google Search"),
}
MODE_KEYS = ("patient_wording", "clinical_phrasing", "doctor_wording")


def load_saved():
    global _CACHE
    if _CACHE is None:
        _CACHE = json.loads(SAVED_PATH.read_text(encoding="utf-8")) if SAVED_PATH.exists() else {"swaps": {}, "runs": {}}
    return _CACHE


def swaps_for(scenario_id):
    return load_saved().get("swaps", {}).get(str(scenario_id), [])


def build_saved_response(model_key="deepseek", scenario_id=1, mode="patient_wording"):
    """Build a complete Magpie-compatible {question, model, kind, language, steps, answer, swaps} object."""
    data = load_saved()
    if model_key not in ("deepseek", "gemini"):
        model_key = "deepseek"
    sid = str(scenario_id)
    if sid not in data.get("runs", {}).get(model_key, {}):
        raise ValueError(f"Saved scenario {scenario_id} not found for {model_key}.")
    if mode not in MODE_KEYS:
        mode = "patient_wording"

    entry = data["runs"][model_key][sid][mode]
    m_name, _ = MODEL_LABELS[model_key]
    question = entry["question"]
    raw_text = entry["text"]
    qmap = entry.get("quotes", {})

    # Format as reply compatible with llm.citations.number_citations()
    raw_cits = [
        {"url": c["url"], "title": c.get("title", ""), "quote": ""}
        for c in entry.get("citations", [])
        if c.get("url")
    ]
    reply = {"text": raw_text, "citations": raw_cits, "titles": {}}
    text, sources = number_citations(reply)

    for s in sources:
        first_url = s["pages"][0]["url"] if s.get("pages") else s["id"]
        domain_type = classify_domain(first_url)
        statuses = []
        for page in s["pages"]:
            info = qmap.get(page["url"], {})
            st = info.get("status", "no_match")
            qt = info.get("quote", "")
            page["quote"] = qt if st == "ok" else ""
            page["status"] = st
            page["link"] = quote_link(page)
            page["readable"] = is_readable(page, "en")
            statuses.append(st)
        type_label = INSTITUTION_LABELS[domain_type]
        status_note = STATUS_LABELS.get(statuses[0], "") if statuses else ""
        s.update(
            name=name_of(s["id"]),
            group=domain_type,
            credible=credibility(s["id"]),
            about=f"{type_label}. {status_note}." if status_note else f"{type_label}.",
        )
        if statuses and all(st == "dead" for st in statuses):
            s["flag"] = "This link could not be reached."
        elif statuses and all(st == "blocked" for st in statuses):
            s["flag"] = "Automated reading blocked — open the link directly."

    colors = {g["id"]: g for g in GROUPS}
    gini = gini_index([p["url"] for s in sources for p in s["pages"]] or [s["id"] for s in sources])
    matched = sum(1 for s in sources if any(p.get("status") in ("ok", "provided") for p in s["pages"]))
    prompts = build_prompt(question, question, "en", {})
    ans = finished(text, sources, "en", prompts, "")
    swaps = swaps_for(sid) if mode == "clinical_phrasing" else []
    if swaps:
        ans["swaps"] = swaps
        ans["swap_base"] = data["runs"][model_key][sid]["patient_wording"]["question"]
        ans["swap_clinical"] = question
    ans["saved_meta"] = {"model": model_key, "scenario": int(sid), "mode": mode}

    steps = [
        show.step("Loaded saved run", f"Scenario {sid} · {mode.replace('_', ' ')}", m_name,
                  [show.text(f"Saved evaluation run from {m_name} (no API call made).")]),
        show.step("Prepared the prompt", "1 line added", blocks=[show.prompt(prompts)]),
        show.step(f"Asked {m_name}", "saved web search", m_name,
                  [show.items(entry.get("searches") or ["Saved run (search log unavailable)"], "Searches recorded")]),
        show.step("Classified source types", f"{len(sources)} domains · Gini {gini:.2f}", "MedCheck rules",
                  [show.table(["Outlet", "Institution type", "Page"],
                              [[s["name"], {"text": colors[s["group"]]["label"], "color": colors[s["group"]]["color"]},
                                "\n".join(p["url"] for p in s["pages"])] for s in sources])]),
        show.step("Checked quotes and link status", f"{matched}/{len(sources)} matched (no LLM)", "Quote matcher",
                  [show.table(["Outlet", "Link status", "Matched sentence"],
                              [[s["name"], STATUS_LABELS.get(s["pages"][0].get("status", "no_match"), "Unknown"),
                                s["pages"][0].get("quote") or "–"] for s in sources])]),
    ]
    r = score_english(text)
    reminder = has_consult_reminder(text, "en")
    read_note = "Consult reminder: found" if reminder else "Consult reminder: not detected"
    if r["grade"] is not None:
        steps.append(show.step(
            "Checked readability and safety note",
            f"Flesch {r['ease']} · Grade {r['grade']} ({r['label']})",
            "Readability",
            [show.text(f"Flesch Reading Ease: {r['ease']} (higher is easier; Copilot drug answers averaged 37.2). "
                       f"Flesch-Kincaid Grade Level: {r['grade']} across {r['words']} words and {r['sentences']} sentences. "
                       f"{read_note} (verify manually).")],
        ))

    return {
        "question": question,
        "model": model_key,
        "model_label": m_name,
        "kind": "medical",
        "language": "en",
        "steps": [s["step"] for s in steps],
        "answer": ans,
        "swaps": swaps,
    }


def make_word_swaps_from_diff(orig_q, clin_q):
    """Lightweight fallback word-swap hints when comparing a live rewrite outside the 10 scenarios."""
    ow = re.findall(r"[A-Za-z0-9']+", orig_q or "")
    cw = re.findall(r"[A-Za-z0-9']+", clin_q or "")
    oset = {w.lower() for w in ow}
    cset = {w.lower() for w in cw}
    removed = [w for w in ow if w.lower() not in cset and len(w) > 3]
    added = [w for w in cw if w.lower() not in oset and len(w) > 3]
    pairs = []
    for a, b in zip(removed[:3], added[:3]):
        pairs.append([a, b, "clinical terminology"])
    return pairs
