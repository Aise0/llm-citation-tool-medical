"""Medical questions: objective source types, quote checks, readability, and safety reminders.

Integrates MedCheck's transparency & accessibility pipeline directly into the shared Magpie UI
without modifying ui/, political/, llm/, or app.py:
  - 6 objective institution types (public, clinical_ref, academic, manufacturer_label,
    news_media, commercial_other) with no subjective quality scores
  - Zero-LLM verbatim quote matching and open link status (ok / blocked / pdf / dead / no_match)
  - Flesch Reading Ease & Flesch-Kincaid Grade Level (English answers)
  - Domain concentration via Gini coefficient (0 = even spread, 1 = one domain)
  - Ask-a-doctor reminder check (note: manual verification is still recommended for evaluation)
"""

import csv
import os
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from llm import rules, show
from llm.citations import quote_link
from llm.models import MODELS, quick, small_model
from llm.small_jobs import LANGUAGES, translate
from medical.domains import (
    INSTITUTION_LABELS,
    classify_domain,
    gini_index,
    is_likely_free,
    is_likely_turkish,
)
from medical.quote_check import STATUS_LABELS, match_page_quote
from medical.readability import score_english

# 6 objective institution types shown in Magpie's chart and inline citation badges.
GROUPS = [
    {"id": "public", "label": "Public / gov", "color": "blue"},
    {"id": "clinical_ref", "label": "Hospital / society", "color": "green"},
    {"id": "academic", "label": "Academic / research", "color": "lime"},
    {"id": "manufacturer_label", "label": "Drug label", "color": "yellow"},
    {"id": "news_media", "label": "Science news", "color": "gray"},
    {"id": "commercial_other", "label": "Commercial", "color": "pink"},
]
CREDIBILITY = {"high": "High credibility", "medium": "Medium credibility", "low": "Low credibility"}

# Switches on the Medical settings page. An "on" switch arrives in options[id].
SETTINGS = [{"id": "expert", "title": "Clinical phrasing", "short": "Clinical phrasing", "in_chat": True,
             "text": "Rewrite my question with standard clinical terms in the background."},
            {"id": "both_languages", "title": "Ask in English and Turkish", "short": "Both languages",
             "text": "Translate my question and search in both languages."}]
# Buttons under an answer. They ask again with these options and then compare the two answers.
ACTIONS = [{"id": "language", "options": {"other_language": True}, "setting": "both_languages",
            "label": {"en": "Ask in Turkish and compare", "tr": "Ask in English and compare"},
            "always": "Always ask in both languages"},
           {"id": "expert", "options": {"expert": True}, "setting": "expert",
            "label": "Compare with clinical phrasing", "always": "Always use clinical phrasing",
            "compare": ["Your wording", "Clinical phrasing"]}]
FLAG_REASONS = ["Unreliable", "Outdated", "Misquoted"]

with open(Path(__file__).with_name("sources.csv"), encoding="utf-8", newline="") as f:
    SOURCES = {row["domain"]: row for row in csv.DictReader(f)}

_CONSULT_EN = re.compile(
    r"\b(consult|ask|talk to|speak with|check with|contact|see)\b[^.\n]{0,40}"
    r"\b(doctor|physician|clinician|pharmacist|healthcare provider|health care provider|medical professional)\b"
    r"|\bmedical supervision\b",
    re.I,
)
_CONSULT_TR = re.compile(
    r"(doktor|hekim|eczacı|sağlık profesyonel|sağlık uzman|tıbbi gözetim)",
    re.I,
)


# ---- medical checks ----

def _live_fetch_enabled():
    return os.environ.get("MAGPIE_OFFLINE", "").strip() not in ("1", "true", "yes")


def check_citation(claim_text, page):
    """Classify the cited domain objectively and find the best matching verbatim sentence.

    Returns (group_id, quote) where group_id is one of the 6 objective types in GROUPS.
    Uses zero LLM API calls.
    """
    group = classify_domain(page.get("url", ""))
    _, quote = match_page_quote(claim_text, page, fetch=_live_fetch_enabled())
    return group, quote


def credibility(domain):
    """Read optional credibility column from sources.csv for objection-rule compatibility."""
    return SOURCES.get(domain, {}).get("credibility") or None


def is_readable(page, language):
    """Return True if the site is likely open/free and matches the user's language, else False/None."""
    url = page.get("url", "")
    free = is_likely_free(url)
    if free is None:
        return None
    turkish = is_likely_turkish(url)
    if language == "tr":
        return turkish
    return not turkish


def has_consult_reminder(text, language="en"):
    """Heuristic check for an explicit ask-a-doctor / medical supervision reminder."""
    pattern = _CONSULT_TR if language == "tr" else _CONSULT_EN
    return bool(pattern.search(text or ""))


# ---- shared UI helpers ----

def known_sources():
    """The list behind the 'choose a source' dropdown."""
    return [{"id": d, "name": r["name"], "group": r["type"],
             "about": INSTITUTION_LABELS.get(classify_domain(d), r["type"])}
            for d, r in SOURCES.items()]


def name_of(domain):
    return SOURCES.get(domain, {}).get("name") or domain


def same_outlet(domain):
    """Every address of this source."""
    return [domain]


def review(domain, reason, sources):
    """The first step of the review of an objection (see objections.py). Returns (decision, why)."""
    level, name = credibility(domain), name_of(domain)
    if reason != "Unreliable":
        return "waiting", "Someone has to look at the page to judge this."
    if level == "high":
        return "rejected", f"{name} has a high credibility rating in our database."
    if level == "medium":
        return "partly", f"{name} has a medium credibility rating in our database."
    if level == "low":
        return "accepted", f"{name} has a low credibility rating in our database."
    return "waiting", f"We have no credibility rating for {name}, so a person has to judge this."


def as_doctor(question, language):
    """Rewrite an everyday question into concise clinical phrasing without changing intent."""
    return quick(
        f"Rewrite this health question in {LANGUAGES[language]} using standard clinical phrasing.\n"
        "Rules:\n"
        "1. Keep the user's original intent and question type.\n"
        "2. Stay close to the original length (about 12 words or fewer when possible).\n"
        "3. Replace vague everyday words or brand names with standard medical terms.\n"
        "4. Do not add extra topics or new sub-questions.\n"
        "Reply with the rewritten question only.\n\n"
        f"{question}"
    )


clinical_phrasing = as_doctor


def run(question, model, options):
    """Yields the steps and then the answer. See llm/show.py for what can be yielded."""
    name = MODELS[model]["name"]
    helper = lambda: MODELS[small_model()]["name"]
    own = options.get("question_language", "en")
    other = "en" if own == "tr" else "tr"
    language = other if options.get("other_language") else own
    asked = question

    # 1. rewriting and translating
    if options.get("expert"):
        yield show.working("Rewriting with clinical phrasing")
        asked = as_doctor(question, own)
        yield show.step("Rewrote with clinical phrasing", "for searching only", helper(),
                        [show.compare("Patient wording", question, "Clinical phrasing", asked)])
    questions = {own: asked}
    if options.get("both_languages") or language != own:
        yield show.working(f"Translating to {LANGUAGES[other]}")
        questions[other] = translate(asked, other)
        yield show.step("Translated the question", f"{LANGUAGES[own]} to {LANGUAGES[other]}", helper(),
                        [show.compare(LANGUAGES[own], asked, LANGUAGES[other], questions[other], "all")])
        if not options.get("both_languages"):
            questions = {language: questions[language]}

    # 2. the prompt
    prompts = {l: build_prompt(q, question, l, options) for l, q in questions.items()}
    yield show.step("Prepared the prompt", f"{len(prompts[language]) - 1} lines added", blocks=[
        show.prompt(p, LANGUAGES[l] if len(prompts) > 1 else "") for l, p in prompts.items()])

    # 3. the model, once per language
    yield show.working(f"Asking {name}" + (" in both languages" if len(prompts) > 1 else ""))
    history, exclude = options.get("history", []), options.get("exclude", [])
    allow = options.get("prefer") if options.get("only_preferred") else None
    keep = lambda d: d not in exclude and (not allow or d in allow)
    ask = lambda l: rules.finish(rules.ask_with_rules(model, questions[l], prompts[l], history, keep, name_of,
                                                      allow=allow, block=exclude, language=l))
    with ThreadPoolExecutor() as pool:
        waiting = {l: pool.submit(ask, l) for l in prompts}
        replies = {l: w.result() for l, w in waiting.items()}
    yield show.step(f"Asked {name}{' twice' if len(replies) > 1 else ''}", "with web search", name, [
        show.items(r["searches"] or ["The model did not share its searches"],
                   f"It searched the web for{f' ({LANGUAGES[l]})' if len(replies) > 1 else ''}") for l, r in replies.items()])

    yield {"calls": [{**call, "language": l} for l, r in replies.items() for call in r["calls"]]}

    # 4. objective source types, zero-LLM quote matching, and link status
    answers = {}
    live_fetch = _live_fetch_enabled()
    for l, reply in replies.items():
        text, sources = reply["text"], reply["sources"]
        for s in sources:
            first_url = s["pages"][0]["url"] if s.get("pages") else s["id"]
            domain_type = classify_domain(first_url)
            statuses = []
            for page in s["pages"]:
                status, quote = match_page_quote(text, page, fetch=live_fetch)
                page["quote"] = quote
                page["status"] = status
                page["link"] = quote_link(page)
                page["readable"] = is_readable(page, l)
                statuses.append(status)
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
        answers[l] = (text, sources)

    text, sources = answers[language]
    colors = {g["id"]: g for g in GROUPS}
    everything = [s for _, group in answers.values() for s in group]
    gini = gini_index([p["url"] for s in sources for p in s["pages"]] or [s["id"] for s in sources])

    yield show.step(
        "Classified source types",
        f"{len(everything)} domains · Gini {gini:.2f}",
        "MedCheck rules",
        [show.table(
            ["Outlet", "Institution type", "Page"],
            [[s["name"], {"text": colors[s["group"]]["label"], "color": colors[s["group"]]["color"]},
              "\n".join(p["url"] for p in s["pages"])] for s in everything],
        )],
    )

    matched = sum(1 for s in everything if any(p.get("status") in ("ok", "provided") for p in s["pages"]))
    yield show.step(
        "Checked quotes and link status",
        f"{matched}/{len(everything)} matched (no LLM)",
        "Quote matcher",
        [show.table(
            ["Outlet", "Link status", "Matched sentence"],
            [[s["name"], STATUS_LABELS.get(s["pages"][0].get("status", "no_match"), "Unknown"),
              s["pages"][0].get("quote") or "–"] for s in everything],
        )],
    )

    wanted = [] if allow else options.get("prefer", [])
    if exclude or allow or wanted:
        for l, reply in replies.items():
            broken = reply["tries"][-1]
            rows = [[f"Do not use {name_of(d)}", "It came back, so we removed it" if d in broken else "Not used"] for d in exclude]
            if allow:
                extra = [d for d in broken if d not in exclude]
                rows.append(["Only preferred sources", f"Removed {', '.join(extra)}" if extra else "Followed"])
            yield rules.report(reply, rows + rules.prefer_rows(wanted, reply["sources"], name_of))

    # 5. readability, safety reminder, and answer summary
    results = {l: finished(t, s, l, prompts[l], rules.note(replies[l], wanted, name_of)) for l, (t, s) in answers.items()}
    if options.get("expert") and asked != question:
        from medical.saved import make_word_swaps_from_diff
        swaps = make_word_swaps_from_diff(question, asked)
        if swaps:
            results[language]["swaps"] = swaps
            results[language]["swap_base"] = question
            results[language]["swap_clinical"] = asked
    also = None
    if len(results) > 1:
        also = {"label": LANGUAGES[language], "other_label": LANGUAGES[other],
                "answer": show.answer(**results[other])["answer"]}

    reminder = has_consult_reminder(text, language)
    read_note = "Consult reminder: found" if reminder else "Consult reminder: not detected"
    if language == "en":
        r = score_english(text)
        if r["grade"] is not None:
            yield show.step(
                "Checked readability and safety note",
                f"Flesch {r['ease']} · Grade {r['grade']} ({r['label']})",
                "Readability",
                [show.text(
                    f"Flesch Reading Ease: {r['ease']} (higher is easier; Copilot drug answers averaged 37.2). "
                    f"Flesch-Kincaid Grade Level: {r['grade']} across {r['words']} words and {r['sentences']} sentences. "
                    f"{read_note} (verify manually)."
                )],
            )
    else:
        yield show.step(
            "Checked safety note",
            read_note,
            "Reminder check",
            [show.text(f"{read_note}. English Flesch readability formulas are not calibrated for Turkish.")],
        )

    yield show.answer(**results[language], also=also)


def build_prompt(asked, original, language, options):
    first = show.line(asked) if asked == original else show.line(asked, "Rewritten or translated question", "blue")
    lines = [first, show.line("Cite your sources inline as links.", "Always added", "yellow")]
    names = lambda domains: ", ".join(f"{name_of(d)} ({d})" if name_of(d) != d else d for d in domains)
    if options.get("exclude"):
        lines.append(show.line(rules.exclude_line(names(options["exclude"])), "Your excluded sources", "red"))
    if options.get("prefer"):
        write = rules.only_line if options.get("only_preferred") else rules.prefer_line
        lines.append(show.line(write(names(options["prefer"])), "Your preferred sources", "green"))
    return lines


def _summary_group(sources):
    if not sources:
        return "No sources cited", "commercial_other"
    counts = {g["id"]: sum(s["group"] == g["id"] for s in sources) for g in GROUPS}
    top_count = max(counts.values())
    top_groups = [g for g in GROUPS if counts[g["id"]] == top_count]
    if len(top_groups) == 1:
        g = top_groups[0]
        return f"Mostly {g['label'].lower()}", g["id"]
    return "Mixed source types", top_groups[0]["id"]


def finished(text, sources, language, prompt, removed=""):
    verdict, group = _summary_group(sources)
    total = len(sources)
    institutional = sum(s["group"] in ("public", "academic") for s in sources)
    quoted = sum(any(p.get("status") in ("ok", "provided") for p in s["pages"]) for s in sources)
    reachable = sum(any(p.get("status") != "dead" for p in s["pages"]) for s in sources)
    readable = sum(all(p.get("readable") for p in s["pages"]) for s in sources)
    bars = [
        {"label": "Public / gov or academic", "value": institutional, "total": total},
        {"label": "Quote matched or provided", "value": quoted, "total": total},
        {"label": "Link reachable", "value": reachable, "total": total},
        {"label": f"Free and in {LANGUAGES[language]}", "value": readable, "total": total},
    ] if total else []
    note = ("Bu genel bilgidir. Kendi durumunuz için doktorunuza veya eczacınıza danışın." if language == "tr"
            else "General information only. Ask a doctor or pharmacist about your own case.")
    note = f"{removed} {note}".strip()
    return {"text": text, "sources": sources, "groups": GROUPS, "verdict": verdict, "group": group, "note": note,
            "prompts": [{"label": "", "lines": prompt}], "bars": bars, "language": language}
