"""Serve the 60 saved English medical evaluation runs (30 DeepSeek V4.1 Flash + 30 Gemini 3.8 Flash)
through Magpie's exact answer/steps contract without requiring any API key.
"""

import json
import re
from collections import Counter
from pathlib import Path
from urllib.parse import unquote

from llm import show
from llm.citations import clean_url, number_citations, quote_link
from medical.domains import INSTITUTION_LABELS, classify_domain, gini_index, normalize_domain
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
WHERE_LABELS = {
    "inline": "in text",
    "meta": "from search",
    "both": "in text + search",
}
SUBDOMAIN_NAMES = {
    "pubmed.ncbi.nlm.nih.gov": "PubMed (NCBI)",
    "pmc.ncbi.nlm.nih.gov": "PubMed Central (PMC)",
    "ncbi.nlm.nih.gov": "NCBI (Bookshelf / NIH)",
    "nccih.nih.gov": "NCCIH (NIH)",
    "ods.od.nih.gov": "NIH Office of Dietary Supplements",
    "dailymed.nlm.nih.gov": "DailyMed (NLM)",
    "medlineplus.gov": "MedlinePlus (NLM)",
    "newsroom.clevelandclinic.org": "Cleveland Clinic Newsroom",
    "health.harvard.edu": "Harvard Health",
    "unresolved": "Unresolved redirect",
}


def load_saved():
    global _CACHE
    if _CACHE is None:
        _CACHE = json.loads(SAVED_PATH.read_text(encoding="utf-8")) if SAVED_PATH.exists() else {"swaps": {}, "runs": {}}
    return _CACHE


def swaps_for(scenario_id):
    return load_saved().get("swaps", {}).get(str(scenario_id), [])


def _norm_url_key(url):
    return unquote(url or "").rstrip(".,;:!?")


def _build_lookup(qmap, citations):
    """Map exact, cleaned, and decoded URL forms back to canonical citation/quote entries."""
    by_exact = {}
    by_clean = {}
    by_norm = {}
    for c in citations:
        u = c.get("url") or ""
        if not u:
            continue
        rec = (u, c, qmap.get(u, {}))
        by_exact[u] = rec
        by_clean[clean_url(u)] = rec
        by_norm[_norm_url_key(u)] = rec
    for u, q in qmap.items():
        if u not in by_exact:
            rec = (u, {"url": u}, q)
            by_exact[u] = rec
            by_clean.setdefault(clean_url(u), rec)
            by_norm.setdefault(_norm_url_key(u), rec)

    def lookup(url):
        if url in by_exact:
            return by_exact[url]
        cu = clean_url(url)
        if cu in by_clean:
            return by_clean[cu]
        nu = _norm_url_key(url)
        if nu in by_norm:
            return by_norm[nu]
        # Handle truncated parenthesis URLs from upstream regex logs (e.g. ajkd.org/...(26 vs full ...(26)00727-4/pdf)
        for raw_u, rec in by_exact.items():
            if len(raw_u) > 25 and _norm_url_key(raw_u) and nu.startswith(_norm_url_key(raw_u)):
                return (url, rec[1], rec[2])
        return (url, {}, {})

    return lookup


def _host_key(url, cit_meta):
    if cit_meta.get("unresolved") or "vertexaisearch.cloud.google.com" in (url or ""):
        return "unresolved"
    return normalize_domain(url) or cit_meta.get("domain") or "unknown"


def _display_name(host):
    if host in SUBDOMAIN_NAMES:
        return SUBDOMAIN_NAMES[host]
    n = name_of(host)
    if n and n != host:
        return n
    return host


def _http_label(status_code):
    if status_code:
        return f"HTTP {status_code}"
    return "timeout"


def _page_note(status, http_status, where):
    w_lbl = WHERE_LABELS.get(where, "")
    if status == "ok":
        s_lbl = "quote matched"
    elif status == "provided":
        s_lbl = "quote provided"
    elif status == "blocked":
        s_lbl = f"blocked ({_http_label(http_status)})" if http_status else "blocked"
    elif status == "pdf":
        s_lbl = "PDF"
    elif status == "dead":
        s_lbl = f"unreachable ({_http_label(http_status)})"
    else:
        s_lbl = "no matching sentence"
    parts = [p for p in (w_lbl, s_lbl) if p]
    return " · ".join(parts)


def _format_about(type_label, page_infos):
    if not page_infos:
        return f"{type_label}."
    if len(page_infos) == 1:
        p = page_infos[0]
        if p.get("unresolved"):
            return f"Unresolved Google Search redirect · {_page_note(p['status'], p['http_status'], p['where'])}."
        return f"{type_label} · {_page_note(p['status'], p['http_status'], p['where'])}."
    sc = Counter(p["status"] for p in page_infos)
    wc = Counter(p["where"] for p in page_infos)
    w_parts = [f"{WHERE_LABELS.get(k, k)}: {v}" for k, v in wc.items() if k in WHERE_LABELS]
    s_parts = []
    for key, label in (("ok", "matched"), ("provided", "provided"), ("blocked", "blocked"),
                       ("pdf", "PDF"), ("dead", "unreachable"), ("no_match", "no match")):
        if sc.get(key):
            s_parts.append(f"{sc[key]} {label}")
    extras = [f"{len(page_infos)} pages"]
    if w_parts:
        extras.append(", ".join(w_parts))
    if s_parts:
        extras.append(", ".join(s_parts))
    return f"{type_label} · {' · '.join(extras)}."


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
    raw_citations = entry.get("citations", [])
    lookup = _build_lookup(qmap, raw_citations)

    # Number inline citations using Magpie's shared helper (keeps llm/citations.py untouched).
    reply = {
        "text": raw_text,
        "citations": [
            {"url": c["url"], "title": c.get("title", ""), "quote": ""}
            for c in raw_citations
            if c.get("url")
        ],
        "titles": {},
    }
    text, inline_sources = number_citations(reply)

    # Regroup by full hostname (so pmc.ncbi.nlm.nih.gov and nccih.nih.gov stay separate)
    # and append all remaining search-metadata (grounding) citations dropped by number_citations().
    grouped = []
    host_to_idx = {}
    url_to_pos = {}
    old_to_new = {}
    cited_counts = Counter()

    def add_page(url, title="", old_s_cited=0):
        canon_url, cit_meta, qinfo = lookup(url)
        unresolved = bool(cit_meta.get("unresolved") or qinfo.get("unresolved")
                          or "vertexaisearch.cloud.google.com" in (canon_url or ""))
        host = _host_key(canon_url, cit_meta)
        if canon_url in url_to_pos:
            return url_to_pos[canon_url]
        if host not in host_to_idx:
            host_to_idx[host] = len(grouped)
            grouped.append({"id": host, "cited": 0, "pages": []})
        s_idx = host_to_idx[host]
        page_title = title or cit_meta.get("title") or ("Unresolved redirect" if unresolved else host)
        st = qinfo.get("status", "dead" if unresolved else "no_match")
        qt = qinfo.get("quote", "")
        http_status = qinfo.get("http_status", cit_meta.get("http_status", 0))
        reachable = qinfo.get("reachable", cit_meta.get("reachable", st != "dead"))
        where = qinfo.get("where", cit_meta.get("where", "inline"))
        page = {
            "url": canon_url,
            "title": page_title,
            "quote": qt if st == "ok" else "",
            "status": st,
            "http_status": http_status,
            "reachable": bool(reachable),
            "where": where,
            "unresolved": unresolved,
        }
        page["link"] = quote_link(page) if page["quote"] else canon_url
        page["readable"] = False if unresolved else is_readable(page, "en")
        grouped[s_idx]["pages"].append(page)
        p_idx = len(grouped[s_idx]["pages"]) - 1
        url_to_pos[canon_url] = (s_idx + 1, p_idx + 1)
        return url_to_pos[canon_url]

    for old_s_idx, src in enumerate(inline_sources, 1):
        for old_p_idx, page in enumerate(src["pages"], 1):
            new_s, new_p = add_page(page["url"], page.get("title", ""))
            old_to_new[(old_s_idx, old_p_idx)] = (new_s, new_p)

    # Renumber inline [[s.p]] markers cleanly and count citations per regrouped host.
    def _renum(match):
        key = (int(match.group(1)), int(match.group(2)))
        ns, np = old_to_new.get(key, key)
        cited_counts[ns] += 1
        return f"[[{ns}.{np}]]"

    text = re.sub(r"\[\[(\d+)\.(\d+)\]\]", _renum, text)

    # Append any citation from saved_runs.json (e.g., Gemini Google Search grounding chunks)
    # that did not appear as an inline link in the answer text.
    norm_seen = {_norm_url_key(u) for u in url_to_pos}
    for c in raw_citations:
        u = c.get("url")
        if not u:
            continue
        nu = _norm_url_key(u)
        if len(u) > 25 and any(existing != nu and existing.startswith(nu) for existing in norm_seen):
            continue
        add_page(u, c.get("title", ""))
        norm_seen.add(nu)

    sources = []
    for idx, s in enumerate(grouped, 1):
        s["cited"] = cited_counts.get(idx, 0)
        first_url = s["pages"][0]["url"] if s["pages"] else s["id"]
        has_unresolved = any(p.get("unresolved") for p in s["pages"])
        domain_type = "commercial_other" if has_unresolved and s["id"] == "unresolved" else classify_domain(first_url)
        statuses = [p["status"] for p in s["pages"]]
        type_label = INSTITUTION_LABELS[domain_type]
        s.update(
            name=_display_name(s["id"]),
            group=domain_type,
            credible=credibility(s["id"]) if not has_unresolved else None,
            about=_format_about(type_label, s["pages"]),
        )
        # Keep page titles informative when a host holds multiple pages with mixed statuses.
        if len(s["pages"]) > 1:
            for p in s["pages"]:
                p_note = _page_note(p["status"], p["http_status"], p["where"])
                if p_note and f"({p_note})" not in p["title"]:
                    p["title"] = f"{p['title']} ({p_note})"
        if has_unresolved:
            code = next((p["http_status"] for p in s["pages"] if p.get("unresolved")), 0)
            s["flag"] = f"Google Search redirect could not be resolved ({_http_label(code)})."
        elif statuses and all(st == "dead" for st in statuses):
            codes = sorted({p["http_status"] for p in s["pages"]})
            detail = ", ".join(_http_label(c) for c in codes) if codes else "unreachable"
            s["flag"] = f"This link could not be reached ({detail})."
        elif statuses and any(st == "dead" for st in statuses):
            dead_codes = sorted({p["http_status"] for p in s["pages"] if p["status"] == "dead"})
            detail = ", ".join(_http_label(c) for c in dead_codes)
            s["flag"] = f"Some links could not be reached ({detail})."
        elif statuses and all(st == "blocked" for st in statuses):
            s["flag"] = "Automated reading blocked — open the link directly."
        sources.append(s)

    colors = {g["id"]: g for g in GROUPS}
    all_page_urls = [p["url"] for s in sources for p in s["pages"]]
    gini = gini_index(all_page_urls or [s["id"] for s in sources])
    matched = sum(1 for s in sources for p in s["pages"] if p.get("status") in ("ok", "provided"))
    prompts = build_prompt(question, question, "en", {})
    ans = finished(text, sources, "en", prompts, "")
    raw_metrics = entry.get("metrics") or {}
    if raw_metrics:
        ans["metrics"] = {
            **raw_metrics,
            "hosts": len(sources),
            "urls": len(all_page_urls),
        }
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
        show.step("Classified source types", f"{len(sources)} hosts · {len(all_page_urls)} URLs · Gini {gini:.2f}", "Medical rules",
                  [show.table(["Outlet", "Institution type", "Page"],
                              [[s["name"], {"text": colors[s["group"]]["label"], "color": colors[s["group"]]["color"]},
                                "\n".join(p["url"] for p in s["pages"])] for s in sources])]),
        show.step("Checked quotes and link status", f"{matched}/{len(all_page_urls)} URLs matched (no LLM)", "Quote matcher",
                  [show.table(["Outlet", "Link status", "Matched sentence"],
                              [[s["name"],
                                ", ".join(dict.fromkeys(STATUS_LABELS.get(p.get("status", "no_match"), "Unknown") for p in s["pages"])),
                                next((p["quote"] for p in s["pages"] if p.get("quote")), "–")] for s in sources])]),
    ]
    if raw_metrics:
        consult_lbl = (
            "Medical supervision note (manual check)" if raw_metrics.get("sup_note")
            else ("Consult reminder: yes (manual check)" if raw_metrics.get("consult") else "Consult reminder: none (manual check)")
        )
        steps.append(show.step(
            "Checked readability and safety note",
            f"Flesch {raw_metrics['ease']} · Grade {raw_metrics['grade']}",
            "Readability",
            [show.text(f"Flesch Reading Ease: {raw_metrics['ease']} (higher is easier; Copilot drug answers averaged 37.2). "
                       f"Flesch-Kincaid Grade Level: {raw_metrics['grade']} across {raw_metrics['words']} words. "
                       f"Elapsed: {raw_metrics['elapsed_s']}s · Output tokens: {raw_metrics['output_tokens']} · "
                       f"Thinking tokens: {raw_metrics['thinking_tokens']}. {consult_lbl}.")],
        ))
    else:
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
