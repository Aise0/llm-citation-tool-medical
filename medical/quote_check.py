"""Zero-LLM verbatim quote extractor and link-status checker for cited medical URLs.

Uses Python stdlib HTMLParser + IDF-weighted lexical overlap against the claim text.
Returns open status labels:
  - 'ok':       matching verbatim sentence extracted from public HTML
  - 'provided': quote supplied directly by the model/API
  - 'blocked':  HTTP 403/429, bot wall, network error, or timeout
  - 'pdf':      PDF document (not auto-parsed)
  - 'dead':     HTTP 404/410 or unresolved redirect URL
  - 'no_match': page opened, but no single sentence matched strongly enough
"""

import html
import math
import re
import ssl
import urllib.error
import urllib.request
from collections import Counter
from html.parser import HTMLParser

try:
    import certifi
    SSL_CTX = ssl.create_default_context(cafile=certifi.where())
except Exception:
    SSL_CTX = ssl.create_default_context()

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}

STOPWORDS = {
    "the", "and", "for", "that", "this", "with", "from", "are", "was", "were",
    "have", "has", "had", "not", "but", "can", "may", "might", "will", "would",
    "should", "could", "also", "such", "than", "then", "when", "where", "which",
    "who", "what", "why", "how", "more", "most", "some", "many", "much", "other",
    "into", "over", "under", "about", "after", "before", "between", "through",
    "during", "without", "within", "there", "their", "they", "them", "these",
    "those", "been", "being", "both", "each", "only", "very", "used", "using",
    "use", "its", "your", "you", "our", "all", "any", "one", "two", "per",
}

BOILERPLATE_RE = re.compile(
    r"cookie|privacy policy|terms of use|all rights reserved|sign up|subscribe|"
    r"newsletter|javascript|enable js|copyright ©|accept all|manage preferences|"
    r"skip to main|toggle navigation|breadcrumb",
    re.I,
)
SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
WORD_RE = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9\-/\.%]*")
MARKER_RE = re.compile(r"\[\[\d+\.\d+\]\]")
MD_STRIP_RE = re.compile(r"\*\*|\*|`|#+")

STATUS_LABELS = {
    "ok": "Quote matched",
    "provided": "Quote provided by model",
    "blocked": "Automated reading blocked",
    "pdf": "PDF (open directly)",
    "dead": "Link unreachable",
    "no_match": "Opened, no single matching sentence",
}


class TextExtractor(HTMLParser):
    SKIP_TAGS = {"script", "style", "noscript", "svg", "nav", "footer", "aside", "form", "button"}
    BLOCK_TAGS = {"p", "li", "h1", "h2", "h3", "h4", "div", "section", "article", "td", "th", "blockquote", "br"}

    def __init__(self):
        super().__init__()
        self.skip_depth = 0
        self.chunks = []

    def handle_starttag(self, tag, attrs):
        t = tag.lower()
        if t in self.SKIP_TAGS:
            self.skip_depth += 1
        elif t in self.BLOCK_TAGS and self.skip_depth == 0:
            self.chunks.append("\n")

    def handle_endtag(self, tag):
        t = tag.lower()
        if t in self.SKIP_TAGS and self.skip_depth > 0:
            self.skip_depth -= 1
        elif t in self.BLOCK_TAGS and self.skip_depth == 0:
            self.chunks.append("\n")

    def handle_data(self, data):
        if self.skip_depth == 0 and data.strip():
            self.chunks.append(data)

    def get_sentences(self):
        raw = html.unescape("".join(self.chunks))
        sents = []
        seen = set()
        for para in re.split(r"\n+", raw):
            para = re.sub(r"\s+", " ", para).strip()
            if len(para) < 35:
                continue
            for s in SENT_SPLIT_RE.split(para):
                s = s.strip()
                if 42 <= len(s) <= 320 and not BOILERPLATE_RE.search(s):
                    key = s.lower()
                    if key not in seen:
                        seen.add(key)
                        sents.append(s)
        return sents


def tokens(text):
    out = set()
    for w in WORD_RE.findall((text or "").lower()):
        w = w.strip(".-/")
        if len(w) >= 3 and w not in STOPWORDS:
            out.add(w)
        elif re.match(r"^\d+%?$", w):
            out.add(w)
    return out


def fetch_page(url, timeout=6):
    """Fetch public HTML text and return (status, sentences)."""
    if not url:
        return "dead", []
    if url.lower().split("?")[0].endswith(".pdf"):
        return "pdf", []
    if "vertexaisearch.cloud.google.com/grounding-api-redirect/" in url:
        return "dead", []
    req = urllib.request.Request(url, headers=HEADERS, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout, context=SSL_CTX) as resp:
            ctype = (resp.headers.get("Content-Type") or "").lower()
            if "pdf" in ctype:
                return "pdf", []
            if "html" not in ctype and "text" not in ctype and ctype:
                return "blocked", []
            data = resp.read(700_000)
            m = re.search(r"charset=([\w\-]+)", ctype)
            charset = m.group(1) if m else "utf-8"
            parser = TextExtractor()
            parser.feed(data.decode(charset, errors="ignore"))
            sents = parser.get_sentences()
            if not sents:
                return "no_match", []
            return "ok", sents
    except urllib.error.HTTPError as e:
        if e.code in (404, 410):
            return "dead", []
        return "blocked", []
    except Exception:
        return "blocked", []


def best_quote(claim_texts, sents):
    """Pick the single sentence with strongest IDF-weighted overlap with claim_texts."""
    if not sents or not claim_texts:
        return "", 0.0
    claim_toks = set()
    for ct in claim_texts:
        cleaned = MARKER_RE.sub(" ", MD_STRIP_RE.sub(" ", ct))
        claim_toks |= tokens(cleaned)
    if not claim_toks:
        return "", 0.0

    df = Counter()
    sent_tok_list = []
    for s in sents:
        ts = tokens(s)
        sent_tok_list.append(ts)
        for t in ts:
            df[t] += 1
    n_s = len(sents)
    best_s = ""
    best_score = 0.0
    best_shared = 0
    for s, ts in zip(sents, sent_tok_list):
        shared = claim_toks & ts
        if len(shared) < 2:
            continue
        idf_sum = sum(math.log(1 + n_s / (1 + df[t])) for t in shared)
        num_bonus = sum(0.8 for t in shared if re.search(r"\d", t))
        norm = math.sqrt(max(len(ts), 6))
        score = (idf_sum + num_bonus) / norm
        if s.endswith("."):
            score *= 1.08
        if score > best_score:
            best_score = score
            best_s = s
            best_shared = len(shared)

    if best_shared < 3 and best_score < 2.1:
        return "", round(best_score, 2)
    return best_s, round(best_score, 2)


def match_page_quote(claim_text, page, fetch=True):
    """Return (status, quote) for a cited page without calling any LLM."""
    existing = (page.get("quote") or "").strip()
    if existing:
        return "provided", existing
    if not fetch:
        return "no_match", ""
    status, sents = fetch_page(page.get("url", ""))
    if status != "ok":
        return status, ""
    quote, _ = best_quote([claim_text], sents)
    if not quote:
        return "no_match", ""
    return "ok", quote
