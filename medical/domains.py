"""Objective medical domain classification and domain-concentration (Gini) helper.

Uses the 6 objective institution types from MedCheck (no subjective quality tiers):
  - public:             Public / government health bodies
  - clinical_ref:       Hospital, medical society, or clinical reference
  - academic:           Academic, peer-reviewed, or research repositories
  - manufacturer_label: Drug label / manufacturer prescribing info
  - news_media:         Science news & hospital press releases
  - commercial_other:   Commercial & non-academic sites
"""

import json
from collections import Counter
from pathlib import Path

DOMAIN_MAP_PATH = Path(__file__).with_name("domain_map.json")
DOMAIN_MAP = json.loads(DOMAIN_MAP_PATH.read_text(encoding="utf-8")) if DOMAIN_MAP_PATH.exists() else {}

INSTITUTION_LABELS = {
    "public": "Public / gov",
    "clinical_ref": "Hospital / society",
    "academic": "Academic / research",
    "manufacturer_label": "Drug label",
    "news_media": "Science news",
    "commercial_other": "Commercial / other",
}

PUBLIC_SUFFIXES = (".gov", ".gov.tr", ".gov.uk", ".gov.au", ".govt.nz", ".nhs.uk", ".who.int")
PUBLIC_DOMAINS = {"who.int", "cdc.gov", "nih.gov", "medlineplus.gov", "nhs.uk", "saglik.gov.tr",
                  "hsgm.saglik.gov.tr", "titck.gov.tr"}

ACADEMIC_DOMAINS = {
    "pubmed.ncbi.nlm.nih.gov", "pmc.ncbi.nlm.nih.gov", "ncbi.nlm.nih.gov",
    "europepmc.org", "cochranelibrary.com", "cochrane.org", "bmj.com", "thelancet.com",
    "nejm.org", "jamanetwork.com", "nature.com", "sciencedirect.com",
    "academic.oup.com", "link.springer.com", "onlinelibrary.wiley.com", "mdpi.com",
    "dergipark.org.tr", "search.trdizin.gov.tr", "trdizin.gov.tr", "turkiyeklinikleri.com",
}

CLINICAL_REF_DOMAINS = {
    "mayoclinic.org", "clevelandclinic.org", "hopkinsmedicine.org",
    "aafp.org", "idsociety.org", "merckmanuals.com", "msdmanuals.com",
}

FREE_DOMAINS = {
    "who.int", "cdc.gov", "nih.gov", "ncbi.nlm.nih.gov", "pubmed.ncbi.nlm.nih.gov",
    "pmc.ncbi.nlm.nih.gov", "medlineplus.gov", "europepmc.org", "nhs.uk", "nice.org.uk",
    "saglik.gov.tr", "hsgm.saglik.gov.tr", "titck.gov.tr", "mayoclinic.org",
    "clevelandclinic.org", "hopkinsmedicine.org", "health.harvard.edu", "aafp.org",
    "idsociety.org", "wikipedia.org", "healthline.com", "webmd.com",
    "medicalnewstoday.com", "everydayhealth.com", "dergipark.org.tr", "trdizin.gov.tr",
}


def normalize_domain(domain_or_url):
    """Return a clean lowercase hostname without leading 'www.'."""
    text = (domain_or_url or "").strip().lower()
    if "://" in text:
        text = text.split("://", 1)[1]
    text = text.split("/", 1)[0].split("?", 1)[0].split("#", 1)[0]
    if text.startswith("www."):
        text = text[4:]
    return text


def classify_domain(domain_or_url):
    """Return one of the 6 objective institution-type IDs for a domain or URL."""
    d = normalize_domain(domain_or_url)
    if not d:
        return "commercial_other"
    if d in DOMAIN_MAP:
        return DOMAIN_MAP[d]
    if d.endswith(PUBLIC_SUFFIXES) or d in PUBLIC_DOMAINS:
        return "public"
    if d.endswith(".edu.tr") or d in ACADEMIC_DOMAINS:
        return "academic"
    if d in CLINICAL_REF_DOMAINS:
        return "clinical_ref"
    if d.endswith((".com", ".com.tr", ".net", ".net.tr", ".info", ".biz", ".online", ".site", ".blog")):
        return "commercial_other"
    return "clinical_ref"


def is_likely_free(domain_or_url):
    """Return True for known open/public sites, None when paywall status is unknown."""
    d = normalize_domain(domain_or_url)
    if not d:
        return None
    if d in FREE_DOMAINS or d.endswith(PUBLIC_SUFFIXES) or d.endswith(".edu.tr"):
        return True
    return None


def is_likely_turkish(domain_or_url):
    d = normalize_domain(domain_or_url)
    return d.endswith(".tr") or d in {"saglik.gov.tr", "hsgm.saglik.gov.tr", "titck.gov.tr",
                                       "dergipark.org.tr", "trdizin.gov.tr", "turkiyeklinikleri.com"}


def gini_index(domains):
    """Compute domain concentration Gini coefficient (0 = even spread, 1 = one domain)."""
    counts = sorted(Counter(normalize_domain(d) for d in domains if normalize_domain(d)).values())
    n = len(counts)
    total = sum(counts)
    if n <= 1 or total == 0:
        return 0.0
    weighted = sum((i + 1) * c for i, c in enumerate(counts))
    return round((2 * weighted) / (n * total) - (n + 1) / n, 2)
