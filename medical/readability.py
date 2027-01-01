"""Plain English readability scoring (no extra libraries needed).

Uses the two classic formulas based only on sentence length and syllables:
- Flesch Reading Ease: higher means easier (90-100 very easy, 60-70 plain, under 30 college/graduate).
- Flesch-Kincaid Grade Level: rough US school grade needed to follow the text.

For reference, Andrikyan et al. (2025) found a mean Flesch Reading Ease of 37.2
in Copilot drug-information answers (hard to read for most patients).
"""

import re

CITATIONS = re.compile(r"\[\[\d+\.\d+\]\]")
MARKDOWN_LINK = re.compile(r"\[([^\]]+)\]\([^)]+\)")
MARKDOWN_NOISE = re.compile(r"[#*_`>]")
SENTENCE_END = re.compile(r"[.!?]+(?:\s|$)")
WORDS = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")


def clean_text(text):
    """Strip citation markers and markdown symbols before counting."""
    text = CITATIONS.sub("", text or "")
    text = MARKDOWN_LINK.sub(r"\1", text)
    text = MARKDOWN_NOISE.sub(" ", text)
    return " ".join(text.split())


def count_syllables(word):
    """Estimate English syllable count with a standard vowel-group rule."""
    w = re.sub(r"[^a-z]", "", word.lower())
    if not w:
        return 0
    if len(w) <= 3:
        return 1
    w = re.sub(r"(?:[^laeiouy]es|ed|[^laeiouy]e)$", "", w)
    w = re.sub(r"^y", "", w)
    groups = re.findall(r"[aeiouy]{1,2}", w)
    return max(1, len(groups))


def score_english(text):
    """Return reading ease, grade level, plain label, and counts."""
    plain = clean_text(text)
    words = WORDS.findall(plain)
    if not words:
        return {"ease": None, "grade": None, "label": "Unknown", "words": 0, "sentences": 0}
    sentences = max(1, len(SENTENCE_END.findall(plain)))
    syllables = sum(count_syllables(w) for w in words)
    wps = len(words) / sentences
    spw = syllables / len(words)
    ease = round(max(0.0, min(100.0, 206.835 - 1.015 * wps - 84.6 * spw)), 1)
    grade = round(max(0.0, 0.39 * wps + 11.8 * spw - 15.59), 1)
    if grade <= 7.5:
        label = "Easy"
    elif grade <= 10.5:
        label = "Moderate"
    else:
        label = "Hard"
    return {"ease": ease, "grade": grade, "label": label, "words": len(words), "sentences": sentences}
