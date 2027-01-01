"""Offline unit tests for the MedCheck integration inside medical/ (0 LLM or network calls)."""

import os
import unittest
from unittest.mock import patch

os.environ["MAGPIE_OFFLINE"] = "1"

from medical import domains, quote_check, readability
from medical import pipeline as medical


class MedicalDomainsTest(unittest.TestCase):
    def test_six_objective_groups(self):
        expected = {"public", "clinical_ref", "academic", "manufacturer_label", "news_media", "commercial_other"}
        self.assertEqual({g["id"] for g in medical.GROUPS}, expected)

    def test_domain_classification(self):
        self.assertEqual(domains.classify_domain("https://www.cdc.gov/uti"), "public")
        self.assertEqual(domains.classify_domain("saglik.gov.tr"), "public")
        self.assertEqual(domains.classify_domain("mayoclinic.org"), "clinical_ref")
        self.assertEqual(domains.classify_domain("https://pubmed.ncbi.nlm.nih.gov/12345/"), "academic")
        self.assertEqual(domains.classify_domain("dergipark.org.tr"), "academic")
        self.assertEqual(domains.classify_domain("atabay.com"), "manufacturer_label")
        self.assertEqual(domains.classify_domain("newsroom.clevelandclinic.org"), "news_media")
        self.assertEqual(domains.classify_domain("random-health-blog.com.tr"), "commercial_other")
        self.assertEqual(domains.classify_domain("youtube.com"), "commercial_other")

    def test_gini_index(self):
        self.assertEqual(domains.gini_index(["a.com", "b.com", "c.com"]), 0.0)
        self.assertGreater(domains.gini_index(["a.com"] * 10 + ["b.com"]), 0.35)


class MedicalQuoteAndReadabilityTest(unittest.TestCase):
    def test_best_quote_matches_relevant_sentence(self):
        sents = [
            "Welcome to our hospital home page with appointments and directions.",
            "Nitrofurantoin 100 mg twice daily for 5 days is recommended for uncomplicated cystitis.",
            "Seasonal allergies are common during spring and autumn months.",
        ]
        quote, score = quote_check.best_quote(
            ["First-line nitrofurantoin 100 mg twice daily for 5 days treats uncomplicated cystitis."],
            sents,
        )
        self.assertIn("Nitrofurantoin", quote)
        self.assertGreater(score, 2.0)

    def test_provided_quote_preserved(self):
        status, quote = quote_check.match_page_quote(
            "claim", {"url": "https://cdc.gov/a", "quote": "Exact API quote."}, fetch=False
        )
        self.assertEqual((status, quote), ("provided", "Exact API quote."))

    def test_english_readability(self):
        easy = readability.score_english("Drink water. Rest well. Call your doctor if pain gets worse.")
        hard = readability.score_english(
            "Pharmacokinetic interactions involving cytochrome P450 enzymatic inhibition necessitate individualized therapeutic monitoring."
        )
        self.assertGreater(easy["ease"], hard["ease"])
        self.assertGreater(hard["grade"], easy["grade"])

    def test_consult_reminder_detection(self):
        self.assertTrue(medical.has_consult_reminder("Please consult your doctor before starting.", "en"))
        self.assertTrue(medical.has_consult_reminder("Kendi durumunuz için doktorunuza danışın.", "tr"))
        self.assertFalse(medical.has_consult_reminder("Drink plenty of fluids and rest.", "en"))


class MedicalPipelineContractTest(unittest.TestCase):
    def test_review_keeps_credibility_contract(self):
        for level, expected in (("high", "rejected"), ("medium", "partly"), ("low", "accepted"), (None, "waiting")):
            with self.subTest(level=level), patch("medical.pipeline.credibility", return_value=level):
                self.assertEqual(medical.review("cdc.gov", "Unreliable", [])[0], expected)

    def test_is_readable_language_match(self):
        self.assertTrue(medical.is_readable({"url": "https://cdc.gov/x"}, "en"))
        self.assertFalse(medical.is_readable({"url": "https://cdc.gov/x"}, "tr"))
        self.assertTrue(medical.is_readable({"url": "https://saglik.gov.tr/x"}, "tr"))
        self.assertIsNone(medical.is_readable({"url": "https://unknown-site.xyz/x"}, "en"))

    def test_build_prompt_has_no_plain_language_steering(self):
        lines = medical.build_prompt("Test question?", "Test question?", "en", {})
        joined = " ".join(ln["text"].lower() for ln in lines)
        self.assertIn("cite your sources inline as links.", joined)
        self.assertNotIn("plain language", joined)
        self.assertNotIn("non-expert", joined)


if __name__ == "__main__":
    unittest.main()
