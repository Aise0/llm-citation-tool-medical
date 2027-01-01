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


class SavedRunsParityTest(unittest.TestCase):
    def test_all_585_saved_citations_and_statuses_preserved(self):
        from collections import Counter
        from medical import saved

        total = 0
        counts = Counter()
        mixed_collapses = 0
        for mk in ("deepseek", "gemini"):
            for sid in range(1, 11):
                for mode in saved.MODE_KEYS:
                    res = saved.build_saved_response(mk, sid, mode)
                    for s in res["answer"]["sources"]:
                        page_types = {
                            ("commercial_other" if p.get("unresolved") else domains.classify_domain(p["url"]))
                            for p in s["pages"]
                        }
                        if len(page_types) > 1:
                            mixed_collapses += 1
                        for p in s["pages"]:
                            total += 1
                            counts[p["status"]] += 1
        self.assertEqual(total, 585)
        self.assertEqual(counts, Counter({"blocked": 203, "ok": 151, "no_match": 144, "pdf": 72, "dead": 15}))
        self.assertEqual(mixed_collapses, 0)

    def test_gemini_s1_and_s6_details(self):
        from medical import saved

        s1 = saved.build_saved_response("gemini", 1, "clinical_phrasing")
        s1_urls = [p["url"] for s in s1["answer"]["sources"] for p in s["pages"]]
        self.assertEqual(len(s1_urls), 10)
        self.assertTrue(any(p.get("where") == "meta" for s in s1["answer"]["sources"] for p in s["pages"]))

        s6 = saved.build_saved_response("gemini", 6, "clinical_phrasing")
        unres = [s for s in s6["answer"]["sources"] if s["id"] == "unresolved"]
        self.assertEqual(len(unres), 1)
        self.assertIn("could not be resolved", unres[0].get("flag", ""))
        self.assertIn("HTTP 404", unres[0].get("flag", ""))

    def test_saved_and_pipeline_use_medical_rules_label(self):
        from medical import saved

        res = saved.build_saved_response("deepseek", 1, "clinical_phrasing")
        by_labels = [st.get("by", "") for st in res["steps"]]
        self.assertIn("Medical rules", by_labels)
        self.assertNotIn("MedCheck rules", by_labels)
        self.assertIn("ease", res["answer"].get("metrics", {}))
        self.assertIn("grade", res["answer"].get("metrics", {}))
        self.assertEqual(res["answer"]["metrics"]["hosts"], len(res["answer"]["sources"]))


if __name__ == "__main__":
    unittest.main()
