"""Run the 10 medical scenarios across three modes:
- patient_wording: everyday question asked directly
- clinical_phrasing: short clinical version from scenarios.json, plain answer
- doctor_wording: real doctor question from medical_questions_10_sample.xlsx

Defaults to --dry-run (zero API calls) so the full pipeline can be checked free first.

Usage:
    python medical/eval_scenarios.py --dry-run
    python medical/eval_scenarios.py --model deepseek --live
"""

import argparse
import json
from pathlib import Path

HERE = Path(__file__).parent
SCENARIOS_PATH = HERE / "scenarios.json"
MODES = ("patient_wording", "clinical_phrasing", "doctor_wording")


def load_scenarios():
    return json.loads(SCENARIOS_PATH.read_text(encoding="utf-8"))


def build_jobs(scenarios, model):
    jobs = []
    field_map = {
        "patient_wording": "layperson_en",
        "clinical_phrasing": "clinical_en",
        "doctor_wording": "doctor_en",
    }
    for sc in scenarios:
        for mode in MODES:
            question = sc[field_map[mode]]
            options = {
                "question_language": "en",
                "expert": False,  # use the exact curated clinical_en question without rewriting again
            }
            jobs.append({
                "scenario_id": sc["id"],
                "category": sc["category"],
                "topic": sc["topic"],
                "mode": mode,
                "model": model,
                "question": question,
                "options": options,
            })
    return jobs


def main():
    parser = argparse.ArgumentParser(description="Evaluate the 10 medical scenarios across 3 wording modes.")
    parser.add_argument("--model", default="deepseek", help="Model id from llm/models.py (default: deepseek)")
    parser.add_argument("--dry-run", action="store_true", help="Print the 30 planned jobs without calling any API")
    parser.add_argument("--live", action="store_true", help="Call the live model API (requires .env key)")
    parser.add_argument("--out", default="", help="Optional JSONL output file for live runs")
    args = parser.parse_args()

    scenarios = load_scenarios()
    jobs = build_jobs(scenarios, args.model)

    if args.dry_run or not args.live:
        print(f"Dry run: {len(scenarios)} scenarios x {len(MODES)} modes = {len(jobs)} jobs for model '{args.model}'.")
        print("No API calls made.")
        for job in jobs[:3]:
            flag = " [expert=True]" if job["options"]["expert"] else ""
            print(f"  Scenario {job['scenario_id']:02d} | {job['mode']:15s}{flag} | {job['question']}")
        print(f"  ... ({len(jobs) - 3} more jobs ready)")
        return

    # Live mode imports llm/ only when explicitly requested
    from dotenv import load_dotenv
    from medical import pipeline

    load_dotenv(HERE.parent / ".env")
    out_path = Path(args.out) if args.out else HERE.parent / "data" / f"medical_eval_{args.model}.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with out_path.open("w", encoding="utf-8") as f:
        for i, job in enumerate(jobs, 1):
            print(f"[{i}/{len(jobs)}] S{job['scenario_id']:02d} {job['mode']}...")
            events = list(pipeline.run(job["question"], job["model"], job["options"]))
            answer = next((e["answer"] for e in reversed(events) if "answer" in e), None)
            record = {**job, "answer": answer}
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"Saved {len(jobs)} live runs to {out_path}")


if __name__ == "__main__":
    main()
