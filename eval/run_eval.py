"""Run the question set through the service and print the score.

    python -m eval.run_eval               # full run (needs LLM_API_KEY)
    python -m eval.run_eval --check-gold  # sanity check: gold SQL runs and matches itself, no LLM
"""
import argparse
import json
import time
from pathlib import Path

import yaml

from app.guard import run_readonly
from eval.compare import compare

HERE = Path(__file__).resolve().parent


def grade(q: dict, res: dict) -> tuple[bool, str]:
    kind = q.get("type", "sql")
    if kind == "refuse":
        return (True, "refused") if res["refused"] else (False, f"NOT refused, ran: {res['sql']}")
    if res["refused"]:
        return False, f"wrongly refused: {res.get('error') or res.get('assumption')}"
    if res["error"]:
        return False, res["error"]
    if kind == "vague":
        ok = bool(res["assumption"]) and res["row_count"] > 0
        return ok, f"assumption: {res['assumption']}" if ok else "no assumption stated"
    gold_cols, gold_rows, _ = run_readonly(q["gold"], row_cap=10_000)
    return compare(gold_rows, res["rows"], ordered=q.get("ordered", False),
                   match_cols=q.get("match_cols"), subset=q.get("subset", False),
                   expected_rows=q.get("expected_rows"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check-gold", action="store_true", help="validate gold SQL without calling the LLM")
    ap.add_argument("--only", type=int, nargs="*", help="run only these question ids")
    ap.add_argument("--sleep", type=float, default=0.0, help="pause between questions (free-tier rate limits)")
    args = ap.parse_args()

    questions = yaml.safe_load(open(HERE / "questions.yaml"))
    if args.only:
        questions = [q for q in questions if q["id"] in args.only]

    if args.check_gold:
        for q in questions:
            if "gold" not in q:
                continue
            _, rows, _ = run_readonly(q["gold"], row_cap=10_000)
            pred = rows[: q.get("expected_rows") or 1] if q.get("subset") else rows
            ok, why = compare(rows, pred,
                              ordered=q.get("ordered", False), match_cols=q.get("match_cols"),
                              subset=q.get("subset", False), expected_rows=q.get("expected_rows"))
            print(f"[{'OK ' if ok else 'BAD'}] Q{q['id']:>2} {len(rows):>3} rows  {why}")
        return

    from app.pipeline import answer  # imported here so --check-gold needs no LLM

    results, passed = [], 0
    for q in questions:
        try:
            res = answer(q["question"])
            ok, why = grade(q, res)
        except Exception as e:  # LLM/network errors count as failures, not crashes
            res, ok, why = {"sql": None, "tables_used": []}, False, f"{type(e).__name__}: {e}"
        passed += ok
        print(f"[{'PASS' if ok else 'FAIL'}] Q{q['id']:>2} {q['question']}")
        print(f"        tables: {res.get('tables_used')}")
        print(f"        sql:    {(res.get('sql') or '-').strip()[:300]}")
        print(f"        note:   {why}")
        results.append({"id": q["id"], "question": q["question"], "passed": ok, "reason": why,
                        "sql": res.get("sql"), "assumption": res.get("assumption"),
                        "tables_used": res.get("tables_used")})
        time.sleep(args.sleep)

    print(f"\nScore: {passed}/{len(questions)} correct")
    (HERE / "results.json").write_text(json.dumps({"score": f"{passed}/{len(questions)}",
                                                   "results": results}, indent=2, default=str))
    print("Details written to eval/results.json")


if __name__ == "__main__":
    main()
