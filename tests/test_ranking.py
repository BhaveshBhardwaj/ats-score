import copy
import csv
import json
from datetime import timedelta

import pytest
import rank
from agents.advocate import AdvocateAgent
from agents.availability import AvailabilityAgent, days_since
from agents.forensic import ForensicAgent
from agents.skeptic import SkepticAgent
from agents.trajectory import TrajectoryAgent
from config import REFERENCE_DATE
from pipeline.loader import load_candidates
from pipeline.prefilter import prefilter

AGENTS = [AdvocateAgent(), SkepticAgent(), ForensicAgent(), TrajectoryAgent(), AvailabilityAgent()]

ENGINEER = {
    "candidate_id": "CAND_1",
    "profile": {
        "current_title": "Senior Machine Learning Engineer",
        "current_company": "Searchly",
        "current_industry": "Software",
        "years_of_experience": 7,
        "location": "Bangalore",
        "country": "India",
        "summary": "Builds retrieval and ranking systems.",
    },
    "skills": [
        {"name": "Python", "proficiency": "expert", "duration_months": 80, "endorsements": 30},
        {"name": "FAISS", "proficiency": "advanced", "duration_months": 40, "endorsements": 12},
        {"name": "Embeddings", "proficiency": "advanced", "duration_months": 45, "endorsements": 9},
    ],
    "career_history": [
        {
            "title": "Senior Machine Learning Engineer",
            "company": "Searchly",
            "industry": "Software",
            "company_size": "201-500",
            "start_date": "2022-06-01",
            "end_date": None,
            "duration_months": 48,
            "is_current": True,
            "description": "Shipped an embeddings retrieval and ranking system with FAISS to production, "
            "measured with NDCG and an a/b test.",
        },
        {
            "title": "Machine Learning Engineer",
            "company": "Datawise",
            "industry": "Software",
            "company_size": "51-200",
            "start_date": "2019-06-01",
            "end_date": "2022-06-01",
            "duration_months": 36,
            "is_current": False,
            "description": "Deployed recommendation models in Python for real users.",
        },
    ],
    "education": [{"degree": "B.Tech", "field_of_study": "Computer Science", "start_year": 2015, "end_year": 2019}],
    "redrob_signals": {
        "open_to_work_flag": True,
        "recruiter_response_rate": 0.8,
        "last_active_date": str(REFERENCE_DATE - timedelta(days=5)),
        "notice_period_days": 30,
        "skill_assessment_scores": {"Python": 90},
    },
}


def candidate(candidate_id="CAND_1", **signals):
    result = copy.deepcopy(ENGINEER)
    result["candidate_id"] = candidate_id
    result["redrob_signals"].update(signals)
    return result


def accountant(candidate_id):
    result = candidate(candidate_id)
    result["profile"].update(current_title="Accountant", current_industry="Finance", summary="Prepares tax filings.")
    result["skills"] = [{"name": "Tally", "proficiency": "expert", "duration_months": 80, "endorsements": 3}]
    for job in result["career_history"]:
        job.update(title="Accountant", industry="Finance", description="Prepared invoices and tax filings.")
    result["education"][0]["field_of_study"] = "Commerce"
    result["redrob_signals"]["skill_assessment_scores"] = {}
    return result


def score(item):
    return rank.run_nexus_pipeline(item, AGENTS)["lcb_score"]


def test_relevant_engineers_score_higher_than_others():
    assert prefilter(candidate())[0]
    assert score(candidate()) > score(accountant("CAND_2"))


def test_inactive_for_more_than_six_months_lowers_the_score():
    def after(days):
        return score(candidate(last_active_date=str(REFERENCE_DATE - timedelta(days=days))))

    # Both dates are in 2025, so the year alone doesn't show the difference.
    assert after(170) > after(360)


@pytest.mark.parametrize("date", ["", None, "yesterday"])
def test_unknown_dates_count_as_inactive(date):
    assert days_since(date) > 180


def test_impossible_profiles_are_filtered():
    fake = candidate()
    fake["profile"]["years_of_experience"] = 9
    fake["education"][0]["end_year"] = REFERENCE_DATE.year - 1
    fake["skills"] = [
        {"name": f"Skill {i}", "proficiency": "expert", "duration_months": 0, "endorsements": 5} for i in range(10)
    ]
    assert not prefilter(fake)[0]


def test_command_line_writes_a_valid_submission(tmp_path, monkeypatch):
    source = tmp_path / "candidates.jsonl"
    people = [candidate(f"CAND_{i}", recruiter_response_rate=i / 10) for i in range(1, 9)] + [accountant("CAND_9")]
    source.write_text("\n".join(map(json.dumps, people)) + "\nnot json\n", encoding="utf-8")
    output = tmp_path / "submission.csv"
    monkeypatch.setattr("sys.argv", ["rank.py", "--candidates", str(source), "--out", str(output), "--top", "5"])

    rank.main()

    rows = list(csv.DictReader(output.open(encoding="utf-8")))
    assert [row["rank"] for row in rows] == ["1", "2", "3", "4", "5"]
    assert "CAND_9" not in {row["candidate_id"] for row in rows}
    scores = [float(row["score"]) for row in rows]
    assert scores == sorted(scores, reverse=True)
    assert all(row["reasoning"] for row in rows)
    assert output.with_suffix(".xlsx").exists()


def test_json_and_jsonl_are_read(tmp_path):
    (tmp_path / "a.json").write_text(json.dumps([candidate(), candidate("CAND_2")]), encoding="utf-8")
    (tmp_path / "a.jsonl").write_text(json.dumps(candidate()) + "\n\n" + json.dumps(candidate("CAND_2")))
    for name in ("a.json", "a.jsonl"):
        assert [item["candidate_id"] for item in load_candidates(str(tmp_path / name))] == ["CAND_1", "CAND_2"]
