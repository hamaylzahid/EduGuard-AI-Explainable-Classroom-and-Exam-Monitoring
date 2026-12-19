import json

from backend.api.rag_routes import _build_prompt, _retrieve_relevant_policy_sources
from backend.database.models import RiskEvent


def make_event(risk_level="HIGH", reasons=None, peak_score=0.86):
    return RiskEvent(
        session_id="s1", track_id="1", start_video_ts=0.0, end_video_ts=8.0,
        risk_level=risk_level, peak_score=peak_score,
        ai_reasons_json=json.dumps(reasons or []),
    )


def test_looking_away_exam_event_retrieves_real_policy_sources():
    event = make_event(reasons=["Confirmed Looking Away detected during examination — escalated to HIGH per exam-mode risk policy"])
    sources = _retrieve_relevant_policy_sources(event)
    ids = {s["source_id"] for s in sources}
    assert "SRC-IUB-02" in ids
    assert "SRC-IUB-09" in ids
    for s in sources:
        assert s["status"] in ("AUTHORITATIVE", "SOURCE_SCOPED", "HISTORICAL", "PROPOSED", "UNKNOWN", "CONFLICT")
        assert s["title"]


def test_low_risk_event_retrieves_no_policy_sources():
    event = make_event(risk_level="LOW", reasons=["Brief deviation, below persistence threshold"], peak_score=0.05)
    sources = _retrieve_relevant_policy_sources(event)
    assert sources == []


def test_prompt_includes_real_source_ids_and_status_when_retrieved():
    event = make_event(reasons=["Confirmed Looking Away detected during examination — escalated to HIGH per exam-mode risk policy"])
    prompt = _build_prompt(event)
    assert "SRC-IUB-02" in prompt
    assert "SRC-IUB-09" in prompt
    assert "AUTHORITATIVE" in prompt or "SOURCE_SCOPED" in prompt
    assert "do not invent" in prompt.lower()


def test_prompt_says_no_policy_found_rather_than_fabricating_one():
    event = make_event(risk_level="LOW", reasons=["Brief deviation"], peak_score=0.05)
    prompt = _build_prompt(event)
    assert "No specific applicable policy source was retrieved" in prompt
    assert "SRC-IUB" not in prompt


def test_prompt_requires_all_four_structured_parts():
    event = make_event(reasons=["Confirmed Looking Away detected during examination"])
    prompt = _build_prompt(event)
    for required in ("Evidence:", "Applicable policy:", "Reasoning:", "Recommended action:"):
        assert required in prompt
