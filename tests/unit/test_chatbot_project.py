from backend.chatbot.profile import DEFAULT_PROFILE, ProjectProfilePayload
from backend.chatbot.service import UNKNOWN, answer_query
from backend.api.chatbot_routes import _check_rate_limit
from fastapi import HTTPException

def test_chatbot_answers_exam_policy_with_sources():
    result = answer_query("What causes a HIGH Exam Mode alert", DEFAULT_PROFILE)
    assert "Turning Around" in result["answer"]
    assert "phone detection" in result["answer"]
    assert result["sources"]

def test_chatbot_answers_current_project_team_without_inventing_links():
    result = answer_query("Who developed EduGuard AI", DEFAULT_PROFILE)
    assert "Hamayl Zahid" in result["answer"]
    assert "Zahra Batool" in result["answer"]
    assert "Dr. Mubeen Shahroz" in result["answer"]
    assert "verified profile link has not been added" in result["answer"]

def test_chatbot_rejects_unrelated_question():
    result = answer_query("What is the weather today", DEFAULT_PROFILE)
    assert result["scope"] == "out_of_scope"

def test_chatbot_unknown_project_question_is_honest():
    result = answer_query("What is the verified measured F1 score", DEFAULT_PROFILE)
    assert result["answer"].startswith(UNKNOWN)

def test_profile_rejects_insecure_links_and_duplicate_authors():
    payload = DEFAULT_PROFILE | {"authors": [DEFAULT_PROFILE["authors"][0], DEFAULT_PROFILE["authors"][0]]}
    try:
        ProjectProfilePayload(**payload)
        assert False
    except ValueError:
        pass

def test_chatbot_routes_mobile_phone_question_to_object_detector():
    result = answer_query("What model detects mobile phones?", DEFAULT_PROFILE)
    assert "EduGuard-OD-v1.pt" in result["answer"]
    assert "does not detect mobile phones" in result["answer"]
    assert result["sources"][0]["title"] == "Mobile-phone object detection"

def test_chatbot_explains_unknown_person_handling():
    result = answer_query("What happens when a person is unknown?", DEFAULT_PROFILE)
    assert "UNKNOWN_PERSON" in result["answer"]
    assert "not forced" in result["answer"]
    assert "monitoring track identities" in result["answer"]

def test_chatbot_reports_smiling_as_unsupported():
    result = answer_query("Does the project support smiling?", DEFAULT_PROFILE)
    assert result["answer"].startswith("I could not find a verified implementation")

def test_chatbot_reports_current_test_totals():
    result = answer_query("What are the current test results?", DEFAULT_PROFILE)
    assert "242" in result["answer"]
    assert "175 unit" in result["answer"]
    assert "67 integration" in result["answer"]

def test_chatbot_rate_limit_rejects_excess_requests():
    key = "test-rate-limit-unique"
    for _ in range(30):
        _check_rate_limit(key)
    try:
        _check_rate_limit(key)
        assert False
    except HTTPException as exc:
        assert exc.status_code == 429
    payload = DEFAULT_PROFILE | {"authors": [{**DEFAULT_PROFILE["authors"][0], "github_url": "http://evil.example"}, DEFAULT_PROFILE["authors"][1]]}
    try:
        ProjectProfilePayload(**payload)
        assert False
    except ValueError:
        pass

