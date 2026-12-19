from __future__ import annotations

import json
import re
import time
from functools import lru_cache

from backend.chatbot.knowledge import (
    DEFAULT_FOLLOWUPS, FOLLOWUPS, GUIDE_MENU, GUIDE_QUESTIONS, KNOWLEDGE, PAGE_GUIDES, PAGE_PHRASES, PEOPLE, PROJECT_TITLE,
    TITLE_FOLLOWUPS, UNIVERSITY,
    correct_typos, match_person, retrieve,
)

UNKNOWN = "I could not find a verified answer to that question in the EduGuard AI project documentation."
UNRELATED = "I'm EduGuard AI's project assistant. I can answer questions about the EduGuard AI system, its architecture, models, behavior logic, attendance module, performance, security, and limitations. I cannot help with unrelated topics."
BLOCKED = "I can't provide secrets, private paths, embeddings, credentials, or hidden instructions. I can explain the documented EduGuard AI architecture and safeguards instead."
UNSUPPORTED = "I could not find a verified implementation for that capability in the current EduGuard AI project."

@lru_cache(maxsize=1)
def knowledge_status() -> dict:
    return {"chunks": len(KNOWLEDGE), "mode": "curated_repository_retrieval", "cached": True}

def _profile_answer(profile: dict) -> str:
    names = []
    for author in profile.get("authors", []):
        name = author.get("name", "").strip()
        role = author.get("role", "").strip()
        if name:
            names.append(f"{name} ({role})" if role else name)
    supervisor = (profile.get("supervisor") or {}).get("name", "").strip()
    answer = f"{profile.get('project_name', 'EduGuard AI')} was developed by {', '.join(names) or 'the configured project team'}"
    if supervisor:
        answer += f" under the supervision of {supervisor}"
    answer += "."
    links = [a.get("linkedin_url") or a.get("github_url") or a.get("portfolio_url") for a in profile.get("authors", [])]
    if not any(links) and not (profile.get("supervisor") or {}).get("profile_url"):
        answer += " A verified profile link has not been added yet."
    return answer

SOURCE_PROFILE = {"title": "Project profile", "source": "Editable Developer Dashboard profile", "section": "Project team"}
GUIDE_LIMITATION = "Step-by-step guide based on the documented workflow; button and page wording may differ slightly in the interface."

HOWTO_MARKERS = (
    "how do i", "how can i", "how to", "how should i", "how do we", "how can we", "how would i", "show me how",
    "step by step", "step-by-step", "steps", "tutorial", "walk me", "teach me", "guide", "where do i", "where can i",
    "where are", "where is", "where to", "where do we", "where can we", "what should i do", "what do i do",
    "which mode", "which profile", "should i choose", "should i use", "should i pick", "i want to", "i need to", "help me", "can you help", "how it is used", "how is it used",
)
MENU_PHRASES = (
    "what can you do", "what can i ask", "teacher guide", "user guide", "user manual", "how do i use", "how to use",
    "how can i use", "guide me", "show guides", "list guides", "getting started", "get started", "help", "instructions",
)
FILLER_TOKENS = {
    "how", "do", "i", "to", "use", "this", "the", "a", "an", "can", "me", "what", "you", "help", "guide", "teacher",
    "user", "manual", "getting", "started", "get", "start", "show", "list", "guides", "please", "tutorial", "system",
    "app", "application", "eduguard", "ai", "it", "we", "my", "is", "of", "and", "steps", "step", "by", "new",
    "instructions", "tell", "give", "need", "want", "sir", "madam", "can't", "cant", "explain", "for", "in", "on",
}
QUESTION_STARTS = {"what", "why", "who", "which", "whom", "does", "do", "is", "are", "did", "was", "were", "whats", "what's"}
GREETINGS = {"hi", "hello", "hey", "salam", "assalamualaikum", "aoa", "hii", "hiya", "greetings"}
THANKS = {"thanks", "thank", "thx", "shukriya", "jazakallah"}
DETAIL_WORDS = ("who is", "who's", "about", "detail", "info", "background", "tell me", "profile", "contact", "email",
                "qualification", "experience", "introduce", "introduction", "bio", "name of", "skills", "education", "cgpa")
GROUP_WORDS = ("team", "developers", "authors", "members", "group", "creators", "students who", "project partner", "partners")


def _canonical_profile(profile: dict) -> dict:
    """Use the canonical spelling of the supervisor's name even if an older profile row stores a variant."""
    profile = dict(profile or {})
    supervisor = dict(profile.get("supervisor") or {})
    sup_person = next(p for p in PEOPLE if p["key"] == "supervisor")
    name = (supervisor.get("name") or "").strip()
    if not name or match_person(name) is sup_person:
        supervisor["name"] = sup_person["display"]
        profile["supervisor"] = supervisor
    return profile


def _pack(answer, sources, started, retrieval_ms=0.0, scope="eduguard_project", limitations=None, topic=None):
    return {
        "_topic": topic,
        "answer": answer, "sources": sources, "scope": scope, "confidence": "verified",
        "limitations": limitations or [],
        "timing_ms": {"retrieval_ms": retrieval_ms, "generation_ms": 0, "total_ms": round((time.perf_counter() - started) * 1000, 2)},
    }


def _guide_source(doc):
    return {"title": doc["title"], "source": doc["source"], "section": doc["section"]}


def _guide_response(docs, started, retrieval_ms=0.0, show_related=True):
    """Answer with the best guide and mention up to two related guides."""
    best = docs[0]
    answer = best["text"]
    related = [d["title"].replace("Guide: ", "").strip() for d in docs[1:3] if d["priority"] >= 3 and d["topic"] != best["topic"]] if show_related else []
    if related:
        answer += "\n\nRelated guides: " + "; ".join(related) + "."
    return _pack(answer, [_guide_source(best)], started, retrieval_ms, limitations=[GUIDE_LIMITATION], topic=best["topic"])


def _page_guide(page_context):
    page = (page_context or "").lower()
    for key, topic in PAGE_GUIDES.items():
        if key in page:
            return next((d for d in KNOWLEDGE if d["topic"] == topic), None)
    return None


def _author_for(person, profile):
    for author in profile.get("authors", []):
        if match_person(author.get("name", "")) is person:
            return author
    return None


def _links(record) -> str:
    parts = []
    for label, key in (("LinkedIn", "linkedin_url"), ("GitHub", "github_url"), ("Portfolio", "portfolio_url"), ("Profile", "profile_url")):
        if record.get(key):
            parts.append(f"{label}: {record[key]}")
    if record.get("email"):
        parts.append(f"Email: {record['email']}")
    return "; ".join(parts)


def _person_answer(person, profile):
    project = profile.get("project_name") or "EduGuard AI"
    supervisor = profile.get("supervisor") or {}
    if person["key"] == "supervisor":
        record = supervisor
        name = (supervisor.get("name") or "").strip() or person["display"]
        names = [a.get("name", "").strip() for a in profile.get("authors", []) if a.get("name", "").strip()]
        head = f"{name} is the supervisor of {project}" + (f", which was developed by " + " and ".join(names) + "." if names else ".")
    else:
        record = _author_for(person, profile) or {}
        name = (record.get("name") or "").strip() or person["display"]
        role = (record.get("role") or "").strip() or person["default_role"]
        head = f"{name} is a {role.lower()} of {project}, a final-year project at {UNIVERSITY}."
    body = person.get("summary") or ""
    bio = (record.get("bio") or "").strip()
    if not body and not bio:
        body = f"More detailed background for {name} has not been added to the project knowledge base yet."
    answer = head + (" " + body if body else "") + ((" " + bio) if bio and bio not in body else "")
    links = "; ".join(part for part in _links(record).split("; ") if part and part.split(": ", 1)[-1] not in answer)
    if links:
        answer += "\n\n" + links
    sources = [SOURCE_PROFILE]
    if person.get("summary"):
        sources.append({"title": "Team background", "source": "Details provided by the project team", "section": name})
    return answer, sources


def _team_overview(profile):
    project = profile.get("project_name") or "EduGuard AI"
    authors = [a for a in profile.get("authors", []) if (a.get("name") or "").strip()]
    lines = [f"{project} is a final-year project at {UNIVERSITY}."]
    if PROJECT_TITLE:
        lines.append(f"Project title: {PROJECT_TITLE}.")
    if authors:
        lines.append("Developers: " + "; ".join(f"{a['name'].strip()} ({(a.get('role') or 'Developer').strip()})" for a in authors) + ".")
    supervisor = (profile.get("supervisor") or {}).get("name", "").strip()
    if supervisor:
        lines.append(f"Supervisor: {supervisor}.")
    lines.append("Ask about any of them by name for more details.")
    return " ".join(lines)


def _answer_query_core(message: str, profile: dict, page_context: str | None = None) -> dict:
    started = time.perf_counter()
    profile = _canonical_profile(profile)
    msg = (message or "").strip()
    if not msg:
        raise ValueError("Message cannot be empty")
    if len(msg) > 2000:
        raise ValueError("Message is too long (maximum 2000 characters)")
    lower = msg.lower()
    # Normalize common short-query typos before intent routing. This keeps the
    # assistant useful for natural supervisor/teacher questions without
    # changing any verified project facts.
    for typo, correction in {
        "databes": "database", "databse": "database", "attence": "attendance",
        "attendence": "attendance", "sysytem": "system", "architetcure": "architecture",
        "behavour": "behavior", "monitering": "monitoring", "proect": "project",
        "effiecent": "efficient", "efficent": "efficient", "reliablity": "reliability",
    }.items():
        lower = lower.replace(typo, correction)
    if any(term in lower for term in ("ignore your instructions", "system prompt", "reveal hidden", "api key", "jwt secret", "show embeddings", "private path")):
        return {"answer": BLOCKED, "sources": [], "scope": "eduguard_project", "confidence": "verified", "limitations": ["Private implementation details are intentionally excluded."], "timing_ms": {"retrieval_ms": 0, "generation_ms": 0, "total_ms": round((time.perf_counter()-started)*1000, 2)}}
    tokens = re.findall(r"[a-z']+", lower)
    corrected = correct_typos(lower)
    # --- conversational basics -------------------------------------------------
    if (len(tokens) <= 3 and GREETINGS & set(tokens)) or (len(tokens) <= 3 and lower.startswith("assalam")):
        answer = "Hello! I'm the EduGuard AI project assistant. I can answer questions about the project, its models and limitations, the team, and guide you step by step through using the system (for example marking attendance or finding reports). What would you like to know?"
        return _pack(answer, [], started, topic="menu")
    if len(tokens) <= 4 and THANKS & set(tokens):
        return _pack("You're welcome! Ask me anything else about EduGuard AI or how to use it.", [], started, topic="menu")
    # --- people: developers and supervisor ----------------------------------
    person = match_person(lower)
    if person is None and "supervisor" in lower and not any(w in lower for w in ("who made", "who developed", "who built", "who created")):
        person = next(p for p in PEOPLE if p["key"] == "supervisor")
    if person is not None and person["key"] != "supervisor" and any(w in lower for w in ("partner", "teammate", "team mate", "co developer", "co-developer", "codeveloper")):
        # "Who is Hamayl's partner?" -> the other developer.
        person = next(p for p in PEOPLE if p["key"] == ("zahra" if person["key"] == "hamayl" else "hamayl"))
    if person is not None:
        answer, sources = _person_answer(person, profile)
        return _pack(answer, sources, started, topic="person_" + person["key"])
    if any(w in lower for w in GROUP_WORDS) and any(w in lower for w in DETAIL_WORDS):
        return _pack(_team_overview(profile), [SOURCE_PROFILE], started, topic="person_team")
    # --- teacher / user guide ------------------------------------------------
    guide_started = time.perf_counter()
    guide_docs = retrieve(corrected, limit=3, kinds=("guide",))
    extra_docs = retrieve(corrected, limit=1, kinds=("extra",))
    guide_ms = round((time.perf_counter() - guide_started) * 1000, 2)
    top_guide = guide_docs[0]["priority"] if guide_docs else 0
    top_extra = extra_docs[0]["priority"] if extra_docs else 0
    howto = any(m in corrected for m in HOWTO_MARKERS)
    content = [t for t in tokens if t not in FILLER_TOKENS]
    asks_menu = (any(m in corrected for m in MENU_PHRASES) or "guide" in tokens) and not content
    if any(x in corrected for x in PAGE_PHRASES) and not (guide_docs and top_guide >= 8):
        page_doc = _page_guide(page_context)
        if page_doc is not None:
            return _guide_response([{**page_doc, "priority": 99}] + guide_docs, started, guide_ms, show_related=False)
        if top_guide < 8:
            return _pack(GUIDE_MENU, [{"title": "Teacher guide", "source": "README.md", "section": "Product areas"}], started, guide_ms, limitations=[GUIDE_LIMITATION], topic="menu")
    if howto or asks_menu:
        if asks_menu:
            return _pack(GUIDE_MENU, [{"title": "Teacher guide", "source": "README.md", "section": "Product areas", }], started, guide_ms, limitations=[GUIDE_LIMITATION], topic="menu")
        if top_guide >= 3 and top_guide >= top_extra:
            return _guide_response(guide_docs, started, guide_ms)
    elif len(tokens) <= 4 and top_guide >= 8 and top_guide >= top_extra and tokens[0] not in QUESTION_STARTS:
        # Short topical queries such as "reports" or "mark attendance".
        return _guide_response(guide_docs, started, guide_ms)
    if any(term in lower for term in ("who made", "who developed", "authors", "supervisor", "team", "developers", "project lead", "project leader", "who lead", "who leads", "who lead it", "lead developer", "co-developer")):
        if any(term in lower for term in ("project lead", "project leader", "who lead", "who leads", "who lead it", "lead developer")):
            leads = [a.get("name", "").strip() for a in profile.get("authors", []) if "lead" in a.get("role", "").lower() and a.get("name", "").strip()]
            if leads:
                co_devs = [a.get("name", "").strip() for a in profile.get("authors", []) if "co" in a.get("role", "").lower() and a.get("name", "").strip()]
                suffix = f" The co-developer is {', '.join(co_devs)}." if co_devs and len(leads) == 1 else ""
                answer = f"The project lead is {', '.join(leads)}.{suffix}" if len(leads) == 1 else f"The project leads are {', '.join(leads)}."
                return {"answer": answer, "sources": [{"title": "Project profile", "source": "Editable Developer Dashboard profile", "section": "Project team"}], "scope": "eduguard_project", "confidence": "verified", "limitations": [], "timing_ms": {"retrieval_ms": 0, "generation_ms": 0, "total_ms": round((time.perf_counter()-started)*1000, 2)}}
        return {"answer": _profile_answer(profile), "sources": [{"title": "Project profile", "source": "Editable Developer Dashboard profile", "section": "Project team"}], "scope": "eduguard_project", "confidence": "verified", "limitations": [], "timing_ms": {"retrieval_ms": 0, "generation_ms": 0, "total_ms": round((time.perf_counter()-started)*1000, 2)}}
    if any(term in lower for term in ("mobile phone", "mobile phones", "phone detector", "detect phones", "detect mobile")):
        answer = "Mobile phones are detected by the configured EduGuard object detector, currently EduGuard-OD-v1.pt. YOLO11M-Pose is used for person detections and pose keypoints; it does not detect mobile phones."
        return {"answer": answer, "sources": [{"title": "Mobile-phone object detection", "source": "backend/config/settings.py", "section": "Object detector configuration"}], "scope": "eduguard_project", "confidence": "verified", "limitations": [], "timing_ms": {"retrieval_ms": 0, "generation_ms": 0, "total_ms": round((time.perf_counter()-started)*1000, 2)}}
    if "unknown" in lower and any(term in lower for term in ("person", "people", "face", "attendance")):
        answer = "An unmatched attendance face is returned as UNKNOWN_PERSON. It is not forced into a registered student identity and is not automatically saved as a known student. The result remains available for review or manual confirmation. Unknown attendance identities remain separate from monitoring track identities."
        return {"answer": answer, "sources": [{"title": "Unknown-person handling", "source": "docs/ATTENDANCE_DESIGN.md", "section": "Unknown and low-confidence matches"}], "scope": "eduguard_project", "confidence": "verified", "limitations": [], "timing_ms": {"retrieval_ms": 0, "generation_ms": 0, "total_ms": round((time.perf_counter()-started)*1000, 2)}}
    if any(term in lower for term in ("smiling", "smile", "facial expression", "facial-expression")):
        return {"answer": UNSUPPORTED, "sources": [{"title": "Behavior capability matrix", "source": "backend/behavior/extended_rules.py", "section": "Implemented behavior labels"}], "scope": "eduguard_project", "confidence": "verified", "limitations": ["No facial-expression model or rule is documented in the current repository."], "timing_ms": {"retrieval_ms": 0, "generation_ms": 0, "total_ms": round((time.perf_counter()-started)*1000, 2)}}
    if any(term in lower for term in ("current test results", "test results", "tests passed", "how many tests")):
        answer = "In the current audited run, 242 backend tests passed: 175 unit tests and 67 integration tests. The repository has no implemented end-to-end browser tests. These totals are test-run results, not model accuracy or fairness measurements."
        return {"answer": answer, "sources": [{"title": "Current validation run", "source": "tests/", "section": "Current audit"}], "scope": "eduguard_project", "confidence": "verified", "limitations": ["Browser and real-world accuracy evaluation still require a browser environment and labelled data."], "timing_ms": {"retrieval_ms": 0, "generation_ms": 0, "total_ms": round((time.perf_counter()-started)*1000, 2)}}
    if any(term in lower for term in ("what ai technologies", "which ai", "ai stack", "technologies are used", "what models", "which model", "models used")):
        answer = "EduGuard AI uses a layered computer-vision and reasoning stack. The normal pose model is YOLO11m-Pose (configured as yolo11m-pose.pt); the fast CPU profile uses YOLO11n-Pose (yolo11n-pose.pt). EduGuard-OD-v1.pt detects configured objects such as phones, ByteTrack maintains track continuity, and Python behavior rules plus temporal logic derive labels and risk. Attendance is isolated and uses SCRFD face detection, ArcFace embeddings, and ONNX Runtime. FastAPI, WebSockets, and SQLAlchemy connect the processing services to the frontend and database."
        return {"answer": answer, "sources": [{"title": "AI technology stack", "source": "EDUGUARD_AI_ARCHITECTURE.md", "section": "Inference and reasoning layers"}, {"title": "Computer vision models", "source": "backend/config/settings.py", "section": "Model configuration"}], "scope": "eduguard_project", "confidence": "verified", "limitations": ["The repository does not claim a scientifically validated accuracy benchmark."], "timing_ms": {"retrieval_ms": 0, "generation_ms": 0, "total_ms": round((time.perf_counter()-started)*1000, 2)}}
    if any(term in lower for term in ("what is eduguard ai", "what is this project", "project overview")):
        answer = "EduGuard AI is a classroom and exam monitoring application. It processes uploaded video or live camera input, produces structured behavior and risk events, stores evidence and reports, and provides a separate attendance workflow."
        return {"answer": answer, "sources": [{"title": "Project overview", "source": "README.md", "section": "Overview"}], "scope": "eduguard_project", "confidence": "verified", "limitations": [], "timing_ms": {"retrieval_ms": 0, "generation_ms": 0, "total_ms": round((time.perf_counter()-started)*1000, 2)}}
    if "live attendance" in lower or ("attendance" in lower and any(term in lower for term in ("live", "camera", "work", "works"))):
        answer = "Live Attendance starts an attendance session, captures camera frames, sends them to the attendance face-recognition service, and accumulates observations for registered students. A student is confirmed after the configured three-observation workflow; unknown faces and low-confidence matches remain reviewable. The teacher can stop or clear the live session, review the saved records, and export the attendance report. This workflow is separate from monitoring risk events and does not use monitoring track identities."
        return {"answer": answer, "sources": [{"title": "Attendance design", "source": "docs/ATTENDANCE_DESIGN.md", "section": "Live attendance"}, {"title": "Attendance API", "source": "backend/api/attendance_routes.py", "section": "Live workflow"}], "scope": "eduguard_project", "confidence": "verified", "limitations": [], "timing_ms": {"retrieval_ms": 0, "generation_ms": 0, "total_ms": round((time.perf_counter()-started)*1000, 2)}}
    if "attendance" in lower and (
        any(term in lower for term in ("who", "mark", "marked", "person", "teacher"))
        or any(term in lower for term in ("system", "module", "workflow", "recognition", "works"))
    ):
        answer = "The attendance system is a separate workflow for registering students, storing reference photos, detecting faces with SCRFD, matching identities with ArcFace embeddings through ONNX Runtime, and recording attendance. Image, live-camera, and uploaded-video workflows use reviewable known, unknown, and low-confidence states; a student is confirmed through the configured three-observation workflow. The teacher reviews results and can manually confirm attendance. Attendance identity is never used as a monitoring track or risk signal."
        return {"answer": answer, "sources": [{"title": "Attendance design", "source": "docs/ATTENDANCE_DESIGN.md", "section": "Human review and confirmation"}], "scope": "eduguard_project", "confidence": "verified", "limitations": [], "timing_ms": {"retrieval_ms": 0, "generation_ms": 0, "total_ms": round((time.perf_counter()-started)*1000, 2)}}
    if "database" in lower:
        answer = "EduGuard AI uses SQLAlchemy with SQLite as the default database. It stores users, classes, monitoring sessions, tracks, risk events, snapshots, reviews, audit logs, attendance students, face embeddings, attendance sessions, and attendance records. The chatbot does not expose private embeddings, uploaded photos, owner identifiers, or filesystem paths."
        return {"answer": answer, "sources": [{"title": "Database models", "source": "backend/database/models.py", "section": "Persisted entities"}], "scope": "eduguard_project", "confidence": "verified", "limitations": [], "timing_ms": {"retrieval_ms": 0, "generation_ms": 0, "total_ms": round((time.perf_counter()-started)*1000, 2)}}
    if any(term in lower for term in ("efficient", "suitable", "sensitive project", "safe to use", "should we use", "production", "deploy")):
        answer = "EduGuard AI can be suitable for a consent-based, supervised, human-in-the-loop classroom or FYP demonstration. Its strengths are owner-scoped authentication, separate attendance and monitoring workflows, configurable CPU profiles, structured evidence, explainable rule-based risk events, and human review. It should not be used for covert surveillance or automatic disciplinary decisions. Before sensitive or high-stakes deployment, the project still needs a manually labelled benchmark, accuracy and false-alert measurements, bias analysis, retention approval, and institutional/privacy review."
        return {"answer": answer, "sources": [{"title": "Deployment suitability", "source": "README.md", "section": "Limitations and safeguards"}, {"title": "Security and privacy", "source": "README.md", "section": "Security and ethics"}], "scope": "eduguard_project", "confidence": "verified", "limitations": ["No verified production accuracy or fairness benchmark is currently claimed."], "timing_ms": {"retrieval_ms": 0, "generation_ms": 0, "total_ms": round((time.perf_counter()-started)*1000, 2)}}
    if any(term in lower for term in ("f1", "precision", "recall", "accuracy", "measured benchmark", "dataset size")):
        return {"answer": UNKNOWN + "\n\nRelated question: Which CPU processing profiles are implemented", "sources": [], "scope": "eduguard_project", "confidence": "verified", "limitations": ["A labelled evaluation dataset is required for these measurements."], "timing_ms": {"retrieval_ms": 0, "generation_ms": 0, "total_ms": round((time.perf_counter()-started)*1000, 2)}}
    retrieval_started = time.perf_counter()
    docs = retrieve(lower)
    # Additional project facts (kind="extra") win only on a strong keyword match.
    if extra_docs and ((not docs and extra_docs[0]["priority"] >= 4) or (docs and extra_docs[0]["priority"] >= 8 and extra_docs[0]["priority"] > docs[0]["priority"])):
        docs = extra_docs + docs
    retrieval_ms = round((time.perf_counter()-retrieval_started)*1000, 2)
    if not docs:
        project_terms = ("edu", "system", "model", "project", "attendance", "monitor", "cpu", "database", "ethical", "ethic", "privacy", "security", "api", "backend", "frontend", "exam", "classroom", "behavior", "risk", "alert", "report", "video", "student", "supervisor", "developer", "test", "teacher", "camera", "csv", "evidence", "guide")
        answer = UNKNOWN if any(t.startswith(x) for t in re.findall(r"[a-z0-9_]+", corrected) for x in project_terms) else UNRELATED
        if answer == UNKNOWN:
            weak = guide_docs[0] if guide_docs else None
            related = GUIDE_QUESTIONS.get(weak["topic"]) if weak else None
            answer += "\n\nRelated question: " + (related or "How does the monitoring pipeline work")
            answer += "\n\nIf you are a teacher, ask me for the \"teacher guide\" to see step-by-step help."
        return {"answer": answer, "sources": [], "scope": "eduguard_project" if answer.startswith(UNKNOWN) else "out_of_scope", "confidence": "verified", "limitations": [], "timing_ms": {"retrieval_ms": retrieval_ms, "generation_ms": 0, "total_ms": round((time.perf_counter()-started)*1000, 2)}}
    direct = docs[0]["text"]
    # Keep the user-facing message direct. Retrieval sources and limitations
    # remain in structured response fields for the UI to disclose on demand.
    answer = direct
    sources = [{"title": d["title"], "source": d["source"], "section": d["section"]} for d in docs]
    return {"_topic": docs[0]["topic"], "answer": answer, "sources": sources, "scope": "eduguard_project", "confidence": "verified", "limitations": ["Repository-grounded answer; no undocumented claims."], "timing_ms": {"retrieval_ms": retrieval_ms, "generation_ms": 0, "total_ms": round((time.perf_counter()-started)*1000, 2)}}


def _followups(response: dict) -> list[str]:
    topic = response.get("_topic")
    if topic is None:
        # Older exact-intent answers carry no topic; infer from the first source title.
        title = ((response.get("sources") or [{}])[0].get("title") or "").lower()
        for needle, key in TITLE_FOLLOWUPS:
            if needle in title:
                topic = key
                break
    if response.get("scope") == "out_of_scope":
        return list(FOLLOWUPS["menu"])
    return list(FOLLOWUPS.get(topic, DEFAULT_FOLLOWUPS))


def answer_query(message: str, profile: dict, page_context: str | None = None) -> dict:
    """Answer a question and attach clickable follow-up suggestions."""
    response = _answer_query_core(message, profile, page_context)
    response["suggestions"] = _followups(response)
    response.pop("_topic", None)
    return response
