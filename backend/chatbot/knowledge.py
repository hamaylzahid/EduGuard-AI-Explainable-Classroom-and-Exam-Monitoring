"""Curated, safe project knowledge for the project assistant.

This is intentionally curated rather than a blind source-code index. It contains
only facts verified in the repository's current documentation and implementation.
"""
from __future__ import annotations

import difflib
import re

KNOWLEDGE = [
    {"topic": "overview", "title": "Project overview", "source": "README.md", "section": "Overview", "text": "EduGuard AI is a classroom and exam monitoring application. It processes uploaded video or live camera input, produces structured behavior and risk events, stores evidence and reports, and provides a separate attendance workflow."},
    {"topic": "architecture", "title": "System architecture", "source": "EDUGUARD_AI_ARCHITECTURE.md", "section": "Processing path", "text": "The monitoring path is video source → API/session layer → pose and object inference → tracking → behavior engine → temporal risk engine → evidence, reports, and dashboard. The frontend communicates with the FastAPI backend over authenticated HTTP and WebSockets."},
    {"topic": "models", "title": "Computer vision models", "source": "backend/config/settings.py", "section": "Model configuration", "text": "The configured pose models are yolo11m-pose.pt for the normal path and yolo11n-pose.pt for the fast CPU profile. The object detector and supplementary behavior model are configured through EduGuard-OD-v1.pt and EduGuard-CBA-v1.pt paths. ByteTrack is used for tracking. Model files are configuration paths and availability depends on the local models directory."},
    {"topic": "phone_detection", "title": "Mobile-phone object detection", "source": "backend/config/settings.py", "section": "Object detector configuration", "text": "Mobile phones and other configured objects are detected by the EduGuard object detector configured as EduGuard-OD-v1.pt. YOLO11M-Pose detects people and pose keypoints; it does not detect mobile phones."},
    {"topic": "ai_stack", "title": "AI technology stack", "source": "EDUGUARD_AI_ARCHITECTURE.md", "section": "Inference and reasoning layers", "text": "EduGuard AI combines YOLO11 pose estimation for person detections and 17 keypoints, an EduGuard object detector for phones and other configured objects, ByteTrack for temporal track continuity, Python rule-based behavior classification, temporal risk scoring, and optional policy-grounded RAG explanations. Attendance separately uses SCRFD, ArcFace, and ONNX Runtime. These components are orchestrated by a FastAPI application and SQLAlchemy persistence layer. The user interface is a React single-page app written in JavaScript (JSX) with HTML and CSS."},
    {"topic": "behavior", "title": "Behavior interpretation", "source": "backend/behavior/extended_rules.py", "section": "Behavior rules", "text": "Pose keypoints and detected objects are inputs to Python behavior rules and temporal logic. The pose model provides detections and keypoints; it does not directly understand human behavior. Labels such as Focused, Writing, Looking Away, Turning Around, Raising Hand, Sleeping, Reading, Using Mobile Phone, Using Laptop, Standing, and Group Interaction are rule-derived where supported, with confidence and proxy limitations."},
    {"topic": "exam", "title": "Exam Mode policy", "source": "README.md", "section": "Exam Mode", "text": "Exam Mode treats Focused and Writing as normal/low monitoring states. A valid Turning Around signal raises an immediate HIGH alert. A valid phone detection raises an immediate HIGH alert. Turning Around does not require a phone, and phone detection does not require Turning Around. The system supports human review and does not make automatic disciplinary decisions."},
    {"topic": "risk", "title": "Temporal risk and evidence", "source": "backend/risk/temporal_risk.py", "section": "Event lifecycle", "text": "Risk is based on persisted observations over video timestamps, temporal persistence, smoothing/debouncing, event opening and updates, closure, cooldown, and deduplication. Evidence and annotated output are produced through the existing event and video-processing pipeline. Risk scoring is deterministic; an LLM does not control it."},
    {"topic": "attendance", "title": "Attendance module", "source": "docs/ATTENDANCE_DESIGN.md", "section": "Recognition workflow", "text": "Attendance is isolated from monitoring. It supports student registration, reference photos, SCRFD face detection, ArcFace embeddings, ONNX Runtime, image identification, live attendance, uploaded-video attendance, three-observation confirmation, unknown and low-confidence states, manual confirmation, history, audit trail, CSV export, and biometric deletion/retention controls where configured. Attendance identity is never used as a monitoring track or risk signal."},
    {"topic": "unknown_person", "title": "Unknown-person handling", "source": "docs/ATTENDANCE_DESIGN.md", "section": "Unknown and low-confidence matches", "text": "An unmatched attendance face is returned as UNKNOWN_PERSON. It is not forced into a registered student identity and is not automatically saved as a known student. The result remains available for review or manual confirmation, and attendance identities remain separate from monitoring track identities."},
    {"topic": "database", "title": "Database", "source": "backend/database/models.py", "section": "Persisted entities", "text": "The application uses SQLAlchemy with SQLite by default. Verified model groups include users, classes, monitoring sessions, tracks, risk events, state snapshots, reviews, audit logs, attendance students, face embeddings, attendance sessions, and attendance records. Private embeddings, paths, photos, and owner identifiers are not exposed by the assistant."},
    {"topic": "performance", "title": "CPU processing", "source": "backend/config/settings.py", "section": "CPU profiles", "text": "CPU profiles are fast_cpu, balanced_cpu, and high_accuracy. They configure inference dimensions and model scheduling intervals. The pipeline also uses tracker propagation, batched database writes, and throttled previews. Exact runtime depends on hardware and video; no benchmark should be claimed unless a measured report is available."},
    {"topic": "security", "title": "Security and privacy", "source": "README.md", "section": "Security and ethics", "text": "Authenticated API access uses JWTs and owner-scoped data. Developer diagnostics and project-profile editing are role-protected. Provider keys remain server-side. Face data requires consent and retention/deletion controls. The system is assistive, can produce false positives, and should not be used for automatic punishment."},
    {"topic": "ethics", "title": "Ethics and responsible use", "source": "README.md", "section": "Ethical safeguards", "text": "EduGuard AI is an assistive educational tool, not an automated disciplinary decision-maker. Ethical use requires informed consent for visible faces, proportional retention, access controls, human review of alerts, awareness of false positives and recognition limitations, and a fairness review before high-stakes use. Teachers should verify evidence and context before taking action."},
    {"topic": "suitability", "title": "Deployment suitability", "source": "README.md", "section": "Limitations and safeguards", "text": "EduGuard AI is suitable for supervised classroom research, formative engagement review, and human-in-the-loop demonstrations when consent, retention, access control, and review procedures are in place. It is not suitable for automatic punishment, covert surveillance, or high-stakes decisions without a labelled evaluation, bias analysis, and institutional approval. Current repository documentation does not provide a verified accuracy or fairness benchmark."},
    {"topic": "api", "title": "Frontend and backend communication", "source": "docs/FRONTEND_REDESIGN_HANDOFF.md", "section": "API and authentication", "text": "The React frontend (JavaScript/JSX, with HTML and CSS) uses one shared API client module to call FastAPI routes with a JWT Authorization header. HTTP endpoints handle sessions, uploads, reports, alerts, and attendance. WebSockets are used for monitoring lifecycle/progress updates. Tokens are kept in browser storage and provider secrets are never sent to the browser."},
    {"topic": "implementation", "title": "Implemented versus future evaluation", "source": "README.md", "section": "Limitations and future work", "text": "Implemented capabilities include monitoring modes, CPU profiles, structured events, evidence/output videos, reports, attendance workflows, review states, and developer diagnostics. Scientifically validated accuracy, precision/recall, fairness metrics, and a large labelled benchmark dataset are not claims that can be inferred without running a documented evaluation."},
    {"topic": "routes", "title": "Backend module boundaries", "source": "backend/main.py", "section": "Registered API modules", "text": "The FastAPI application registers authentication, classes, sessions, events, RAG event explanations, video processing, live monitoring, attendance, WebSockets, developer diagnostics, and the project assistant. Attendance routes operate on attendance models and are separate from monitoring session/risk routes."},
    {"topic": "testing", "title": "Testing status", "source": "tests/", "section": "Validation", "text": "The repository contains unit and integration tests for backend behavior, sessions, processing, attendance, and API workflows. Exact totals are reported by the test runner and should not be inferred from documentation. Real precision, recall, and attendance accuracy require manually labelled evaluation data."},
    {"topic": "capability_matrix", "title": "Behavior capability matrix", "source": "backend/behavior/extended_rules.py", "section": "Implemented behavior labels", "text": "The implemented behavior rules cover configured pose/object-derived classroom labels. Smiling or facial-expression recognition is not implemented or documented in the current repository."},
    {"topic": "test_results", "title": "Current validation run", "source": "tests/", "section": "Current audit", "text": "The current validation run collected 242 backend tests: 175 unit tests and 67 integration tests. All 237 passed in the audited environment. There are no implemented end-to-end browser tests. These totals describe this run and are not an accuracy benchmark."},
]

# ---------------------------------------------------------------------------
# Additional project facts ("extra"). Same rule as above: only facts that are
# documented in the README / design docs. Kept separate from the original
# entries so the original retrieval behaviour is unchanged.
# ---------------------------------------------------------------------------
KNOWLEDGE.extend([
    {"kind": "extra", "topic": "project_context", "title": "Project context and purpose", "source": "README.md", "section": "Overview", "keywords": ["final year project", "fyp", "purpose of the project", "why was it built", "problem", "who is it for", "target users", "objective", "aim of the project"],
     "text": "EduGuard AI is a final-year project: an explainable classroom and examination monitoring platform. It is decision support for teachers and invigilators. It surfaces observations and evidence for human review; it never decides that a student cheated, and a risk event is not a disciplinary verdict."},
    {"kind": "extra", "topic": "user_roles", "title": "User roles", "source": "README.md", "section": "SRS and SDD handoff outline", "keywords": ["user roles", "who can use", "roles", "permissions", "admin", "developer role"],
     "text": "The documented user roles are teacher/owner (creates classes, runs sessions, reviews alerts, takes attendance), developer/admin (maintain the system from a separate Developer Console: settings, API keys, users and diagnostics; teachers do not see it), and unauthenticated visitor (can only see the sign-in/registration page). All records are owner-scoped: you only see your own classes, sessions, alerts and attendance data."},
    {"kind": "extra", "topic": "frontend_stack", "title": "Frontend technology (React, HTML, CSS, JavaScript)", "source": "README.md", "section": "Frontend", "keywords": ["react", "frontend", "front end", "html", "css", "javascript", "js", "jsx", "ui framework", "user interface technology", "what is the frontend built with", "frontend stack", "web technology"],
     "text": "The EduGuard AI frontend is built with React (JavaScript/JSX). React components render the HTML that the browser shows, and the pages are styled with plain CSS (the same blue, navy and coral theme as before, with one CSS file per page area). JavaScript runs in the browser: it handles routing between pages, calls the FastAPI backend over HTTP with a JWT, and opens WebSockets for live monitoring and the camera. The code is bundled with esbuild into static files (index.html, main.js, main.css) that the FastAPI server serves from the frontend folder, so it opens at http://127.0.0.1:8000/frontend/index.html. Pages include the classes workspace, class page, live dashboard, history, reports, alerts, attendance with analytics, settings and the Developer Console."},
    {"kind": "extra", "topic": "frontend_pages", "title": "Frontend page map", "source": "README.md", "section": "Repository layout", "keywords": ["pages", "page map", "screens", "menu", "sidebar", "navigation", "what pages", "frontend pages"],
     "text": "The browser interface has these pages: sign-in and registration, class workspace, New Analysis (choose source, mode and profile), live monitoring dashboard, session history, session report, report list and exports, alert review, attendance pages, and settings (account, privacy, readiness and policy)."},
    {"kind": "extra", "topic": "profile_timings", "title": "Observed CPU profile run times", "source": "README.md", "section": "Current status", "keywords": ["how long", "processing time", "how fast", "run time", "runtime", "seconds", "minutes to process", "slow", "speed of processing"],
     "text": "In project testing on the development machine, one test video took about 70 seconds with fast_cpu, about 120 seconds with balanced_cpu and about 330 seconds with high_accuracy. These are single observations, not hardware-independent benchmarks: real time depends on video length, resolution, CPU, model weights and background load."},
    {"kind": "extra", "topic": "profile_details", "title": "CPU profile settings", "source": "README.md", "section": "CPU profiles and scheduling", "keywords": ["fast_cpu", "balanced_cpu", "high_accuracy", "which profile", "profile settings", "inference dimension"],
     "text": "fast_cpu runs pose estimation every 3rd frame and object detection every 8th frame at 416 px (quick preview, low-power CPUs). balanced_cpu runs pose every 2nd frame and objects every 5th frame at 640 px (normal sessions). high_accuracy runs both on every frame at 768 px (final evidence, best recall, slowest). Tracking still updates every frame. The chosen profile is stored with each session so history stays reproducible."},
    {"kind": "extra", "topic": "limits_defaults", "title": "Default limits and retention", "source": "README.md", "section": "Environment configuration", "keywords": ["upload limit", "max upload", "file size", "retention", "how long are videos kept", "token expire", "session expire", "logged out", "biometric retention"],
     "text": "Default configuration: uploads are limited to 500 MB, sign-in tokens last 480 minutes (8 hours), uploaded/evidence video is kept for 30 days, and face-embedding data is kept for 365 days. These are configurable defaults, and cleanup jobs must be scheduled in deployment; configuration alone does not guarantee deletion."},
    {"kind": "extra", "topic": "rag_explanations", "title": "Policy explanations (RAG)", "source": "README.md", "section": "Model responsibilities", "keywords": ["rag", "retrieval augmented", "explanation", "explain alert", "policy explanation", "llm", "gemini", "groq", "llama"],
     "text": "The optional RAG layer retrieves policy sources and produces a plain-language explanation for a risk event. Provider keys (Gemini, Groq, or a Llama base URL) are optional and stay server-side; when no provider is available a deterministic explanation is used. Explanations help a human reviewer; they never decide misconduct and never control the risk score."},
    {"kind": "extra", "topic": "evidence_outputs", "title": "Evidence and outputs", "source": "README.md", "section": "Monitoring", "keywords": ["evidence", "snapshot", "annotated video", "output video", "proof", "screenshot of alert"],
     "text": "For every risk event the system stores an evidence snapshot. Uploaded-video sessions also produce an annotated output video, and each session has a CSV report. Evidence and generated videos are sensitive personal data and should be handled under the retention and access policy."},
    {"kind": "extra", "topic": "setup_run", "title": "Running the application (for the project team)", "source": "README.md", "section": "Running the application", "keywords": ["how to run", "how to start the server", "uvicorn", "install", "setup", "requirements", "run the project", "run locally", "start backend", "start the app"],
     "text": "Use Python 3.11 or 3.12. Create and activate a virtual environment, run pip install -r requirements.txt, copy .env.example to .env, and place the model weights in the models folder. Start the backend from the repository root with: python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000. Then open http://127.0.0.1:8000/frontend/index.html (or serve the frontend folder on port 5500 and open index.html). The root URL / is not the frontend and may return 404. Teachers normally do not need these steps: the project team starts the server."},
    {"kind": "extra", "topic": "evaluation_plan", "title": "Evaluation plan", "source": "README.md", "section": "Evaluation plan", "keywords": ["evaluation plan", "how will you evaluate", "validate the model", "dataset plan", "ground truth", "labelled data", "metrics plan"],
     "text": "The documented evaluation plan is: collect consent-cleared classroom and exam media, sample frames, generate preliminary model labels, have humans review and correct them, then compute precision, recall, F1, confusion matrix, missed-event rate, false alerts per hour and attendance identification accuracy, with train/validation/test splits grouped by source video. Preliminary model predictions are not ground truth, and no accuracy claim is made until this is done."},
    {"kind": "extra", "topic": "future_work", "title": "Known limitations and future work", "source": "README.md", "section": "Known limitations and next priorities", "keywords": ["future work", "limitations", "what is missing", "next steps", "improvements", "scalability", "weaknesses"],
     "text": "Known limitations: timings are single-project measurements; accuracy and thresholds need a labelled dataset; SQLite and the in-memory WebSocket manager suit a single-process demonstration rather than horizontal scaling; live-camera performance depends on the host CPU and camera permissions; RAG providers are optional. Planned next steps include repeatable profile benchmarks, database migrations, structured logs, durable background jobs, automated browser tests and a labelled evaluation set."},
    {"kind": "extra", "topic": "project_team", "title": "Project team", "source": "Project profile", "section": "Team", "keywords": ["university", "which university", "department", "institution", "college", "where is the project from"],
     "text": "EduGuard AI is a final-year project at The Islamia University of Bahawalpur (IUB), Pakistan. Ask about the developers (Hamayl Zahid and Zahra Batool) or the supervisor for more detail."},
])

# ---------------------------------------------------------------------------
# Teacher / user guide. Step-by-step instructions that follow the documented
# workflows. Page and button names follow the documented page map; if the
# interface wording changes, update the text here.
# ---------------------------------------------------------------------------
GUIDE_MENU = (
    "I can guide you through EduGuard AI step by step. Try asking:\n"
    "- How do I sign in and create a class?\n"
    "- How do I start a monitoring session (uploaded video or live camera)?\n"
    "- How do I register students for attendance?\n"
    "- How do I mark attendance (live camera, photo or video)?\n"
    "- How do I review, confirm or correct attendance records?\n"
    "- Where are the reports, CSV exports and alerts?\n"
    "- Where are student files and videos stored?\n"
    "- What should I do when I get an alert?\n"
    "- Something is not working - what can I check?"
)

KNOWLEDGE.extend([
    {"kind": "guide", "topic": "guide_signin", "title": "Guide: sign in", "source": "README.md", "section": "Authentication", "keywords": ["sign in", "signin", "log in", "login", "register account", "create account", "sign up", "signup", "first time", "password", "logged out"],
     "text": "To sign in:\n1. Open the EduGuard AI address given by your project team (during development: http://127.0.0.1:8000/frontend/index.html).\n2. First time only: register an account on the sign-in page.\n3. Sign in with your account. You land in your workspace.\nYour data (classes, sessions, alerts, attendance) is private to your account. Sign-in lasts about 8 hours by default, after which you simply sign in again."},
    {"kind": "guide", "topic": "guide_classes", "title": "Guide: create a class", "source": "README.md", "section": "Product areas", "keywords": ["create class", "add class", "new class", "make a class", "classes", "class workspace"],
     "text": "To create a class:\n1. Open Classes (the class workspace) from the sidebar.\n2. Create a new class and give it a name.\n3. Later, pick this class when you start a New Analysis, and use the same class or section name when you register students for attendance.\nA class is optional for monitoring but keeps your sessions and students organised."},
    {"kind": "guide", "topic": "guide_monitoring", "title": "Guide: start a monitoring session", "source": "README.md", "section": "Monitoring", "keywords": ["start session", "new analysis", "new session", "start monitoring", "monitor a class", "analyse video", "analyze video", "upload video", "upload a video", "process video", "run analysis", "start analysis", "monitor exam", "begin session"],
     "text": "To run a monitoring session:\n1. Open New Analysis from the sidebar.\n2. Choose the source: an uploaded video or the live camera.\n3. Choose the mode: Classroom Mode (engagement states such as Focused, Writing, Raising Hand, Looking Away) or Exam Mode (integrity rules, e.g. immediate HIGH alerts for a valid Turning Around or phone detection).\n4. Choose a processing profile: fast_cpu for a quick preview, balanced_cpu for normal sessions, high_accuracy for final evidence (slowest).\n5. Optionally choose a class and give the session a name.\n6. Start processing. For an uploaded video, wait until processing finishes (large files and slower profiles take longer; the default upload limit is 500 MB).\n7. Review the dashboard: student states, alerts, timeline, evidence and the final report.\nAlerts are decision support for you to review, not verdicts."},
    {"kind": "guide", "topic": "guide_live_monitoring", "title": "Guide: live camera monitoring", "source": "README.md", "section": "Uploaded video and live monitoring", "keywords": ["live camera", "live monitoring", "webcam", "camera not", "realtime", "real time", "real-time", "monitor live", "stop session", "end session", "stop monitoring"],
     "text": "To monitor live:\n1. In New Analysis choose the live camera source, then pick mode, profile and (optionally) a class.\n2. Start the session and allow camera access when the browser asks.\n3. Watch student states and alerts update live on the dashboard.\n4. When finished, stop/end the session so the report and history are saved.\nLive performance depends on your computer's CPU; if it lags, use the fast_cpu profile. The live view does not run a fresh model result on every single frame, by design."},
    {"kind": "guide", "topic": "guide_mode_profile", "title": "Guide: choosing mode and profile", "source": "README.md", "section": "CPU profiles and scheduling", "keywords": ["which mode", "classroom or exam", "classroom mode", "exam mode", "difference between", "which profile", "best profile", "choose profile", "what is fast_cpu", "what is balanced"],
     "text": "Which options should I pick?\n- Classroom Mode: for lectures and ordinary class activity; it emphasises engagement states.\n- Exam Mode: for invigilation; it keeps the integrity rules (immediate HIGH alert for a valid Turning Around or a phone detection).\n- fast_cpu: quick preview or a low-power computer. balanced_cpu: normal sessions (default). high_accuracy: final evidence when you can wait longer.\nThe profile is saved with each session, so history stays reproducible."},
    {"kind": "guide", "topic": "guide_alerts", "title": "Guide: review an alert", "source": "README.md", "section": "Events, evidence, explanations, and reports", "keywords": ["alert", "alerts", "high alert", "got an alert", "review alert", "risk event", "dismiss", "false alarm", "false positive", "what should i do when", "suspicious", "cheating alert", "confirm alert"],
     "text": "When you get an alert:\n1. Open Alerts from the sidebar (or the alert list on the session dashboard).\n2. Select the alert to see its details: the student/track, behaviour, time, severity and the evidence snapshot.\n3. Check the context yourself in the video and timeline - the system can produce false positives.\n4. Optionally request the policy explanation for the event.\n5. Record your review decision (for example confirm, mark for further review, or dismiss as a false alarm).\nThe system never makes disciplinary decisions: you, the teacher or invigilator, are the final decision-maker."},
    {"kind": "guide", "topic": "guide_reports", "title": "Guide: find reports and results", "source": "README.md", "section": "Product areas", "keywords": ["report", "reports", "where are the reports", "find report", "view report", "download report", "csv", "export", "session history", "history", "past sessions", "previous sessions", "results", "output video", "student report", "where is the report"],
     "text": "Where to find results:\n- Session History: all your monitoring sessions; search, filter and open one.\n- Session report: summary, student states and risk evidence for that session, with a CSV export (one row per tracked student). For uploaded videos you can also open the annotated output video.\n- Reports: the list of reports and exports.\n- Alerts: every risk alert across your sessions, with evidence.\n- Attendance: attendance sessions and their CSV exports (see the attendance guide).\nEverything is private to your account."},
    {"kind": "guide", "topic": "guide_attendance_register", "title": "Guide: register students for attendance", "source": "docs/ATTENDANCE_DESIGN.md", "section": "Student registration", "keywords": ["register student", "register students", "add student", "add students", "enroll", "enrol", "student registration", "reference photo", "add photo", "new student", "enroll students", "student list"],
     "text": "To register a student for attendance:\n1. Open the Attendance pages from the sidebar and go to student registration.\n2. Enter the student's ID, name and class or section.\n3. Upload a clear, front-facing reference photo (one face, good light). More photos can be added later to improve matching.\n4. Save. The system stores a face embedding used only for attendance matching.\nTips: register the whole class before taking attendance (otherwise faces show as UNKNOWN_PERSON), and only register students who have given consent."},
    {"kind": "guide", "topic": "guide_attendance_take", "title": "Guide: take attendance", "source": "docs/ATTENDANCE_DESIGN.md", "section": "Recognition workflow", "keywords": ["mark attendance", "take attendance", "how to mark", "take roll", "roll call", "attendance from photo", "attendance from video", "identify image", "mark present", "mark students present", "start attendance"],
     "text": "To take attendance, choose one of three ways:\n\nA) Live camera\n1. Open Attendance and start Live Attendance.\n2. Allow camera access.\n3. Let students face the camera - a student is confirmed after three matching observations.\n4. Stop the session when done and review the results.\n\nB) Class photo\n1. Upload a class photo for identification.\n2. Check the recognised students.\n3. Confirm the ones that are correct.\n\nC) Recorded video\n1. Upload the video.\n2. Start processing and watch the progress (you can cancel).\n3. Review the results when it finishes.\n\nUnknown faces and low-confidence matches are never forced into a student identity; they stay in the list for you to review."},
    {"kind": "guide", "topic": "guide_attendance_review", "title": "Guide: review and correct attendance", "source": "docs/ATTENDANCE_DESIGN.md", "section": "Human review and confirmation", "keywords": ["confirm attendance", "reject attendance", "correct attendance", "edit attendance", "wrong attendance", "attendance mistake", "low confidence", "manual attendance", "review attendance", "attendance records", "attendance history", "absent", "present"],
     "text": "To review attendance after a run:\n1. Open the attendance session from attendance history.\n2. Each record is present, not seen, unknown, or low-confidence.\n3. For any record you can confirm it, reject it, or edit it manually (for example correct the student or status).\n4. When everything looks right, export the CSV report.\nAll attendance decisions are yours; the system only suggests matches."},
    {"kind": "guide", "topic": "guide_attendance_export", "title": "Guide: export attendance and delete face data", "source": "docs/ATTENDANCE_DESIGN.md", "section": "Reports and retention", "keywords": ["export attendance", "attendance csv", "attendance report", "download attendance", "delete face", "delete biometric", "remove student", "delete student", "delete photos", "privacy attendance", "excel attendance"],
     "text": "Attendance export: open an attendance session and use the CSV export; it contains only your own sessions. Face data: a student's biometric data (photos/embeddings) can be deleted separately from their attendance history, so past attendance records are preserved. A student can also be removed entirely. Do this whenever a student withdraws consent or the retention period ends."},
    {"kind": "guide", "topic": "guide_where_files", "title": "Guide: where are the files stored", "source": "README.md", "section": "Data and persistence", "keywords": ["where are the files", "where are files", "where is the data", "where are videos", "stored", "storage", "folder", "student files", "student data", "database location", "where is it saved", "saved files", "uploaded videos", "student records", "where are student"],
     "text": "Where is everything?\n- In the app: your sessions are in Session History, reports and CSV exports in Session report/Reports, risk alerts and evidence in Alerts, attendance sessions and CSV exports in Attendance. Use these; you do not need to open folders.\n- On the computer/server running EduGuard: the data folder holds the database plus separate folders for uploaded videos, annotated output videos, evidence snapshots, reports and attendance uploads. Ask the project team/administrator for access.\nThese files contain personal data (faces, videos), so access should be limited and retention rules followed (videos 30 days and face data 365 days by default)."},
    {"kind": "guide", "topic": "guide_settings", "title": "Guide: settings", "source": "README.md", "section": "Product areas", "keywords": ["settings", "account settings", "privacy settings", "readiness", "system status", "health check"],
     "text": "Settings: open Settings from the sidebar for account, privacy, readiness and policy information. It shows your account, privacy information and system readiness (API and database status). Changing system configuration such as models, API keys or policy values is done by the project team's developer or admin account, not from the teacher workspace; ask them if something needs changing."},
    {"kind": "guide", "topic": "guide_troubleshooting", "title": "Guide: something is not working", "source": "README.md", "section": "Running the application", "keywords": ["not working", "doesn't work", "does not work", "error", "problem", "issue", "troubleshoot", "stuck", "failed", "fail", "404", "not loading", "blank", "no data", "nothing shows", "can't login", "cannot login", "not starting", "not start", "camera is not", "camera not working", "not opening", "wont open", "won't open", "10048", "engine unavailable", "camera permission", "slow", "crash", "bug"],
     "text": "Quick checks:\n1. Page will not load or shows 404: open /frontend/index.html (the root address / is not the frontend) and make sure the backend is running.\n2. Windows error 10048 (address already in use): the backend is already running; do not start a second copy on port 8000.\n3. Signed out unexpectedly: sign-in lasts about 8 hours; sign in again.\n4. Camera does not start: allow camera permission in the browser and make sure no other app is using the camera.\n5. Processing is slow: use fast_cpu, a shorter video, and close other heavy programs.\n6. Attendance says the recognition engine is unavailable: the face models or dependencies are missing on the server; the system will not invent attendance, so ask the project team to check the model directory.\n7. A model file is missing: the fast pose model falls back to the standard one, but the main model files must be in the models folder.\nIf it still fails, note the page, what you clicked and any message, and tell the project team."},
])

# ---------------------------------------------------------------------------
# People. The authoritative names/roles/links come from the editable project
# profile (backend/chatbot/profile.py); this table adds background text and
# the alias spellings used to recognise a person in a question.
# Fill in "summary" for Zahra Batool and the supervisor when details are ready.
# ---------------------------------------------------------------------------
PROJECT_TITLE = ""  # Set the official FYP title here when finalised.
UNIVERSITY = "The Islamia University of Bahawalpur (IUB), Pakistan"

PEOPLE = [
    {
        "key": "hamayl",
        "display": "Hamayl Zahid",
        "default_role": "Developer",
        "aliases": ["hamayl", "hamail", "hamayal", "hammayl", "zahid"],
        "summary": (
            "Background: Bachelor of Science in Artificial Intelligence student at The Islamia University of Bahawalpur "
            "(January 2023 - present), CGPA 3.96/4.00, position holder, based in Bahawalpur, Pakistan. "
            "Work spans computer vision, NLP and retrieval-augmented generation, with a focus on explainable, reliable AI systems. "
            "Experience: Research Engineer at Pulse (remote, US; forecasting components in an electricity-demand platform, earlier as a Machine Learning Research Intern), "
            "AI Researcher at AI Cadmey (NLP, multimodal and reinforcement-learning prototypes), Computer Vision Intern at ITSolera (object detection and benchmarking pipelines; recognised as Top-Performing Intern) "
            "and at Nexus AI Digital (augmentation, inference optimisation and four production vision modules). "
            "Skills: Python, SQL, C++, JavaScript, PyTorch, TensorFlow, OpenCV, YOLO, pose estimation, object tracking, Hugging Face, LangChain/LangGraph, RAG, FastAPI, Docker, Git. "
            "Other projects: a lightweight dual-attention U-Net for image dehazing, an AI pull-request review system, TabeebAI (Urdu/English voice-to-clinical-notes with Whisper and RAG), "
            "Transformer-based land-cover change detection on Sentinel-2 imagery, and drone-based infrastructure defect detection with YOLOv8. "
            "Honours include the Position Holder Scholarship and the Chief Minister Honhaar Undergraduate Scholarship."
        ),
    },
    {
        "key": "zahra",
        "display": "Zahra Batool",
        "default_role": "Developer",
        "aliases": ["zahra", "zehra", "zahraa", "batool", "batul"],
        "summary": (
            "Background: Artificial Intelligence undergraduate at The Islamia University of Bahawalpur with a strong foundation in AI and a keen interest in research-driven innovation. "
            "Expertise and interests span Machine Learning, Deep Learning, Computer Vision, Natural Language Processing, Generative AI and Agentic AI. "
            "Proficient in Python and C++, with a focus on building intelligent, efficient and practical AI solutions through hands-on projects and continuous learning. "
            "Goal: to contribute to impactful AI research, solve complex real-world problems and grow as an AI researcher and engineer. "
            "GitHub: https://github.com/ZahraBatool2024 ; LinkedIn: https://www.linkedin.com/in/zahra-batool-94673a31a"
        ),
    },
    {
        "key": "supervisor",
        "display": "Dr. Mobeen Shahroz",
        "default_role": "Supervisor",
        "aliases": ["mobeen", "mubeen", "moben", "mubin", "mobin", "sharoz", "shahroz", "sharooz", "shahrooz", "shehroz"],
        "summary": (
            "Lecturer in the Department of Artificial Intelligence, Faculty of Computing, at The Islamia University of Bahawalpur (IUB), with a PhD in Computer Science (IUB, 2024). "
            "Earlier degrees: MS in Computer Science (2020) and MCS (2018) from the Department of Computer Science, Khawaja Fareed University of Engineering and Information Technology (KFUEIT), Rahim Yar Khan. "
            "Previously a Research Assistant at the Fareed Computing and Research Center (KFUEIT) and the Sir Sadiq Research and Computing Center (IUB). "
            "Research interests: Internet of Things (IoT), AI-embedded IoT, medical image classification, bioinformatics, DNA next-generation sequencing, natural language processing, text classification, machine learning and deep learning. "
            "Main contributions: clustering optimisation, neural networks with Hierarchical Attention Modules (HAM), genetic algorithms, HAM-based analysis of opinion text, transformers, and IoT security using deep learning. "
            "Roles: Departmental Coordinator for the Office of Research, Innovation and Commercialization (ORIC), where he encourages Python/AI/IoT student projects and supports the annual AI project exhibition, and Departmental Coordinator for Final Year Project Management. "
            "Contact: mobeen.shahroz@iub.edu.pk; Department of Artificial Intelligence, Faculty of Computing, Baghdad ul Jadeed campus, IUB, Bahawalpur."
        ),
    },
]

# Words that mean "tell me about" and that make a bare name a people question.
SUGGESTED_QUESTIONS = {
    "overview": "What is EduGuard AI",
    "architecture": "How does the monitoring pipeline work",
    "models": "What AI models does EduGuard use",
    "attendance": "How does the attendance system work",
    "performance": "Which CPU processing profiles are implemented",
    "ethics": "What are the ethical safeguards",
    "security": "How is privacy and security handled",
    "exam": "How does Exam Mode work",
    "risk": "How is risk calculated",
}

_STOPWORDS = {"what", "which", "when", "where", "who", "does", "how", "the", "and", "for", "are", "is", "this", "that", "today", "with", "from", "about"}

# Plain-language words a teacher might use -> words used in the documentation.
_SYNONYMS = {
    "absent": ["attendance"], "present": ["attendance"], "roll": ["attendance"], "students": ["student"],
    "cheating": ["exam", "turning", "phone"], "cheat": ["exam", "turning", "phone"], "invigilator": ["exam"], "invigilation": ["exam"],
    "download": ["report", "export"], "export": ["report", "csv"], "pdf": ["report"], "excel": ["csv"],
    "webcam": ["camera", "live"], "cam": ["camera"], "recording": ["video"], "footage": ["video"],
    "enroll": ["register"], "enrol": ["register"], "login": ["sign", "authentication"], "password": ["authentication"],
    "lag": ["cpu", "profile"], "slow": ["cpu", "profile"], "laptop": ["laptop"], "mobile": ["phone"],
}

_VOCAB: set[str] | None = None


def _stem(token: str) -> str:
    return token[:-1] if token.endswith("s") and len(token) > 3 else token


def _vocabulary() -> set[str]:
    global _VOCAB
    if _VOCAB is None:
        words: set[str] = set()
        for doc in KNOWLEDGE:
            blob = f"{doc['title']} {doc['text']} {' '.join(doc.get('keywords', []))}".lower()
            words.update(_stem(w) for w in re.findall(r"[a-z0-9_]+", blob) if len(w) > 3)
        _VOCAB = words
    return _VOCAB


def correct_typos(text: str) -> str:
    """Return text with likely misspellings of known project words repaired."""
    vocab = _vocabulary()
    out = []
    for token in re.findall(r"[a-z0-9_]+|[^a-z0-9_]+", text.lower()):
        if re.fullmatch(r"[a-z]{5,}", token) and _stem(token) not in vocab:
            stem = _stem(token)
            # Letter swaps ("uplaod", "attendnce" style) first, then general closeness.
            swapped = [w for w in vocab if len(w) == len(stem) and w[0] == stem[0] and sorted(w) == sorted(stem)]
            close = [w for w in difflib.get_close_matches(stem, vocab, n=3, cutoff=0.86) if w[0] == stem[0] and abs(len(w) - len(stem)) <= 1]
            match = swapped[:1] or close[:1]
            if match:
                token = match[0]
        out.append(token)
    return "".join(out)


def match_person(text: str) -> dict | None:
    """Return the PEOPLE entry a question names (tolerating spelling variants)."""
    tokens = re.findall(r"[a-z]+", text.lower())
    for person in PEOPLE:
        for token in tokens:
            if len(token) < 4:
                continue
            if token in person["aliases"] or difflib.get_close_matches(token, person["aliases"], n=1, cutoff=0.84):
                return person
    return None


def retrieve(query: str, limit: int = 3, kinds: tuple[str, ...] | None = None) -> list[dict]:
    """Rank knowledge entries for a query.

    By default only the original curated entries ("project") are searched, so
    existing behaviour is unchanged. Pass kinds=("guide",) / ("extra",) for the
    teacher guide and the additional project facts.
    """
    kinds = kinds or ("project",)
    q = query.lower()
    corrected = correct_typos(q)
    raw_terms = re.findall(r"[a-z0-9_]+", (q + " " + corrected).replace("-", " "))
    terms = {_stem(t) for t in raw_terms if len(t) > 2 and t not in _STOPWORDS}
    for term in list(terms):
        terms.update(_SYNONYMS.get(term, []))
    intent_topics = set()
    if any(term in q for term in ("architecture", "pipeline", "system design", "how it works")):
        intent_topics.add("architecture")
    if any(term in q for term in ("model", "models", "ai application", "ai model", "computer vision", "detector", "pose", "tracking")):
        intent_topics.update({"models", "behavior"})
    if any(term in q for term in ("ethical", "ethics", "privacy", "fairness", "responsible")):
        intent_topics.update({"ethics", "security"})
    if any(term in q for term in ("attendance", "face", "recognition", "unknown person")):
        intent_topics.add("attendance")
    if any(term in q for term in ("cpu", "fast", "performance", "speed")):
        intent_topics.add("performance")
    scored = []
    for doc in KNOWLEDGE:
        if doc.get("kind", "project") not in kinds:
            continue
        hay = f"{doc['topic']} {doc['title']} {doc['section']} {doc['text']}".lower()
        score = sum(1 for term in terms if term in hay or (term.endswith("e") and term[:-1] in hay))
        if doc["topic"] in intent_topics:
            score += 20
        # Exact topic terms outrank broad overview matches.
        if doc["topic"] in {"phone_detection", "unknown_person", "capability_matrix", "test_results"}:
            if any(term in q for term in ("phone", "mobile", "unknown", "smiling", "smile", "test result", "tests passed")):
                score += 30
        if doc.get("kind", "project") != "project":
            score += 3 * sum(1 for term in terms if term in doc["title"].lower())
        # Curated keyword phrases (extra/guide entries) are strong signals.
        for phrase in doc.get("keywords", ()):
            pattern = r"(?<![a-z0-9_])" + re.escape(phrase) + r"s?(?![a-z0-9_])"
            if re.search(pattern, q) or re.search(pattern, corrected):
                score += 8
        if score:
            scored.append((score, doc))
    scored.sort(key=lambda pair: pair[0], reverse=True)
    results = []
    for score, doc in scored[:limit]:
        results.append({
            **doc,
            "source_title": doc["title"],
            "source_file": doc["source"],
            "verified_status": "verified",
            "priority": score,
        })
    return results


# Which guide to open for "how do I use this page?" depending on the current page
# (page_context is the URL path, e.g. /frontend/attendance-live.html). Specific pages come first.
PAGE_GUIDES = {
    "attendance-students": "guide_attendance_register", "attendance-identify": "guide_attendance_take",
    "attendance-live": "guide_attendance_take", "attendance-video": "guide_attendance_take",
    "attendance-history": "guide_attendance_review", "attendance-detail": "guide_attendance_review",
    "attendance": "guide_attendance_take", "alerts": "guide_alerts", "reports": "guide_reports",
    "report": "guide_reports", "history": "guide_reports", "new-session": "guide_monitoring",
    "dashboard": "guide_monitoring", "classes": "guide_classes", "settings": "guide_settings",
    "index": "guide_signin",
}
PAGE_PHRASES = ("this page", "this screen", "this section", "current page", "what can i do here", "what is this page", "page guide", "use this")

GUIDE_QUESTIONS = {
    "guide_signin": "How do I sign in", "guide_classes": "How do I create a class",
    "guide_monitoring": "How do I start a monitoring session", "guide_live_monitoring": "How do I monitor with the live camera",
    "guide_mode_profile": "Which mode and profile should I choose", "guide_alerts": "What should I do when I get an alert",
    "guide_reports": "Where are the reports and CSV exports", "guide_attendance_register": "How do I register students for attendance",
    "guide_attendance_take": "How do I mark attendance", "guide_attendance_review": "How do I review and correct attendance",
    "guide_attendance_export": "How do I export attendance", "guide_where_files": "Where are student files stored",
    "guide_settings": "What is in Settings", "guide_troubleshooting": "Something is not working - what can I check",
}


# Follow-up questions offered after an answer. Every entry is itself answerable by the assistant.
MAIN_SUGGESTIONS = ["How do I mark attendance", "Where are the reports", "What should I do when I get an alert", "What is EduGuard AI"]
FOLLOWUPS = {
    "menu": MAIN_SUGGESTIONS,
    "guide_signin": ["How do I create a class", "How do I start a monitoring session"],
    "guide_classes": ["How do I start a monitoring session", "How do I register students for attendance"],
    "guide_monitoring": ["Which mode and profile should I choose", "What should I do when I get an alert", "Where are the reports"],
    "guide_live_monitoring": ["What should I do when I get an alert", "Where are the reports"],
    "guide_mode_profile": ["How do I start a monitoring session", "How does Exam Mode work"],
    "guide_alerts": ["Where are the reports", "How does Exam Mode work"],
    "guide_reports": ["What should I do when I get an alert", "How do I export attendance"],
    "guide_attendance_register": ["How do I mark attendance", "What happens with an unknown person in attendance"],
    "guide_attendance_take": ["How do I review and correct attendance", "How do I export attendance"],
    "guide_attendance_review": ["How do I export attendance", "How do I register students for attendance"],
    "guide_attendance_export": ["How do I mark attendance", "Where are student files stored"],
    "guide_where_files": ["How long are videos kept", "Where are the reports"],
    "guide_settings": ["Something is not working - what can I check"],
    "guide_troubleshooting": ["How do I start a monitoring session", "How do I mark attendance"],
    "person_hamayl": ["Who is Zahra Batool", "Who is the supervisor"],
    "person_zahra": ["Who is Hamayl Zahid", "Who is the supervisor"],
    "person_supervisor": ["Who developed EduGuard AI", "What is EduGuard AI"],
    "person_team": ["Who is Hamayl Zahid", "Who is the supervisor"],
    "overview": ["How does the monitoring pipeline work", "How do I start a monitoring session"],
    "architecture": ["What AI models does EduGuard use", "How does Exam Mode work"],
    "models": ["How does behavior detection work", "Which CPU processing profiles are implemented"],
    "ai_stack": ["How does behavior detection work", "How does the attendance system work", "What is the frontend built with"],
    "behavior": ["How does Exam Mode work", "How is risk calculated"],
    "exam": ["How is risk calculated", "What should I do when I get an alert"],
    "risk": ["How does Exam Mode work", "What should I do when I get an alert"],
    "attendance": ["How do I mark attendance", "What happens with an unknown person in attendance"],
    "unknown_person": ["How do I review and correct attendance", "How does the attendance system work"],
    "database": ["Where are student files stored", "How is privacy and security handled"],
    "performance": ["Which mode and profile should I choose", "How long does processing take"],
    "profile_timings": ["Which mode and profile should I choose"],
    "security": ["What are the ethical safeguards", "Where are student files stored"],
    "ethics": ["Is EduGuard AI suitable for real exams", "How is privacy and security handled"],
    "suitability": ["What are the known limitations", "What are the ethical safeguards"],
    "future_work": ["What is the evaluation plan"],
    "phone_detection": ["How does Exam Mode work", "What AI models does EduGuard use"],
    "test_results": ["What is the evaluation plan"],
}
DEFAULT_FOLLOWUPS = ["How do I get started as a teacher", "What is EduGuard AI"]
TITLE_FOLLOWUPS = (("attendance", "attendance"), ("profile", "person_team"), ("unknown", "unknown_person"), ("database", "database"),
                   ("overview", "overview"), ("technology", "ai_stack"), ("model", "models"), ("suitability", "suitability"), ("validation", "test_results"))