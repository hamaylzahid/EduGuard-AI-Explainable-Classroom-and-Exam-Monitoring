# EduGuard AI
http://127.0.0.1:8000/frontend/index.html
.\venv\Scripts\Activate
$env:DEBUG="true"
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000


EduGuard AI is an explainable classroom and examination monitoring platform for a final-year project. It combines a FastAPI backend, a browser dashboard, computer-vision inference, temporal behavior reasoning, risk events, evidence capture, attendance recognition, and CSV reporting.

The system is decision support for teachers and invigilators. It surfaces observations and evidence for human review. It does not decide that a student cheated, and a risk event must not be treated as a disciplinary verdict.

## Current status

The repository contains a working end-to-end development build with:

- JWT registration, login, owner-scoped records, and authenticated read-only developer diagnostics.
- Monitoring sessions for uploaded videos and live camera input.
- Classroom Mode and Exam Mode with mode-specific behavior and risk policy rules.
- Pose-primary monitoring with object detection, ByteTrack tracking, identity association, temporal smoothing, canonical behavior state, risk scoring, event deduplication, and evidence snapshots.
- Annotated output video generation for uploaded-video sessions.
- WebSocket updates for live session state, alerts, annotated frames, and completion.
- Separate attendance workflows for student enrollment, face embeddings, image identification, live attendance, video attendance, history, and CSV export.
- Classes, session history, reports, alerts, settings, and a developer observability page.
- Three explicit CPU analysis profiles. The timings below are the current observed timings supplied during project testing; they are not a hardware-independent benchmark.

| Profile | Pose schedule | Object schedule | Inference dimension | Intended use | Observed run time |
| --- | ---: | ---: | ---: | --- | ---: |
| `fast_cpu` | Every 3rd frame | Every 8th frame | 416 px | Quick preview and low-power CPU | About 70 seconds |
| `balanced_cpu` | Every 2nd frame | Every 5th frame | 640 px | Normal sessions | About 120 seconds |
| `high_accuracy` | Every frame | Every frame | 768 px | Final evidence and best recall | About 330 seconds |

The measured ordering is expected: `fast_cpu` should generally finish first, `balanced_cpu` should trade speed for quality, and `high_accuracy` should be the slowest. Runtime depends on video length, resolution, CPU, model weights, storage, and background processes. Do not present the three times as universal performance claims.

## Product areas

### Monitoring

1. Create a session from New Analysis.
2. Choose uploaded video or live camera.
3. Choose Classroom Mode or Exam Mode.
4. Select `fast_cpu`, `balanced_cpu`, or `high_accuracy`.
5. Choose an optional class and session name.
6. Start processing and review the dashboard, student states, alerts, timeline, evidence, and final report.

Classroom Mode emphasizes engagement states such as Focused, Writing, Raising Hand, Looking Away, and Group Interaction. Exam Mode preserves its existing integrity rules, including immediate HIGH alerts for valid Turning Around and associated phone detections. Mode rules are implemented in the backend and must not be re-created in the frontend.

### Attendance

Attendance is deliberately separate from monitoring. Its data model and service do not write monitoring tracks, behavior labels, risk events, or monitoring model state.

- Register students with an ID, name, class or section, and reference photo.
- Store face embeddings through the attendance-only face engine.
- Identify one or more students from an image.
- Confirm attendance manually after reviewing recognition results.
- Run live-camera attendance or background video attendance.
- Review present, not-seen, unknown, and low-confidence records.
- Export an owner-scoped CSV report.
- Delete biometric data while preserving attendance history.

The attendance model contract is local SCRFD plus ArcFace through InsightFace/ONNX Runtime when the required model directory and dependencies are available. If the engine is unavailable, the API reports that state and does not fabricate identities or attendance records.

### Developer observability

`developer.html` exposes read-only runtime diagnostics to every signed-in user. It presents API and database status, environment, configured LLM providers, model registry, processing profile, model paths, architecture, and runtime readiness. It remains protected by JWT authentication and must not be made public or used as an unauthenticated health endpoint.

The architecture diagram is maintained in [docs/EDUGUARD_AI_ARCHITECTURE.md](docs/EDUGUARD_AI_ARCHITECTURE.md). It is a Mermaid diagram of browser sources, FastAPI, inference, risk, evidence, attendance, reports, and persistence.

## System architecture

```text
Browser HTML/CSS/JS
  |  JWT-authenticated REST and WebSocket calls
  v
FastAPI routes
  |-- auth, classes, sessions, events, reports, attendance, RAG
  |-- live camera frame endpoint
  |-- WebSocket session updates
  v
Session orchestrator
  |-- decode and resize frame
  |-- pose estimation (person/keypoints)
  |-- object detection (phone and configured objects)
  |-- ByteTrack tracking
  |-- identity association and track confirmation
  |-- canonical behavior state and temporal smoothing
  |-- mode-aware risk policy and event deduplication
  v
Evidence, database, output video, attendance records, CSV reports
```

### Model responsibilities

| Component | Responsibility |
| --- | --- |
| YOLO11 Pose | Primary person and keypoint detection. Standard model: `models/yolo11m-pose.pt`. |
| Fast pose model | Optional `models/yolo11n-pose.pt` for `fast_cpu`; absent weights safely fall back to the standard pose model. |
| EduGuard object detector | Phone and configured classroom object detection from `models/EduGuard-OD-v1.pt`. |
| Phone fallback model | Optional `models/yolo11n.pt` fallback. |
| EduGuard CBA model | Supplementary crop behavior classifier from `models/EduGuard-CBA-v1.pt`. |
| ByteTrack | Frame-to-frame track identity continuity. |
| Attendance SCRFD/ArcFace | Attendance-only face detection and embedding comparison. |
| RAG/LLM providers | Optional policy explanations with deterministic fallback. |

The frontend must display the canonical behavior label supplied by the backend. It should not create a second behavior system by merging conflicting model labels.

## Repository layout

```text
backend/
  api/                 FastAPI route modules and Pydantic schemas
  attendance/          Attendance-only face and video services
  auth/                JWT and role dependencies
  config/              Settings and analysis profile presets
  database/            SQLAlchemy models and database session
  inference/           Feature extraction, canonical state, policies, tracking
  rag/                 Policy sources, retrieval, provider fallback
  services/            Model loading, orchestration, annotation, evidence, reports, WebSockets
  main.py              FastAPI app, startup, health, diagnostics
frontend/
  index.html           Sign-in and registration
  classes.html         Class workspace
  new-session.html     Monitoring source, mode, and profile selection
  dashboard.html       Live monitoring dashboard
  history.html         Monitoring session history
  report.html          Session report and risk evidence
  reports.html         Report list and exports
  alerts.html          Risk alert review
  attendance*.html     Attendance dashboard and workflows
  developer.html       Protected developer observability dashboard
  settings.html        Account, privacy, readiness, and policy settings
  css/                 Shared and page styles
  js/                  API client, sidebar, page behavior
models/                Local model weight files (not committed)
data/                  SQLite database, uploads, evidence, reports, output video
docs/                  Architecture, security, attendance, and redesign documentation
evaluation/            Annotation schema and evaluation documentation
scripts/               Model checks, video runners, diagnostics, cleanup, benchmarks
tests/unit/             Deterministic unit tests
tests/integration/     API, pipeline, WebSocket, attendance, and route tests
```

## Local setup on Windows

Use Python 3.11 or 3.12 for the best compatibility with the computer-vision dependency stack.

```powershell
cd C:\Users\Dr Bia\Desktop\EduGuard-AI-v17\EduGuard-AI
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
```

Place the model weights in `models/` or change the paths in `.env`:

```text
models/EduGuard-OD-v1.pt
models/EduGuard-CBA-v1.pt
models/yolo11m-pose.pt
models/yolo11n-pose.pt       # optional fast profile model
models/yolo11n.pt            # optional phone fallback
```

Before any shared or production deployment, set a long random `SECRET_KEY`, remove real provider keys from tracked files, and keep secrets only in the local environment or a secret manager.

## Running the application

Start the backend from the repository root:

```powershell
.\venv\Scripts\Activate.ps1
$env:DEBUG="true"
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Open the API docs at [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs). The root URL `/` is not the frontend and may return `404`; use `/frontend/index.html` or the static frontend server below.

In a second terminal, serve the frontend:

```powershell
cd C:\Users\Dr Bia\Desktop\EduGuard-AI-v17\EduGuard-AI\frontend
python -m http.server 5500
```

Then open [http://127.0.0.1:5500/index.html](http://127.0.0.1:5500/index.html). The frontend calls `http://127.0.0.1:8000` by default. If the backend is already running, do not start a second process on port 8000; Windows reports error `10048` because the address is already in use.

The frontend can also be opened from FastAPI at [http://127.0.0.1:8000/frontend/index.html](http://127.0.0.1:8000/frontend/index.html), but the separate port 5500 server is the clearest development setup.

## Environment configuration

Important settings include:

| Variable | Purpose | Default |
| --- | --- | --- |
| `ENVIRONMENT` | `development`, `testing`, or `production` | `development` |
| `DEBUG` | FastAPI/debug behavior | `true` |
| `DATABASE_URL` | SQLAlchemy database URL | SQLite in `data/eduguard.db` |
| `INFERENCE_DEVICE` | `cpu` or `cuda` | `cpu` |
| `ANALYSIS_PROFILE` | Default CPU profile | `balanced_cpu` |
| `CORS_ORIGINS` | Allowed browser origins | local development origins |
| `SECRET_KEY` | JWT signing secret | development placeholder; replace it |
| `ACCESS_TOKEN_EXPIRE_MINUTES` | JWT lifetime | `480` |
| `MAX_UPLOAD_MB` | Upload size limit | `500` |
| `VIDEO_RETENTION_DAYS` | Uploaded/evidence video retention | `30` |
| `BIOMETRIC_RETENTION_DAYS` | Face embedding retention | `365` |
| `ALLOW_BIOMETRIC_ENROLLMENT` | Attendance enrollment switch | `true` |
| `GEMINI_API_KEY`, `GROQ_API_KEY`, `LLAMA_BASE_URL` | Optional explanation providers | empty/unconfigured |

Thresholds in `backend/config/settings.py` are engineering defaults and require validation against labelled data before production use. Changing a threshold is a policy decision and should be recorded with the model/configuration version.

## CPU profiles and scheduling

The profile is stored on each monitoring session, so a history record remains reproducible even if the global default changes later.

```python
fast_cpu       = pose every 3 frames, objects every 8 frames, max dimension 416
balanced_cpu   = pose every 2 frames, objects every 5 frames, max dimension 640
high_accuracy  = pose every frame, objects every frame, max dimension 768
```

Tracking still updates every frame using the latest available detections. The behavior engine consumes the canonical temporal state rather than producing a new expensive model result on every frame. The live UI should not imply that every source frame receives a fresh pose and object inference result.

The selected profile is validated by `POST /sessions`. Invalid values are rejected; accepted values are `fast_cpu`, `balanced_cpu`, and `high_accuracy`. The model loader applies the profile when starting both uploaded-video and live-camera processing.

For a useful performance report, record at least:

```text
decode_ms
pose_ms
object_detection_ms
tracking_ms
behavior_ms
database_ms
annotation_ms
encoding_ms
total_ms
processing_fps
```

Compare profiles using the same video, CPU power plan, resolution, model weights, and background load. The current 70/120/330 second figures are useful project measurements, but they should be replaced by repeatable median and percentile benchmarks before being presented as formal evaluation results.

## API surface

All routes below except `/health`, authentication routes, and static assets require a bearer token. Records are owner-scoped by the authenticated user.

### Authentication

```text
POST /auth/register
POST /auth/login
GET  /auth/me
```

The login response supplies the JWT used as `Authorization: Bearer <token>`.

### Classes and monitoring sessions

```text
POST /classes
GET  /classes
GET  /classes/{class_id}

POST /sessions
GET  /sessions
GET  /sessions/history
GET  /sessions/{session_id}
POST /sessions/{session_id}/end
GET  /sessions/{session_id}/students
POST /sessions/{session_id}/tracks/{track_id}/role
GET  /sessions/{session_id}/summary
GET  /sessions/{session_id}/timeline-data
GET  /sessions/{session_id}/tracks/{track_id}/timeline
```

`POST /sessions` accepts the session mode, source type, optional class, session name, and `analysis_profile`.

### Uploaded video and live monitoring

```text
POST /videos/{session_id}/upload
POST /videos/{session_id}/process
POST /videos/{session_id}/process-pose-primary
GET  /videos/{session_id}/file
GET  /videos/{session_id}/output-file
GET  /videos/{session_id}/report.csv

POST /live/{session_id}/start
POST /live/{session_id}/frame
POST /live/{session_id}/stop
WS   /ws/sessions/{session_id}
```

The WebSocket can publish canonical frame state, alerts, annotated frames, errors, and completion. It is an in-memory connection manager and is intended for a single-process development deployment; a multi-worker production deployment needs a shared broker or equivalent fan-out layer.

### Events, evidence, explanations, and reports

```text
GET  /events/session/{session_id}
GET  /events/all
GET  /events/{event_id}
POST /events/{event_id}/review
GET  /events/{event_id}/evidence.jpg
GET  /events/{event_id}/policy
POST /rag/explain/{event_id}
```

### Attendance

```text
GET    /attendance/status
GET    /attendance/students
POST   /attendance/students
DELETE /attendance/students/{student_id}
DELETE /attendance/students/{student_id}/biometric-data
POST   /attendance/students/{student_id}/photos
POST   /attendance/identify-image
POST   /attendance/identify-image/confirm
POST   /attendance/live/start
POST   /attendance/live/{session_id}/frame
POST   /attendance/live/{session_id}/stop
POST   /attendance/live/{session_id}/clear
POST   /attendance/video/upload
POST   /attendance/video/{session_id}/start
GET    /attendance/video/{session_id}/progress
POST   /attendance/video/{session_id}/cancel
GET    /attendance/sessions
GET    /attendance/sessions/{session_id}
GET    /attendance/sessions/{session_id}/report.csv
POST   /attendance/records/{record_id}/confirm
POST   /attendance/records/{record_id}/reject
PATCH  /attendance/records/{record_id}
```

### Health and diagnostics

```text
GET /health
GET /developer/diagnostics
```

`/health` is a safe service health check. `/developer/diagnostics` is read-only but protected and can expose model paths and runtime configuration to authenticated workspace users.

## Data and persistence

The default database is SQLite. Core monitoring tables store users, classes, sessions, tracks, risk events, audit entries, and session summaries. Attendance tables are separate: `attendance_students`, `student_face_embeddings`, `attendance_sessions`, and `attendance_records`.

Media is stored under `data/` by owner/session scope:

```text
data/eduguard.db
data/uploads/
data/output_videos/
data/evidence/
data/reports/
data/attendance_uploads/
```

Do not commit real classroom videos, face images, embeddings, generated reports containing personal data, or model weights. Retention configuration and the cleanup script are intended to reduce unnecessary storage; verify deletion behavior against the deployment policy before relying on it operationally.

## Security and privacy

- Passwords are hashed; JWTs are used for API authentication.
- Database objects and media access are checked against the authenticated owner.
- Developer diagnostics require authentication and are read-only; they do not grant administrative permissions.
- Attendance biometrics are isolated from monitoring data and have a deletion endpoint.
- Uploaded media and evidence should be treated as sensitive personal data.
- Use HTTPS, a secret manager, restricted CORS, short-lived tokens, and a production database outside local development.
- Rotate any provider key that has appeared in a working tree, terminal output, screenshot, or shared archive.
- Run the repository secret scanner before publishing:

```powershell
gitleaks detect --source . --redact
```

See [docs/SECURITY_AND_PRIVACY.md](docs/SECURITY_AND_PRIVACY.md) and [docs/ATTENDANCE_DESIGN.md](docs/ATTENDANCE_DESIGN.md).

## Testing and verification

Run deterministic tests from the repository root:

```powershell
.\venv\Scripts\Activate.ps1
$env:DEBUG="true"
pytest tests\unit -q
pytest tests\integration -q
```

Useful targeted tests include:

```powershell
pytest tests\unit\test_analysis_profiles.py -q
pytest tests\unit\test_exam_mode_policy.py -q
pytest tests\unit\test_canonical_state.py -q
pytest tests\integration\test_live_routes.py -q
pytest tests\integration\test_websocket.py -q
pytest tests\integration\test_api_flow.py -q
```

Model and video checks:

```powershell
python scripts\verify_models.py
python scripts\test_pose_to_cba.py --dir samples
python scripts\run_video.py --video "path\to\video.mp4" --mode EXAM_MODE --annotate
python scripts\diagnose_tracking.py --video "path\to\video.mp4"
python scripts\diagnose_crops.py --video "path\to\video.mp4" --max-samples 20
```

The automated suite verifies contracts and deterministic behavior. It cannot prove model accuracy without representative labelled classroom and exam media. If an integration test expects progressive annotated-frame messages while CPU uploaded-video processing intentionally suppresses them, treat that as an explicit contract decision and update the test or implementation deliberately.

## Evaluation plan

The `evaluation/` directory contains the annotation schema and evaluation notes. A defensible AI evaluation should include:

1. Consent-cleared classroom and exam images/videos.
2. Frame sampling with source video, timestamp, and split metadata.
3. Human labels for person boxes, objects, identity, behavior, and risk-relevant events.
4. Train, validation, and held-out test splits grouped by source video.
5. Precision, recall, F1, confusion matrix, missed-event rate, false alerts per hour, and attendance identification accuracy.
6. Separate evaluation of known students, unknown people, low-quality faces, occlusion, lighting, camera angle, and crowded scenes.
7. CPU profile comparison using identical media and repeated runs.

The workflow is:

```text
Provide consent-cleared media
  -> extract and sample frames
  -> generate preliminary model labels
  -> human review and correction
  -> calculate metrics
  -> publish benchmark report with model/config versions
```

Preliminary model predictions are not ground truth. A human must verify labels before any accuracy claim is included in the SRS, SDD, thesis, viva, or portfolio.

## SRS and SDD handoff outline

This repository can support the following documentation structure.

### Software Requirements Specification

- Purpose, scope, stakeholders, and terminology.
- Functional requirements for authentication, classes, monitoring, alerts, evidence, reports, attendance, privacy, and developer observability.
- Non-functional requirements for performance, availability, security, usability, accessibility, auditability, and data retention.
- User roles: teacher/owner, developer/admin, and unauthenticated visitor.
- API contracts, validation rules, error behavior, and state transitions.
- Mode-specific policy rules and human-review boundaries.
- Dataset, consent, and evaluation requirements.

### Software Design Description

- System context and architecture diagram.
- Frontend page map and shared UI components.
- FastAPI route and dependency structure.
- Database entities and owner-scoped relationships.
- Inference pipeline sequence and scheduling profiles.
- Canonical behavior state and temporal reasoning.
- Risk event lifecycle, evidence capture, WebSocket messages, and report generation.
- Attendance isolation and biometric deletion flow.
- Deployment topology, configuration, logging, monitoring, and recovery.

Use [docs/EDUGUARD_AI_ARCHITECTURE.md](docs/EDUGUARD_AI_ARCHITECTURE.md), [docs/SECURITY_AND_PRIVACY.md](docs/SECURITY_AND_PRIVACY.md), [docs/ATTENDANCE_DESIGN.md](docs/ATTENDANCE_DESIGN.md), and [docs/FRONTEND_REDESIGN_HANDOFF.md](docs/FRONTEND_REDESIGN_HANDOFF.md) as supporting documents.

## Known limitations and next priorities

- Current timings are single-project measurements, not statistically repeated benchmarks.
- Model accuracy, risk thresholds, attendance thresholds, and false-alert rates require a consent-cleared labelled dataset.
- SQLite and the in-memory WebSocket manager are suitable for a single-process FYP demonstration, not horizontal production scaling.
- Live camera and model performance depend strongly on the host CPU and browser camera permissions.
- RAG providers are optional; deterministic explanations are used when providers are unavailable.
- Cleanup and retention jobs must be scheduled in deployment; configuration alone does not guarantee deletion.
- Real model weights must remain outside source control.

Recommended next engineering steps are repeatable profile benchmarking, migrations for production database changes, structured JSON logs, durable background-job state, retry/cancellation recovery, automated browser checks, and a labelled evaluation set.

## License and responsible use

Add the project license and institutional data-use approval before public distribution. Obtain consent for visible faces, limit access to authorized staff, retain only what is needed, and provide a human review path for every alert and attendance decision.

