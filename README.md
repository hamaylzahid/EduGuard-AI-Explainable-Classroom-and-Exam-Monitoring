<div align="center">

# EduGuard AI
### Explainable Smart Classroom and Examination Monitoring System

**An integrated AI-powered monitoring platform combining pose-primary temporal behaviour analysis, object detection, evidence-based risk assessment, IUB policy-grounded RAG explanations, face-recognition attendance, and human-in-the-loop review.**

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![React](https://img.shields.io/badge/React-19-61DAFB?logo=react&logoColor=black)](https://react.dev/)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Ultralytics](https://img.shields.io/badge/Ultralytics-YOLO11-111F68)](https://www.ultralytics.com/)
[![ByteTrack](https://img.shields.io/badge/Tracking-ByteTrack-blue)]()
[![SQLite](https://img.shields.io/badge/Database-SQLite-003B57?logo=sqlite&logoColor=white)](https://www.sqlite.org/)
[![Computer Vision](https://img.shields.io/badge/AI-Computer_Vision-6C5CE7)]()
[![RAG](https://img.shields.io/badge/Explainability-Policy--Grounded_RAG-8E44AD)]()

**Research Project · Software Engineering · Artificial Intelligence · Computer Vision · Explainable AI**

Developed at **The Islamia University of Bahawalpur (IUB), Pakistan**  
Department of Artificial Intelligence


</div>

---

## Abstract

Classroom and examination monitoring is a complex visual understanding problem. Identifying a student's posture or detecting an object is not sufficient to determine what is happening in a learning environment. Meaningful monitoring requires persistent student tracking, temporal behaviour analysis, object-to-person association, institutional context, traceable evidence, and human oversight.

**EduGuard AI** is an integrated smart classroom and examination monitoring platform developed to address these requirements. Its monitoring pipeline uses a fine-tuned YOLO11 pose model with ByteTrack to estimate human pose and maintain student tracks across video frames. A pose-primary temporal behaviour engine analyses posture and movement, while a dedicated object detector identifies classroom objects and associates them with nearby students. An explicit, mode-aware risk policy evaluates sustained or relevant observations and generates reviewable events with captured visual evidence.

A key contribution is the integration of **Retrieval-Augmented Generation grounded in IUB and relevant HEC policy sources**. Instead of allowing a language model to determine whether misconduct has occurred, the system first evaluates observations through its deterministic risk rules. The RAG explanation layer then retrieves applicable policy context and produces a structured explanation covering the evidence, applicable policy, reasoning, and recommended review action. When an LLM provider is unavailable, a deterministic explanation fallback is used.

The platform also includes face-recognition attendance using SCRFD and ArcFace, uploaded-video and live-camera monitoring, a React-based teacher workspace, a developer console, reporting, audit logging, and immutable human review records. EduGuard AI is designed as a decision-support system: it identifies events that may require attention, but the final interpretation remains with the human reviewer.

## At a Glance

| Area | Implementation |
|---|---|
| Monitoring modes | Classroom Mode and Exam Mode |
| Video input | Uploaded video and live webcam |
| Pose estimation | Fine-tuned YOLO11m-pose |
| Multi-person tracking | ByteTrack |
| Object detection | EduGuard-OD-v1 |
| Behaviour analysis | Pose-primary temporal engine and supplementary classifier |
| Risk assessment | Deterministic, mode-aware temporal policy |
| Explainability | IUB/HEC policy-grounded RAG |
| Face recognition | SCRFD and ArcFace |
| Backend | Python, FastAPI, SQLAlchemy |
| Frontend | React 19, JavaScript/JSX, HTML, CSS |
| Database | SQLite |
| Human oversight | Evidence-backed, immutable teacher reviews |

## 1. The Problem and Research Motivation

Automated classroom monitoring systems can identify people, objects, or isolated actions, but these detections do not necessarily explain the context or significance of an observed event. A phone detected near a student, for example, is not automatically proof of phone usage or misconduct. Similarly, a student looking away or changing posture should not independently trigger a disciplinary conclusion.

EduGuard AI approaches the problem as a connected perception, reasoning, and review workflow:

- **Who is being observed?** Persistent tracking associates observations with a consistent anonymous student track.
- **What is happening?** Pose estimation, temporal behaviour analysis, and object detection provide complementary visual evidence.
- **Does it require attention?** A configurable risk policy evaluates behaviour, persistence, object evidence, and monitoring mode.
- **Which institutional rules are relevant?** Policy retrieval connects an event with applicable IUB/HEC sources.
- **What should happen next?** A structured explanation supports a teacher's review without making an automated disciplinary decision.

The central research and engineering objective is to move beyond isolated visual predictions towards **context-aware, explainable, evidence-supported monitoring with human oversight**.

## 2. System Architecture

```text
                 VIDEO / LIVE WEBCAM
                         |
                         v
                 FASTAPI SESSION LAYER
                         |
                         v
               YOLO11m-POSE + BYTETRACK
                 |               |
                 v               v
            Pose Keypoints   Persistent Track IDs
                 |               |
                 +-------+-------+
                         |
                         v
                 IDENTITY RESOLUTION
                         |
                         v
              FULL-FRAME OBJECT DETECTOR
                         |
                         v
              OBJECT-TO-STUDENT ASSOCIATION
                         |
                         v
             POSE-PRIMARY TEMPORAL ANALYSIS
                         |
                         v
              EXTENDED BEHAVIOUR RULES
                         |
                         v
             MODE-AWARE TEMPORAL RISK POLICY
                         |
                         v
                  EVENT GENERATION
                         |
             +-----------+-----------+
             |                       |
             v                       v
       EVIDENCE CAPTURE       POLICY RETRIEVAL
             |                       |
             |                 IUB / HEC SOURCES
             |                       |
             |                       v
             |                RAG EXPLANATION
             |                       |
             +-----------+-----------+
                         |
                         v
               TEACHER REVIEW WORKSPACE
                         |
              +----------+----------+
              |          |          |
              v          v          v
           CONFIRM    FURTHER     DISMISS
                      REVIEW
```

The attendance subsystem operates separately:

```text
REFERENCE PHOTOS / LIVE CAMERA / ATTENDANCE VIDEO
                         |
                         v
                 SCRFD FACE DETECTION
                         |
                         v
                 ARCFACE EMBEDDINGS
                         |
                         v
                SIMILARITY MATCHING
                         |
                         v
              CONFIDENCE AND AMBIGUITY
                     ASSESSMENT
                         |
                         v
                 TEACHER CONFIRMATION
                         |
                         v
                ATTENDANCE RECORDS
```

## 3. Core AI Components

### 3.1 Pose Estimation with YOLO11m-pose

A fine-tuned YOLO11m-pose model serves as the primary person and pose perception component. It extracts person bounding boxes and 17 human body keypoints, providing the geometric information used by the primary behaviour engine.

The pose-primary design makes behaviour interpretation more transparent by deriving key signals from body-keypoint relationships rather than relying exclusively on a black-box behaviour classification output.

### 3.2 Multi-Object Tracking with ByteTrack

ByteTrack maintains track identities across consecutive frames. Since tracker IDs can change after missed detections or occlusion, EduGuard AI includes an identity-resolution mechanism to associate reappearing tracks with recently observed identities.

A confirmation gate prevents short-lived detections from immediately becoming persistent student records. Monitoring observations, event histories, and reports use confirmed canonical track identities rather than treating every raw tracker ID as a separate student.

Student labels such as `Student-003` are anonymous monitoring identifiers, not face identities.

### 3.3 Object Detection: EduGuard-OD-v1

A dedicated full-frame object detector identifies relevant classroom objects and provides additional evidence for behaviour interpretation.

The documented detector classes are:

| # | Object class | # | Object class |
|---:|---|---:|---|
| 1 | Mobile phone | 11 | Lecture notes |
| 2 | Book | 12 | Markers |
| 3 | Calculator | 13 | Mouse |
| 4 | Laptop | 14 | PC |
| 5 | Bag | 15 | Pen |
| 6 | Pencil | 16 | Screen |
| 7 | Charging cable | 17 | Student ID card |
| 8 | Earphones | 18 | Wallet |
| 9 | Glasses | 19 | Watch |
| 10 | Keyboard | 20 | Water bottle |

Detected objects are associated with nearby person tracks using spatial proximity. Object presence and object usage are treated as separate signals: for example, detecting a phone near a student does not by itself establish that the student is using it.

### 3.4 Behaviour Recognition

EduGuard AI combines pose-primary temporal analysis with an additive extended-rule engine. The primary behaviour label and secondary behaviour flags are deliberately separated: a student can have a primary label such as `Writing` while also having a phone detected nearby.

The documented behaviour categories and flags are:

| # | Behaviour | Analysis approach |
|---:|---|---|
| 1 | Focused | Pose-based evidence of forward or attentive posture |
| 2 | Writing | Head-down posture combined with active wrist movement |
| 3 | Looking Away | Persistent sideways head-orientation proxy |
| 4 | Raising Hand | Wrist position relative to shoulder |
| 5 | Standing | Torso geometry relative to the student's baseline |
| 6 | Turning Around | Stronger and more persistent head-orientation change |
| 7 | Sleeping | Sustained head-down posture with minimal wrist activity |
| 8 | Reading | Head-down posture with nearby book or notes and non-writing wrist activity |
| 9 | Mobile Phone | Associated phone detection, with usage assessed separately |
| 10 | Laptop | Associated laptop detection, with usage assessed separately |
| 11 | Earphones | Earphone object association |
| 12 | Peer Interaction | Proximity and orientation between student tracks |
| 13 | Group Interaction | Multi-student proximity and interaction cues |
| 14 | Object Interaction | Hand proximity to an associated object |

**Behaviour classifier:** The supplementary EduGuard-CBA-v1 classifier has seven documented classes: `Looking_Forward`, `Raising_Hand`, `Reading`, `Sleeping`, `Standing`, `Turning_Around`, and `Writing`. It is optional and does not override the pose-primary behaviour label.

*The supplied implementation documentation explicitly identifies 14 named primary/extended behaviour categories. The seven classifier outputs overlap with these categories; they are not seven additional unique behaviours.*

### 3.5 Temporal Behaviour Analysis

Behaviour decisions use observations across multiple frames rather than treating each frame as an independent final judgement.

The pose-primary engine derives image-space geometric signals, including:

- Head orientation relative to shoulder position and width.
- Head-down movement relative to an upright reference.
- Wrist displacement over recent frames.
- Raised-wrist detection to distinguish gestures from writing-like movement.
- Temporal persistence and label stabilisation.

A temporal stabiliser reduces label flicker by considering recent behaviour history before changing the displayed label. When keypoints are missing or insufficient, the engine can return `insufficient_evidence` rather than inventing a behaviour.

The extended rule engine adds secondary flags without mutating the primary label.

## 4. Risk Assessment and Event Generation

EduGuard AI uses a deterministic, configurable, mode-aware risk policy. Model confidence is not treated as the probability that a student has committed misconduct.

The documented default alert conditions are:

| Condition | Classroom Mode | Exam Mode |
|---|---|---|
| Mobile phone detected or in use | High-risk alert | High-risk alert |
| Confirmed Turning Around | Not an alert trigger | High-risk alert |
| Sleeping sustained for 5 seconds | High-risk alert | Not an alert trigger |
| Earphones sustained for 3 seconds | High-risk alert | Not an alert trigger |
| Insufficient pose evidence | Uncertain | Uncertain |
| Other observations | Evaluated under configured policy | Evaluated under configured policy |

The distinction between modes allows the system to apply different monitoring rules to classroom engagement and examination integrity.

### Temporal Event Management

The event engine converts continuing risk observations into reviewable events through:

- Event deduplication and merging.
- Start and end video timestamps.
- Cooldown periods to prevent repeated alerts for the same continuing pattern.
- Event closure at the end of processing.
- Evidence snapshots associated with persisted events.

Each persisted event can retain its detected reasons, associated track, risk information, and evidence image.

## 5. Evidence-Based Explainability: IUB Policy-Grounded RAG

One of EduGuard AI's central contributions is the integration of a policy-aware Retrieval-Augmented Generation layer with the monitoring pipeline.

The system does not ask an LLM to decide whether a student has violated a rule. Risk assessment is performed by the deterministic policy engine first. The RAG component is responsible for retrieving relevant institutional context and explaining the already-generated event.

### Policy Knowledge Base

The documented knowledge base contains **11 seeded sources**, comprising 10 IUB/HEC sources and one classroom mobile-phone rule. The institutional material covers relevant areas such as:

- Examination Division regulations.
- Discipline Committee context.
- Academic Council material.
- Plagiarism and research-integrity guidance.
- Relevant classroom monitoring rules.

Sources carry scope and status information so the system can distinguish authoritative institutional material from narrower classroom rules.

### RAG Explanation Workflow

```text
       DETECTED AND PERSISTED EVENT
                    |
                    v
          DETERMINISTIC RISK POLICY
                    |
                    v
           EVENT REASONS AND EVIDENCE
                    |
                    v
             POLICY RETRIEVAL
                    |
                    v
        RELEVANT IUB / HEC SOURCES
                    |
                    v
           CONTEXTUALIZED PROMPT
                    |
                    v
          OPTIONAL LLM GENERATION
                    |
                    v
        STRUCTURED EVENT EXPLANATION
```

The generated explanation follows four structured sections:

| Section | Purpose |
|---|---|
| Evidence | Describes the observations recorded by the monitoring system |
| Applicable Policy | Identifies relevant retrieved institutional or classroom guidance |
| Reasoning | Explains the relationship between the evidence and retrieved context |
| Recommended Action | Suggests an appropriate human review step |

### LLM Provider Integration

The explanation service supports optional providers:

- Google Gemini.
- Groq.
- Local Llama through an Ollama-style server.

The provider chain attempts configured services with a timeout. If no provider is configured or all providers fail, a deterministic explanation fallback is generated and the unavailability of the LLM is recorded honestly.

**Important distinction:** The language model explains the event; it does not create the risk decision, establish intent, or impose a disciplinary penalty.

## 6. Human-in-the-Loop Review and Auditability

Automated observations are not treated as final findings. Teachers can review an event and record one of the supported decisions:

- `CONFIRMED_CHEATING`
- `SUSPICIOUS_FURTHER_REVIEW`
- `DISMISSED_FALSE_ALARM`

The original AI event remains separate from the teacher's review. Review records are immutable, and a second review of the same event is refused. Review actions are also recorded in the audit log.

This separation preserves the distinction between:

1. What the computer vision system observed.
2. What the deterministic risk policy flagged.
3. What the policy explanation retrieved and communicated.
4. What the human reviewer ultimately decided.

## 7. Face-Recognition Attendance

EduGuard AI includes a separate attendance subsystem using InsightFace's SCRFD face detector and ArcFace embeddings.

### Enrollment and Recognition

Teachers can register students using reference photographs. The system extracts face embeddings and compares observed faces against registered student representations using cosine similarity.

Uncertain or ambiguous matches are not silently accepted as confirmed identities; they can be sent for teacher review.

### Attendance Methods

| Method | Functionality |
|---|---|
| Image-based attendance | Identify faces in an uploaded image and confirm selected matches |
| Live-camera attendance | Process camera frames and mark students present after repeated recognition |
| Video-based attendance | Sample uploaded video and produce attendance records for registered students |

Attendance records support statuses such as `PRESENT`, `ABSENT`, `UNKNOWN`, `LOW_CONFIDENCE`, `MANUALLY_CONFIRMED`, and `REJECTED`.

Face-recognition attendance is separate from anonymous student tracking in the monitoring pipeline.

## 8. Full-Stack Software Engineering

EduGuard AI is not only a collection of AI models. It integrates the perception and reasoning components into a full-stack application with authentication, data persistence, real-time communication, reporting, and administrative controls.

### Backend

| Technology | Role |
|---|---|
| Python | Core application and AI pipeline |
| FastAPI | REST API and WebSocket services |
| SQLAlchemy | Database ORM |
| SQLite | Default relational database |
| Pydantic | Request validation and configuration |
| JWT | Authentication |
| OpenCV | Video processing and evidence annotation |
| PyTorch / Ultralytics | Deep learning and YOLO inference |
| InsightFace / ONNX Runtime | Face recognition |

### Frontend

| Technology | Role |
|---|---|
| React 19 | Component-based user interface |
| JavaScript / JSX | Frontend application logic |
| HTML and CSS | Structure and styling |
| esbuild | Frontend bundling and build |
| Native WebSocket | Real-time monitoring updates |
| Browser Media APIs | Live camera access |

### Main Application Modules

- **Teacher Workspace:** Classroom sessions, examination sessions, monitoring dashboards, alerts, event history, and reports.
- **Live Monitoring:** Camera-frame processing and real-time track and behaviour updates.
- **Video Analysis:** Background video processing, annotated output, evidence images, and CSV reports.
- **Attendance Management:** Student enrollment, face recognition, attendance sessions, and analytics.
- **Policy Explanation:** Retrieved policy context and structured event explanations.
- **Project Assistant:** Retrieval-based assistant for project information and teacher guidance.
- **Developer Console:** Diagnostics, configuration, provider testing, user management, retention controls, and audit logs.

## 9. Database, Reporting, and Evidence

The documented database design contains 16 SQLAlchemy tables across monitoring, platform management, and attendance.

Monitoring records include users, classes, sessions, canonical student tracks, behaviour observations, state snapshots, risk events, evidence, teacher reviews, audit logs, policy documents, and project profiles. Attendance has separate student, face-embedding, session, and attendance-record tables.

The system supports:

- Annotated output videos for uploaded-video analysis.
- Evidence snapshot images associated with monitoring events.
- Per-session CSV reports.
- Attendance CSV exports.
- Session history and aggregate reporting.
- Behaviour timelines and track-level monitoring history.
- Audit records for important review and administrative actions.

Evidence snapshots are still images; the documented implementation does not claim to generate video clips for every event.

## 10. Evaluation and Performance Reporting

The implementation documentation describes configurable processing profiles:

| Profile | Intended use |
|---|---|
| `fast_cpu` | Reduced inference frequency and resolution for faster CPU processing |
| `balanced_cpu` | Default balance between processing cost and visual detail |
| `high_accuracy` | More frequent inference at higher image resolution |

The project documentation also records individual development-machine observations for one test video:

| Profile | Recorded processing time |
|---|---:|
| `fast_cpu` | About 70 seconds |
| `balanced_cpu` | About 120 seconds |
| `high_accuracy` | About 330 seconds |

These are single development observations, not controlled benchmarks or hardware-independent performance claims.

No model accuracy, precision, recall, or detection-rate figures are claimed in this README because the supplied implementation documentation does not provide a validated quantitative evaluation for those metrics.

## 11. Security, Privacy, and Responsible Use

EduGuard AI is designed as a supervised decision-support system. Its architecture includes several safeguards:

- Password hashing and JWT-based authentication.
- Role-based access for teachers, developers, and administrators.
- Teacher-level ownership checks on records.
- Authenticated WebSocket access.
- Separate storage of AI events and human review decisions.
- Audit logging for reviews and important administrative actions.
- Configurable retention of uploaded videos, evidence, and biometric data.
- Separate deletion of student biometric data.
- Server-side validation of attendance confirmation results.
- Policy-grounded explanations that must not invent institutional rules.

The documented default retention periods are 30 days for video and evidence files and 365 days for biometric data. These are configurable defaults, not universal retention requirements.

A monitoring alert is not proof of misconduct. Final interpretation and consequential decisions must remain under appropriate human oversight.

## 12. Limitations and Future Work

### Known Limitations

- Pose-derived head orientation and standing are image-space estimates, not full 3D pose or intent recognition.
- Identity stitching is heuristic and may be affected by close interactions or prolonged occlusion.
- Object association uses spatial proximity and cannot independently prove ownership or usage.
- Behaviour and risk thresholds are configurable engineering defaults, not scientifically validated universal thresholds.
- Face-recognition thresholds require broader validation across lighting, pose, camera quality, and demographic variation.
- Live processing performance depends on hardware and may be constrained on CPU-only systems.
- The policy knowledge base is limited to its indexed institutional and classroom sources; retrieved context should not be treated as a substitute for official policy interpretation.
- The current architecture uses SQLite and in-memory processing jobs and is intended for a project-scale deployment rather than an unmodified large-scale cloud deployment.

### Future Directions

- Quantitative evaluation of behaviour recognition and object detection on independently annotated datasets.
- Robustness testing across classrooms, camera placements, lighting conditions, and student densities.
- Improved temporal modelling for subtle and complex behaviours.
- Stronger multi-person re-identification under occlusion.
- More rigorous evaluation of object-to-student association.
- Retrieval-quality and faithfulness evaluation for institutional policy explanations.
- Validation of attendance recognition thresholds across varied real-world conditions.
- Expanded deployment support and scalable job processing.
- More comprehensive explainability and reviewer-feedback analysis.

## 13. Project Contribution

EduGuard AI brings several interconnected capabilities into one software engineering and AI research platform:

1. **Pose-primary temporal perception:** Behaviour analysis grounded in interpretable pose geometry and temporal persistence.
2. **Complementary object intelligence:** Object detection and student association provide additional evidence beyond posture alone.
3. **Mode-aware risk assessment:** Classroom and examination monitoring use distinct, configurable alert policies.
4. **Institutional-policy-grounded RAG:** Retrieved IUB/HEC context supports structured explanations of flagged events.
5. **Human-centred decision support:** Evidence, AI observations, explanations, and teacher decisions remain distinguishable and auditable.
6. **Integrated attendance:** SCRFD and ArcFace provide a separate face-recognition attendance workflow.
7. **Complete application engineering:** A React and FastAPI application connects inference, persistence, authentication, reporting, real-time updates, and administrative controls.

The broader objective is to demonstrate how computer vision, temporal reasoning, institutional knowledge retrieval, and human oversight can be integrated into a practical and explainable educational monitoring system.

---


[GitHub](https://github.com/hamaylzahid) · [LinkedIn](https://www.linkedin.com/in/hamaylzahid/)

---

<div align="center">

**EduGuard AI**

*From visual observations to policy-grounded explanations and human-reviewed decisions.*

</div>
