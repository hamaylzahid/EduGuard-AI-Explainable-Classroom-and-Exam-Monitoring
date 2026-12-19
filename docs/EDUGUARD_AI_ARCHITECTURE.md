# EduGuard AI architecture

This diagram reflects the current application flow. The browser talks to FastAPI through authenticated REST/WebSocket routes. Monitoring sessions pass through the inference and temporal reasoning pipeline before events, evidence, attendance, and reports are persisted.

```mermaid
flowchart LR
  subgraph Client[Browser client]
    UI[EduGuard AI frontend\nHTML · CSS · JavaScript]
    Camera[Live camera]
    Upload[Uploaded video]
  end

  subgraph API[FastAPI application]
    Auth[JWT authentication]
    Routes[REST API routes\nSessions · classes · events · attendance]
    Socket[WebSocket session updates]
    Orchestrator[Session orchestrator]
  end

  subgraph Vision[Computer vision pipeline]
    Decode[Frame decoding]
    Pose[Pose estimation]
    Objects[Object detection\nphone · laptop · earphones]
    Track[Multi-object tracking\nByteTrack]
    Associate[Identity association]
    Behavior[Behavior inference\ncanonical student state]
    Temporal[Temporal smoothing\nand persistence]
    Risk[Risk policy engine]
  end

  subgraph Outputs[Evidence and product outputs]
    Events[Risk events]
    Evidence[Evidence snapshots\nand annotated video]
    Attendance[Attendance and identity]
    Reports[CSV reports and summaries]
    RAG[Policy explanation layer\nRAG / deterministic fallback]
  end

  subgraph Data[Persistence]
    DB[(SQLite / database)]
    Files[(Uploaded media\nand evidence files)]
  end

  Camera --> UI
  Upload --> UI
  UI --> Auth --> Routes
  UI <-->|live session updates| Socket
  Routes --> Orchestrator
  Orchestrator --> Decode
  Decode --> Pose
  Decode --> Objects
  Pose --> Track
  Objects --> Track
  Track --> Associate --> Behavior --> Temporal --> Risk
  Risk --> Events
  Decode --> Evidence
  Associate --> Attendance
  Events --> RAG
  Events --> Reports
  Events --> DB
  Attendance --> DB
  Reports --> DB
  Evidence --> Files
  Routes --> DB
  Routes --> Files
  Events --> Socket
  Reports --> UI
  Attendance --> UI
  Evidence --> UI

  classDef client fill:#e7f0ff,stroke:#326bd1,color:#102d62
  classDef api fill:#eaf8f3,stroke:#15916e,color:#0a5d49
  classDef vision fill:#fff4e8,stroke:#e08a2e,color:#7d4812
  classDef output fill:#ffecef,stroke:#dc4b68,color:#842239
  classDef data fill:#f0edff,stroke:#8067d8,color:#44328b
  class UI,Camera,Upload client
  class Auth,Routes,Socket,Orchestrator api
  class Decode,Pose,Objects,Track,Associate,Behavior,Temporal,Risk vision
  class Events,Evidence,Attendance,Reports,RAG output
  class DB,Files data
```

## Processing responsibilities

| Layer | Responsibility |
| --- | --- |
| Browser client | Session setup, live camera capture, video upload, monitoring views, attendance, reports |
| FastAPI application | Authentication, owner-scoped data access, session lifecycle, streaming updates, file access |
| Vision pipeline | Pose and object inference, tracking, identity association, behavior labels, temporal stabilization |
| Risk and explanation | Mode-specific risk rules, evidence-backed events, policy explanations, deterministic fallback |
| Persistence | Session metadata, students, attendance records, events, audit records, media and evidence files |

