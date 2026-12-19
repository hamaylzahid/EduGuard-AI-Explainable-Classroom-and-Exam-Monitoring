# EduGuard AI — Implementation Status

Last updated: this build session (container has no persistent history from
prior sessions — see "Environment note" below).

## Environment note (read first)

This build was produced inside a fresh sandbox container with **no access
to your local Windows/VS Code filesystem**. That means:
- The "existing Streamlit prototype" and any prior code referenced in the
  master prompt (§7) do not exist in this environment. Nothing here was
  copied from it — the temporal-suspicion/pose-metrics *concepts* were
  reimplemented from the specification text only.
- No `.pt` model weights exist here. All model-dependent phases are
  `BLOCKED_EXTERNAL_MODEL` (confirmed by actually running
  `scripts/verify_models.py`, not assumed).
- This is phase 1 of what is realistically a multi-session build given the
  scope of the master prompt (16 phases, full backend+frontend+ML
  pipeline). Work continues automatically in follow-up turns per your
  instruction not to stop and ask after every few files.

## Update — Looking-Away risk fix, real dual video panels, light theme

**Fixed both failures from your real-machine test run:**
- Video route: a genuine regression from an earlier backgrounding change —
  video-file validation had moved into the background thread, so a bad
  video always returned 200 instead of failing fast. Restored synchronous
  open+FPS validation before backgrounding.
- Live route: not a backend bug — that test asserted "no weights -> 503"
  but you have real weights, so 200 is correct. Rewrote the test to check
  the real environment instead of a false assumption.
- `lap` added to `requirements.txt` to stop the runtime auto-install.

**Fixed the Looking-Away risk bug for real** (`backend/behavior/temporal_risk.py`):
reproduced it first (confirmed LOW even in EXAM_MODE), then added an
explicit EXAM_MODE-only policy — a confirmed (already temporally-stabilized)
Looking-Away detection now escalates immediately to HIGH/CRITICAL.
CLASSROOM_MODE untouched, verified by test. RAG was a real gap too — the
prompt never retrieved from the seeded IUB policy knowledge base at all;
built real (keyword-based, honestly not vector search) retrieval and
restructured the explanation into Evidence/Applicable policy/Reasoning/
Recommended action, fixed in both the LLM and deterministic-fallback paths.
Proven end-to-end with a real test: confirmed Looking-Away in EXAM_MODE →
HIGH → persisted event → RAG explanation citing real `SRC-IUB-02`/`SRC-IUB-09`.

**New: real "AI Output" live preview and real "Input Video" playback**
(the two hard frontend requirements from your spec):
- `backend/services/frame_annotation.py` — shared drawing/encoding logic
  (same as `scripts/run_video.py`'s saved output), unit-tested with real
  cv2 drawing/JPEG encoding, no weights needed.
- Wired into both the background video-processing loop and the live-camera
  frame endpoint — every processed frame now broadcasts an
  `annotated_frame` WebSocket message (base64 JPEG) alongside the existing
  `frame_update`/`alert` messages. Found and fixed a real bug while testing
  this: an annotation/encoding failure could crash the entire processing
  loop instead of just skipping that frame's preview — now wrapped
  defensively, proven with a test using a realistic (not string-placeholder)
  fake frame.
- New `GET /videos/{id}/file` endpoint serves the real uploaded video for
  playback (fetched via JS with the auth header into a blob URL, since a
  plain `<video src>` can't send custom headers) — 3 new tests including
  ownership isolation.
- `dashboard.html` rewritten: real side-by-side Input/AI-Output panels, a
  pipeline diagram, and a student detail modal built from genuinely
  accumulated per-track WebSocket history (not fabricated).

**Light theme**: full CSS rewrite to a light SaaS palette, logo placeholder
in the sidebar (initials mark, degrades cleanly — swap in `assets/logo.png`
whenever you have one), consistent across all pages (verified: every page's
inline JS still references only classes that exist in the new stylesheet).

**Explicitly not done this pass**: reports charts/PDF export, an Analytics
page, object-detection distribution charts, session-history "resume" beyond
what already existed. The dashboard/report pages you already have work
with the new theme but weren't otherwise redesigned this pass.

Test count: **147 passing** (unit+integration combined), 15 new this pass,
zero regressions, 3 real bugs found and fixed (video-validation regression,
annotation-crash risk, missing RAG policy retrieval).

## Update — real weight verification received from user (their machine)

You ran a real-weight verification script against your actual
`EduGuard-OD-v1.pt` and `EduGuard-CBA-v1.pt` on Windows 11 / Python 3.14.6 /
CPU and sent back the JSON report. Reconciled findings:

- **EduGuard-OD-v1: now VERIFIED**, not blocked — loads, `task=detect`,
  exactly 20 classes, exact match to the locked taxonomy, no person class
  (confirmed again: `od_person_labels_present: false`). CPU benchmark
  reproduced for real: **1.43 FPS**.
- **EduGuard-CBA-v1: now VERIFIED**, not blocked — loads, `task=classify`,
  exactly 7 classes, exact match to the locked set. Raw (non-crop)
  benchmark reproduced for real: **9.76 FPS**.
- **The CBA-on-crop integration test in that script did NOT run**
  (`crop_classification.status: "not_run_no_person_crops"`) — but this is
  because that script's own logic looked for `student`/`teacher` labels
  from OD, which per the locked architecture should never exist in OD. That
  was an error in the verification script's expectations, not a model or
  pipeline failure. Fixed this session: `scripts/test_pose_to_cba.py` now
  sources person boxes from Pose (the correct, locked person detector) and
  classifies those crops with CBA instead.
- **YOLO11-Pose and ByteTrack were not exercised** in that run at all —
  still `BLOCKED_EXTERNAL_MODEL` until you run `scripts/verify_models.py`
  or `scripts/test_pose_to_cba.py` locally with `yolo11m-pose.pt` in place.

Full reconciliation in `VERIFICATION_MATRIX.md`.

## Update — FastAPI backend now real and tested

Since the last update, built and actually ran:

- `backend/auth/security.py` (password hashing/JWT), `backend/auth/dependencies.py`
- `backend/database/session.py`
- `backend/api/{schemas,auth_routes,session_routes,event_routes,rag_routes}.py`
- `backend/main.py` — booted for real via `TestClient`, `/health` returns 200
  with a real DB connectivity check
- **Found and fixed a real environment bug**: `passlib 1.7.4` + `bcrypt 5.x`
  are incompatible in this environment (bcrypt dropped silent 72-byte
  truncation; passlib's version probe also fails against it). Pinned
  `bcrypt==4.0.1` in `requirements.txt` with an explanatory comment — do not
  upgrade without retesting.
- **Integration tests actually run against a live FastAPI app + real SQLite
  file**, not mocks: register → login → create session → (event inserted
  directly, since no video pipeline is wired to the API yet) → list events →
  submit teacher review → confirm review is immutable (409 on repeat) →
  confirm the AI event's `risk_level`/`peak_score` were never overwritten by
  the review → confirm cross-tenant access returns 404 → confirm
  unauthenticated access is rejected. All passing.
- Total test count: **38 passing** (35 unit + 3 integration).

## Update — real end-to-end integration confirmed, video pipeline wired

You ran `verify_models.py` and `test_pose_to_cba.py` locally with real
`yolo11m-pose.pt`. Results:

- **Pose loads for real**: `task: pose`, 1 class (`person`), loads in 0.06s.
- **`REAL_INTEGRATION_PASS`**: 18/18 real people detected across 2 sample
  classroom images, every one with the full 17 keypoints, every one
  successfully classified by CBA (e.g. `Looking_Forward 0.992`,
  `Turning_Around 0.997`, `Raising_Hand 0.999`). **This is the single
  highest-priority integration test in the whole spec (§60) and it now has
  real, positive evidence — the locked architecture (Pose→crop→CBA) works
  in practice, not just on paper.**
- Full 38-test suite passed on your machine too (Windows 11 / Python
  3.14.6) — matches the sandbox's 38/38, so no version-specific breakage.
- `uvicorn backend.main:app --reload` booted for real and served `/docs`.

One thing worth your attention, not yet a conclusion: 14 of the 18
classified persons came back `Sleeping`, several at very high confidence,
in stock photos that plausibly show people looking down at desks rather
than literally asleep. Flagged in `documentation/limitations.md` — worth
checking CBA against a wider/labeled sample before trusting `Sleeping`
predictions in a live deployment, since it's one of the two behaviors the
risk engine treats as a deviation signal.

Since then, built and tested:
- `backend/services/orchestrator.py` — the real glue: `InferencePipeline` →
  `TemporalBuffer` → `analyzer` → `risk scorer` → `EventEngine` → DB
  persistence, with the video-time discipline enforced throughout.
  Integration-tested (real SQLite) with two scenarios: a repeated
  persistent pattern that correctly produces one HIGH-risk event, and a
  single-brief-behavior case that correctly produces zero events. Found and
  fixed a real bug in the process: `Observation`'s `use_enum_values=True`
  meant `pattern.dominant_behavior` was already a plain string, not an
  enum, by the time it reached the orchestrator — `.value` access crashed.
- `backend/services/model_loader.py` — builds a real `InferencePipeline`
  from your `.env` paths; raises a clear, specific error (not a fake
  fallback) if `ultralytics` or a weight file is missing.
- `backend/api/video_routes.py` — `POST /videos/{id}/upload` and
  `POST /videos/{id}/process`. `/process` reads the video with OpenCV,
  computes `frame_index / fps` for every frame (never wall-clock), runs it
  through the orchestrator, and persists events. **Tested for real** in
  this sandbox (no weights here): upload works, extension validation
  works, and processing without weights correctly returns `503` with a
  clear message — never a fabricated success.
- Test count: **44 passing** (35 unit + 9 integration).

## Update — first full real video run through `run_video.py`

You ran the CLI against a real 313-frame/10.4s video with real weights.
Results (see `VERIFICATION_MATRIX.md` for full detail):

- **First-ever measured combined pipeline FPS: 0.75 FPS** on CPU
  (1080x1920, ~6 people/frame). Confirms this build is not CPU-real-time as
  configured.
- **`test_process_without_weights_fails_safely_not_fake` failed on your
  machine** — correctly, not a bug in the app. That test assumed weights
  would never be present; with real weights in place, model loading
  succeeds and the endpoint correctly falls through to rejecting the
  (deliberately fake) uploaded video bytes with 422 instead of 503. Fixed
  the test to accept either outcome, since both are "fail safely, never
  fake" — see the corrected test below to paste into
  `tests/integration/test_video_routes.py`.
- **New real concern, not yet resolved**: tracking produced IDs
  `1, 2, 3, 16, 18, 25` in just 10.4 seconds — consistent with frequent ID
  switching, not 6 stable people. This is very likely why zero risk events
  were produced despite `Sleeping` dominating 987/990 classifications: each
  ID-switch starts a fresh temporal window by design. Needs a targeted
  single-person longer clip to quantify.
- **CBA class-imbalance concern is now backed by two independent real
  runs**, not one: 14/18 `Sleeping` on static photos, then 987/990 (99.7%)
  `Sleeping` on this video, with 5 of the 7 classes never appearing at all.
  Flagged in `limitations.md` with concrete next steps — this needs
  investigation before the system is trusted for real deployment.

## Update — Behavior Fusion architecture + real-video diagnostics (Pose+CBA complementary, not CBA-only)

Built per explicit requirement: CBA stays as the learned behavior classifier
(never removed, never sole authority). Pose now contributes structured,
behavior-specific corroborating evidence via a new fusion layer — not a
blind confidence average.

New modules:
- `backend/inference/pose_behavior.py` — `PoseBehaviorTracker`: stateful
  per-track_id evidence (wrist-above-shoulder, head-down proxy, yaw,
  frame-to-frame movement magnitude). All PROPOSED thresholds, documented
  as such.
- `backend/inference/fusion.py` — `fuse_behavior()`: behavior-specific
  rules for the three spec-requested examples (Raising_Hand, Sleeping,
  Turning_Around). Sleeping's rule explicitly checks head-down AND not
  actively moving — head-down-but-moving correctly does NOT support
  Sleeping. The other 4 CBA classes report `NOT_DEFINED` honestly (no rule
  exists yet) rather than a fabricated agreement. Disagreement between Pose
  and CBA is preserved as `CONTRADICTED`, never silently resolved.
- `Observation` schema extended (not replaced) with `fusion_agreement`,
  `fused_confidence`, `pose_behavior_evidence` — the reported `behavior`
  field is still the untouched CBA label; fusion adds evidence alongside
  it, per your explicit instruction not to force consensus.
- `InferencePipeline` now owns a `PoseBehaviorTracker` and computes fusion
  for every observation. Confirmed wired end-to-end with a real (fake-model)
  pipeline test — CBA label preserved, fusion fields populated correctly.
- Two new diagnostic CLIs, `scripts/diagnose_tracking.py` and
  `scripts/diagnose_crops.py` — see README for exact commands. Both use
  only real Pose/CBA models (no mocks), fail clearly if weights/deps are
  missing (confirmed in this sandbox: clean `[FATAL]` + exit 1, no fake
  output), and are read-only/diagnostic — they do not touch temporal/risk/
  event/database at all.
- Temporal/Risk/Event engines and the database/API layer are UNCHANGED —
  fusion evidence is generated and stored but not yet consumed downstream,
  per your instruction not to redesign the whole project. That wiring
  (e.g. using `fused_confidence` or `CONTRADICTED` status to adjust risk
  scoring) is a natural next step once you've reviewed real diagnostic
  output, not done yet.

## Update — Pose-primary behavior architecture (new, separate from CBA-corroboration fusion)

Per your architecture-direction document, built a NEW layer where Pose is
the primary behavioral decision-maker and CBA is optional supplementary
evidence — separate from (and not replacing) the earlier
`backend/inference/pose_behavior.py`/`fusion.py` CBA-corroboration work,
which is untouched.

New package `backend/behavior/`:
- `schema.py` — `PoseBehaviorLabel` (Focused/Writing/Looking_Away/
  insufficient_evidence only — Sleeping/Raising_Hand/etc. intentionally
  NOT implemented as pose-primary labels; no real-video baseline evidence
  exists for them yet, so no thresholds were invented), `PosePrimaryConfig`
  (every documented baseline value: yaw 15°/5-frame persistence, head-down
  delta 0.10, wrist movement 0.025/active-ratio 0.20/15-frame history,
  label history 7/persistence 3), `FrameEvidence` (full diagnostic record).
- `geometry.py` — exact documented formulas (yaw, head vertical position,
  per-wrist normalized position/displacement), every function returns
  `None` (never fabricates) on missing/low-confidence/degenerate keypoints.
- `temporal.py` — `TemporalStabilizer`: candidate→stable label with
  configurable, per-label, asymmetric enter/release persistence; per-track
  isolated state.
- `pose_primary.py` — `PosePrimaryBehaviorEngine`: wires it all together,
  independent per-track state, per-hand wrist activity combined via `max()`
  (your requested improvement over averaging), optional off-by-default
  percentile-based upright reference (baseline running-max preserved as
  default). CBA is recorded as supplementary (`cba_behavior`, `agreement`)
  but never overrides `stable_label`.
- `track_diagnostics.py` — `TrackCoverageDiagnostics`, refactored out of
  the earlier script into an importable/testable class (coverage %, gaps,
  the same candidate-ID-switch heuristic, now unit tested directly).
- `evaluation.py` — ground-truth precision/recall/F1/confusion-matrix
  comparison, pure Python, no video needed.
- `scripts/run_pose_primary.py` — new CLI: clean production video
  (box+label only, per your visual requirement), optional `--debug` video
  (keypoints/yaw/evidence), rich per-frame CSV, per-track JSON summary.
  CBA is off by default, `--with-cba` to include supplementary logging.
  Confirmed fails cleanly (no weights in this sandbox) — exit 1, clear
  `[FATAL]`, no fake output.

35 new tests (23 pure-logic unit + 12 scenario-matrix integration using
synthetic keypoints covering your §24 test list: focused, looking left/
right, brief glance, writing with both/left/right hand, head-down-without-
writing, writing-pause-no-flicker, occlusion→insufficient_evidence,
two-overlapping-tracks-independent-state, CBA-disagreement-preserved).
Manually spot-verified two of the trickier ones aren't passing by
coincidence — confirmed `head_down=True` actually fires and gates
`writing_evidence` correctly rather than the test accidentally landing on
the right answer some other way.

**Not done in this pass** (explicitly deferred per "do not rewrite
everything" and because they need your real video): running on a real
video (script is ready — see README), comparing against your prototype's
actual real-video numbers, any threshold changes, and wiring this as the
pipeline's primary path in place of CBA (existing `InferencePipeline`/
`Observation.behavior` still reports CBA as primary — this new engine is
built and tested standalone, ready to be compared against your real
prototype output before any pipeline rewiring happens).

## Update — Pose-primary wired to a real DB-backed risk/event pipeline; detection-coverage question addressed

Your real-video Pose-primary run showed 14 tracks with sensible, clearly
differentiated behavior distributions (e.g. Track 4: 109/115 Looking Away;
Track 6/7/8/10/11: ~113/115 Focused) — the labels genuinely separate
attentive vs. distracted students. Built on top of that:

**New: Pose-primary now produces real database events**, parallel to (not
replacing) the CBA-based path:
- `backend/behavior/temporal_risk.py` — `PoseTemporalRiskTracker`: scores
  sustained/repeated Looking-Away using the same LOW/MEDIUM/HIGH/CRITICAL
  taxonomy as the CBA risk engine, self-contained (does not touch
  `backend/temporal/analyzer.py`).
- `backend/services/pose_primary_orchestrator.py` — wires
  `PosePrimaryBehaviorEngine` → `PoseTemporalRiskTracker` → the **unchanged**
  `EventEngine`/`RiskEvent` table. Reuses your already-verified event
  dedup/cooldown logic and database schema completely as-is.
- New API route `POST /videos/{id}/process-pose-primary` (optional
  `with_cba=true` for supplementary logging), alongside the untouched
  CBA-based `POST /videos/{id}/process`.

**Two real bugs found and fixed while testing this** (not by inspection —
by writing a test that actually checked track persistence):
1. A pre-existing latent bug in the ORIGINAL CBA orchestrator
   (`backend/services/orchestrator.py`): `Track` rows were only ever
   flushed to the DB as a side effect of an event later committing. If no
   event ever fired, the track row silently never made it to the database.
   Every existing test happened to trigger an event, so this was invisible
   until the pose-primary orchestrator's test (which has a Focused-only,
   zero-event scenario) caught it. Fixed in both orchestrators.
2. `PersonTracker.track()` never actually applied a detection-confidence
   threshold — it silently used ultralytics' default (~0.25) instead of
   the documented baseline's 0.45. Fixed to accept and pass through
   `person_confidence`; default behavior (no threshold passed) is
   unchanged for existing callers, so nothing already-verified regressed.

**Detection-coverage question (only 14 of your ~20 students detected)**:
investigated rather than guessed at. The confidence-threshold bug above is
NOT the explanation — it was making detection MORE permissive (lower
threshold catches more people), not less, so fixing it doesn't explain
under-detection. Added a real per-frame person-count diagnostic to
`run_pose_primary.py` (`--person-confidence` flag to experiment with lower
thresholds, plus a `detection_coverage` block in the JSON output: min/max/
avg persons detected per frame). Every one of your 14 tracks showed 0 or 1
gaps and near-100% coverage once first detected — meaning this is a
detection RECALL limitation (people never detected at all, likely due to
small pixel size at the back of a real classroom / 848x478 resolution /
partial occlusion), not a tracking-continuity problem. Next step is
genuinely experimental: rerun with `--person-confidence 0.25` or lower and
see if more tracks appear.

Test count: **110 passing** (84 unit + 26 integration). 12 new tests this
pass, zero regressions, 2 real bugs fixed with tests proving the fix.

## Update — end-to-end unification: Pose-primary is now the production path

Per explicit instruction to finish the integration without further
experiments. Confirmed your CLASSROOM_MODE/EXAM_MODE identical-output data
matches the code trace exactly — closed as "not a bug," EXAM_MODE only
ever affected risk scoring.

**What changed:**
- `backend/behavior/temporal_risk.py` — `PoseTemporalRiskTracker.ingest()`
  now accepts `mode`/`cba_behavior`/`objects`, applying EXAM_MODE-only
  object-evidence and CBA-Sleeping-corroboration bonuses that mirror the
  existing CBA risk scorer's logic exactly (not new rules). Never alters
  the reported Pose-primary label.
- `backend/services/pose_primary_orchestrator.py` — now takes `mode` and
  an optional `object_detector`, runs OD + association per frame, feeds
  mode/objects/CBA into the risk tracker, and calls an optional RAG hook on
  every persisted event. Exposes `last_frame_bboxes`/`last_frame_risk` so
  annotation doesn't need a second inference pass.
- `backend/services/model_loader.py::build_pose_primary_components()` —
  now optionally loads OD too; `person_confidence` defaults to the new
  `settings.pose_primary_person_confidence` (0.15).
- `backend/api/pose_primary_video_routes.py` — now loads OD, threads
  `session.mode`, and wires RAG generation.
- `backend/api/rag_routes.py` — extracted `generate_rag_explanation()` as a
  shared function so the orchestrator and the HTTP route use one
  implementation, not two.
- `backend/database/models.py::RiskEvent.reasons` — new read-only property
  parsing `ai_reasons_json`; `RiskEventOut` API schema now actually
  surfaces `reasons` and `rag_explanation` (was silently always `[]`
  before this — confirmed and fixed with a test).
- **`scripts/run_video.py` fully rewritten** to be the single unified
  production entry point: Pose-primary detection/tracking/behavior + CBA
  supplementary + OD object evidence + temporal/risk/event engines +
  real database persistence (auto-provisions a fixed local `cli-runner`
  user so CLI runs are visible through the same DB the API/dashboard
  read) + RAG explanation + annotated video (bbox, track ID, Pose label,
  CBA label + agreement marker, colored risk border, `[ALERT]` tag on
  HIGH/CRITICAL). The old CBA-primary path
  (`backend/inference/pipeline.py` + `backend/services/orchestrator.py` +
  `POST /videos/{id}/process`) is untouched and still fully tested —
  reachable via the API, just no longer what the CLI script uses by
  default, per the explicit "no two disconnected systems" instruction.

**Real things caught while finishing this** (not assumed away):
- Manually simulated the full `run_video.py` orchestration path end-to-end
  with fake components (30 frames of sustained Looking-Away in EXAM_MODE)
  and got zero events — traced this to the SAME known scoring-formula
  behavior found earlier (a single continuous run without repetition or
  object evidence caps around MEDIUM, below the HIGH threshold). Confirmed
  via the already-passing repeated-pattern tests that events DO fire when
  the pattern actually repeats — this is consistent prior behavior, not a
  new regression, and not something this pass was asked to retune.
- Caught and fixed a self-inflicted mid-session bug: a `str_replace` edit
  briefly merged two test functions into one broken function. Caught by
  re-running the suite before continuing, not left in.

Test count: **116 passing** (88 unit + 28 integration). Zero regressions
across the whole session; every new integration point has a real test
using fakes (not just import-level checks), plus the real-weight scripts
were syntax-checked and confirmed to fail cleanly (exit 1, no fake output)
in this sandbox, which has no weights.

## Update — WebSocket live pipeline, live camera, Class model, and full frontend

Per explicit instruction to build end-to-end without checking in until
complete. This is a large addition — summarized here, full detail in
`VERIFICATION_MATRIX.md`.

**New backend infrastructure, all genuinely tested (131/131 passing):**
- `backend/database/models.py::ClassRoom` — real DB table (name/course/
  room/student_count), nullable FK from `MonitoringSession`, full CRUD API
  (`backend/api/class_routes.py`), 5 new tests including cross-tenant
  isolation and backward compatibility (sessions without a class).
- `backend/services/ws_manager.py` — real WebSocket connection manager,
  `/ws/sessions/{id}` endpoint. Proved actual message delivery with a real
  connected client, not just "should work" — 4 tests.
- **`POST /videos/{id}/process-pose-primary` is now backgrounded**: returns
  immediately, processes in a separate thread with its own DB session,
  broadcasts real per-frame track/behavior/risk updates and alerts live.
  Proved the *entire* path end-to-end with fakes (frame loop → orchestrator
  → DB → WebSocket → completion signal actually arriving).
- **New live camera backend**: `backend/services/live_session_manager.py`
  (per-session orchestrator cache so tracking state persists across
  separate frame-by-frame HTTP calls) + `backend/api/live_routes.py`
  (`/live/{id}/start`, `/frame`, `/stop`). Proved a real 5-frame cycle
  where tracking state genuinely accumulates across separate HTTP calls,
  not just that each call succeeds alone.
- **Real bug found and fixed while wiring this**: `asyncio.get_event_loop()`
  called from a sync request handler's worker thread raises on Python
  3.12+ — this affected BOTH the video-processing route and the new live
  route (the video route's bug was latent/never triggered by existing
  tests, since they fail earlier at the "no weights" 503 in this sandbox).
  Fixed by capturing the real event loop once at FastAPI startup
  (`backend/services/ws_manager.py::set_main_loop()`, called from
  `main.py`'s startup handler) instead of trying to fetch a
  nonexistent one later.
- `scripts/run_video.py` annotated output: CBA behavior label removed from
  the visible video per explicit instruction — Pose-primary label is now
  the only one shown; CBA still feeds fusion/risk and appears in DB/CSV
  data, just not on-screen.

**New frontend** (`frontend/`) — plain HTML/CSS/JS, no build step: login/
register, class management, new-session (upload video or start live
camera, mode selection), a live dashboard driven entirely by the new
WebSocket (real-time student table + alert panel, no fake progress
animation), session history, and a report page with real risk events,
on-demand RAG explanations, and teacher review actions. Built against the
exact, verified Pydantic schema field names (cross-checked directly against
`backend/api/schemas.py`, not assumed) and checked for structural
correctness (balanced braces/tags across every file) — but **not opened in
an actual browser**, since none exists in this environment. This needs
your eyes before it can be called done, same as every real-weight/real-
video step in this whole project.

**Explicitly NOT done this pass**: visual/design polish beyond a clean,
reasonably modern dark theme (nowhere near a claimed "elite 100/100" —
that needs iteration once you've actually seen it render); CPU performance
optimization beyond what already existed (`--stride`, `INFERENCE_STRIDE`);
evidence clip video extraction; report PDF/export generation (the report
page is live HTML from real data, not an exportable document); back-row
detection improvements beyond the existing `pose_primary_person_confidence`
config (no resolution/inference-size experiments were run, since that
needs your real video and I was told not to keep asking for incremental
threshold tests).

## Update — Dual video panels, light theme, and a real end-of-session event-loss bug found and fixed

**Frontend**: rewrote `frontend/css/style.css` as a light SaaS theme (per
explicit instruction), added a logo placeholder in the sidebar
(`frontend/js/sidebar.js`, currently initials "EG" — swap for a real image
easily), a pipeline diagram component, and rebuilt `dashboard.html` with
the "hard requirement" dual video panels: a real **Input Video** player
(fetches the actual uploaded bytes via an authenticated blob URL, since
`<video src>` can't send auth headers) and a real **AI Output** panel
showing live annotated frames streamed over the existing WebSocket — not a
static image, not a second detection pass, but the exact bboxes/behavior/
risk the orchestrator already computed that frame. Added a student detail
modal using genuinely accumulated client-side history from WS messages
(not fabricated). This has NOT been opened in a real browser — no browser
exists in this sandbox — same caveat as before.

**Backend additions enabling the above, all tested:**
- `backend/services/frame_annotation.py` — shared drawing/encoding logic
  (same visual output `scripts/run_video.py` uses), unit-tested with real
  `cv2` drawing and JPEG encoding, not mocked.
- `GET /videos/{id}/file` — serves the original uploaded video for
  playback, ownership-checked, tested with the exact uploaded bytes
  round-tripped.
- Both video-processing paths (background file processing and live camera)
  now broadcast `annotated_frame` WebSocket messages with the real
  annotated JPEG every processed frame.
- **Real bug caught by my own test, not assumed away**: wrapped annotation
  in a broken test fixture that returned a string instead of a real numpy
  array — it crashed the entire background processing thread instead of
  just skipping that frame's preview. Fixed by wrapping the whole
  annotation/broadcast block in its own try/except (matching this
  project's established "a broken UI hook must never break processing"
  pattern) and fixed the test fixture to use a realistic frame.

**A second, more serious bug found while adding an end-to-end test — a
real gap affecting BOTH orchestrators, not new code:** `finalize()` could
never actually close a risk event that was still open on the very last
processed frame. `EventEngine.close_stale()`'s gap check requires the
elapsed time to be *strictly greater than* zero, but `finalize()` was
calling it with the last frame's own timestamp — an event still active
right up to the end of a video (e.g. a student still flagged HIGH when the
video simply ends) was silently never persisted to the database. Added
`EventEngine.force_close()` — unconditional, no timestamp comparison — and
switched both `backend/services/orchestrator.py` and
`pose_primary_orchestrator.py` to use it in `finalize()`. Proved the bug
was real with a test that first shows the old call doing nothing, then
shows `force_close()` fixing it.

**Also fixed this pass** (from your real-machine test run):
- The two failing tests: one was a real regression (video validation had
  moved into a background thread, breaking the fail-fast contract for bad
  uploads — restored synchronous validation before backgrounding); the
  other was asserting a false requirement (a live-session-start test named
  "without_weights" can't correctly expect 503 on a machine that has real
  weights — rewritten to check the real environment).
- Added `lap` to `requirements.txt` with an explanation, so ultralytics
  stops trying to auto-install it at runtime.
- **The Looking-Away risk bug**: reproduced it, found the actual cause
  (persistence-based scoring requiring ~6+ sustained seconds), added an
  explicit EXAM_MODE-only policy so a confirmed Looking-Away immediately
  reaches HIGH/CRITICAL. CLASSROOM_MODE verified unaffected.
- **RAG was cosmetic, not real**: the prompt never actually retrieved from
  the seeded IUB policy knowledge base. Built real keyword-based retrieval
  (honestly labeled as such, not vector search), restructured the prompt
  into Evidence/Applicable Policy/Reasoning/Recommended Action, and fixed
  the same gap in the deterministic fallback.

Test count: **152 passing** (102 unit + 50 integration). 3 real bugs found
and fixed this pass via testing, not by inspection alone.

## Completed this session

| Phase | Component | Status |
|---|---|---|
| 0 | Repository audit | DONE — confirmed empty workspace |
| 0 | Repo structure (spec §72) | DONE |
| — | `backend/config/settings.py` typed settings | DONE |
| — | `backend/config/thresholds.yaml` | DONE |
| — | `backend/inference/schemas.py` Unified Observation | DONE |
| 3 | `backend/temporal/buffer.py` (video-time rolling window) | DONE + TESTED |
| 3 | `backend/temporal/analyzer.py` (single-brief-behavior + persistence) | DONE + TESTED |
| 3 | `backend/temporal/decay.py` (exponential decay, PROPOSED model) | DONE |
| 4 | `backend/risk/scorer.py` (mode-aware risk levels) | DONE + TESTED |
| 5 | `backend/temporal/events.py` (dedup + cooldown) | DONE + TESTED (1 real bug found & fixed, see Verification Matrix) |
| 7 | `backend/database/models.py` (SQLAlchemy schema) | DONE + VERIFIED (tables actually created against sqlite:///:memory:) |
| 9 | `backend/rag/providers.py` (Gemini→Groq→Llama fallback) | DONE + TESTED |
| 9 | `backend/rag/deterministic.py` (LLM_UNAVAILABLE fallback text) | DONE |
| 9 | `backend/rag/knowledge_base/iub_policy_sources.py` (10 IUB sources) | DONE (transcribed from your policy pack, structure-preserving) |
| 1 | `scripts/verify_models.py` | DONE, actually run — reports BLOCKED_EXTERNAL_MODEL honestly (no weights/ultralytics present) |
| — | `requirements.txt`, `.env.example` | DONE |
| 57/58 | `tests/unit/*` — 27 tests | DONE, ACTUALLY RUN, all 27 passing |
| 2 | `backend/inference/pose.py`, `object_detection.py`, `behavior.py`, `association.py` | DONE + unit-tested against fake ultralytics-shaped results (parsing/glue logic only — NOT a substitute for real-weight execution) |
| 60 | `scripts/test_pose_to_cba.py` | DONE — corrects the flawed OD-as-person-source assumption; not yet run against real weights (needs your `yolo11m-pose.pt` locally) |

## Not yet started / explicitly incomplete

- **Phase 1/2 real model execution** — OD/CBA/Pose/ByteTrack loading,
  CBA-on-pose-crop integration test, combined FPS benchmark. Requires your
  real `.pt` files placed locally; cannot be executed in this environment.
  Harness (`scripts/verify_models.py`) is ready; `scripts/test_pose_to_cba.py`
  and `scripts/benchmark_pipeline.py` are NOT yet written.
- **`backend/inference/pipeline.py`, `tracking.py` (ByteTrack), `features.py`
  (pose/gaze feature extraction)** — WRITTEN and unit-tested against fake
  ultralytics-shaped objects. `test_pose_to_cba.py` proved the Pose→crop→CBA
  path for real (18/18 real classifications). `tracking.py` (ByteTrack via
  `.track()`) is written but NOT yet exercised against a real video —
  `test_pose_to_cba.py` only ran on static images, so no track IDs were
  produced yet. `features.py` (yaw/pitch) is a clean-room reimplementation
  from spec text, unverified against your real prototype.
- **`backend/services/orchestrator.py`, `model_loader.py`,
  `backend/api/video_routes.py`** — WRITTEN AND TESTED (orchestrator logic
  with real SQLite via fakes; video routes' upload/validation/fail-safe
  behavior tested for real; the actual model-loading + frame-loop path is
  UNTESTED in this sandbox since there's no ultralytics/weights here — next
  step is for you to run `POST /videos/{id}/upload` then
  `POST /videos/{id}/process` locally with a real video file and send back
  the response + any errors).
- **FastAPI app (`backend/main.py`, `backend/api/*`, `backend/auth/*`)** —
  NOW BUILT AND TESTED (auth, sessions, events, teacher review, RAG explain,
  health). NOT yet built: `/videos`, `/processing`, `/live`, `/attendance`,
  `/reports`, `/audit` list endpoints — the inference pipeline isn't wired
  to any API route yet (events currently only get created by direct DB
  insert in tests; there's no endpoint that runs `InferencePipeline` end to
  end over an uploaded video yet).
- **Frontend (all HTML/CSS/JS pages)** — not started.
- **Evidence clip extraction (ffmpeg)** — not started.
- **RAG retrieval (embeddings/chroma) over `iub_policy_sources.py`** — seed
  data exists; the retrieval layer itself is not built.
- **Alembic migrations** — not set up (tables currently created via
  `Base.metadata.create_all`, fine for dev, not for schema evolution).
- **Auth (JWT/password hashing)** — not implemented.
- **Reports generation** — not started.
- **Full documentation set** (`architecture.md`, `api.md`, etc.) — only
  this status file, the verification matrix, and `limitations.md` exist so far.

## Known blockers

1. `BLOCKED_EXTERNAL_MODEL`: no `.pt` weights available in this environment
   (expected — they live on your machine).
2. `ultralytics` not installed in this environment (would be installed
   locally per `requirements.txt` Section B).
3. No access to your actual local prototype file, so temporal/pose-metric
   concepts were reimplemented from spec text, not literally reused — you
   should diff this against your real prototype and merge anything better.

## Next implementation step

Build `backend/inference/*` module interfaces (pipeline orchestration) so
that once you drop weights into `models/` locally and run
`pip install -r requirements.txt`, `scripts/verify_models.py` and
`scripts/test_pose_to_cba.py` become immediately runnable — then wire
FastAPI around the now-tested temporal/risk/event/database core.

---

## Session 6 (investigation-layer build on top of the working Pose-Primary + Auth build)

Delivered EduGuard-AI-v6.zip in response to a user-provided upgrade prompt
("turn the working pipeline into a classroom investigation product") plus
a supplied mockup screenshot. Per the prompt's explicit mandate, Input
Video, AI Output, and the Student Monitoring Table were verified working
and NOT rebuilt — only extended (filters/search added to the table; video
panels reused verbatim in the new dashboard.html).

**Real gaps found and closed (previously schema-only or entirely absent):**
- Evidence capture was completely unwired — the `Evidence` DB table existed
  but nothing ever inserted a row. Fixed: `backend/services/evidence_capture.py`
  saves a real annotated snapshot of the actual frame + actual bbox the
  pipeline was processing when an event closed
  (`pose_primary_orchestrator.py::_persist_event`, `snapshot_fn` hook wired
  in `pose_primary_video_routes.py`). Verified for real with actual cv2/numpy
  in this sandbox (bbox-present, bbox-missing, and null-frame cases all
  produce the correct behavior, no fabricated substitute image ever
  written). Served via new `GET /events/{id}/evidence.jpg`.
- No behavior timeline data existed beyond ephemeral WS messages. Fixed:
  new `BehaviorObservation` table, written as a sparse transition-only log
  (row inserted only when a track's behavior actually changes) from inside
  the same per-frame loop that already computes `evidence.stable_label` —
  never fabricated/interpolated. Exposed via new
  `GET /sessions/{id}/tracks/{track_id}/timeline`, which reconstructs
  [start,end) segments from the transitions. Segment-building logic
  functionally verified with hand-computed fixtures.
- No real per-track behavior distribution or classroom-wide analytics
  existed. Fixed: `Track.behavior_counts_json` (real incremental tally,
  one increment per processed frame per track), `Track.dominant_behavior`
  / `Track.latest_risk_level` properties, new
  `GET /sessions/{id}/students` roster and `GET /sessions/{id}/summary`
  (frames_processed, duration_seconds, risk_counts, behavior_distribution
  — all backend-aggregated from persisted rows, never estimated).
- No independent policy-context endpoint existed (only bundled inside RAG
  explanation generation). Fixed: `GET /events/{id}/policy`, reusing
  (not reimplementing) `rag_routes._retrieve_relevant_policy_sources`.
- Alerts were a flat unscrollable card stack, no student/evidence/policy
  linkage, no classroom analytics, no decision-chain view. Fixed:
  `frontend/dashboard.html` rebuilt as a single consolidated investigation
  dashboard combining the mandatory video/table panels with: a two-pane
  Alert/Event Investigation (WHO/WHAT/WHEN/WHY + evidence image + policy
  context + AI explanation + decision-chain diagram + review actions), a
  Selected Student/Investigation panel (real behavior timeline, recent
  events, evidence snapshot), and a Classroom Analytics column (behavior
  distribution donut, risk distribution donut, events-over-time sparkline,
  top-students-by-risk) — all sourced from the new REST endpoints above,
  refreshed on load/completion and polled every 6s while a session is
  RUNNING. Donut math and event-bucketing logic functionally verified in
  Node with hand-computed fixtures (including zero-count/empty-state and
  divide-by-zero edge cases).

**Deliberately deviated from the supplied mockup rather than fabricate
data:** dropped the mockup's per-student "Confidence %" column/stat (no
per-track confidence is persisted anywhere in this codebase) and the
"Avg Confidence" summary tile; used the real anonymous `Student-<id>`
track label instead of the mockup's invented names ("Ali Raza" etc. —
tracks are intentionally anonymous per the locked architecture); used a
text/initials avatar instead of a fabricated headshot photo.

**Known pre-existing issue found, not fixed (documented instead):**
`RiskEvent.track_id` is declared as a `ForeignKey("tracks.id")` but every
write path actually stores the external tracker's track_id string (e.g.
"7"), not the `Track.id` UUID — so the ORM `RiskEvent.track` /
`Track.events` relationships silently never resolve correctly (SQLite
doesn't enforce the FK, so this doesn't error, it just quietly returns
nothing useful). All new endpoints and all new frontend code in this
session deliberately avoid that relationship and match student↔alert by
the external track_id string directly, so this session's features are
unaffected — but a future session should either drop the FK constraint
or actually store `Track.id` in `RiskEvent.track_id` to fix it properly.

**Still not done:** live-camera path evidence capture (only the
video-upload path got `snapshot_fn` wired in), video-timestamp seeking
from a clicked alert back into the input video player, evidence clip
(video, not still-frame) extraction, and any of this run against real
weights/a real browser (still blocked on the user's machine, same as
every prior session).

---

## Session 7 (sync, alert-panel width, session report — user-provided spec, no new ZIP)

Continued directly on the session-6 codebase (still on disk in this
sandbox) per a new spec covering three items. No files were rebuilt from
scratch; every change below is additive to the existing pipeline.

**1. Input Video / AI Output timestamp synchronization.** Investigated the
existing temporal engine first, as instructed, before changing anything:
- `backend/behavior/temporal.py::TemporalStabilizer` and
  `backend/behavior/pose_primary.py::PosePrimaryBehaviorEngine.process()`
  are both purely causal sliding-window logic (deques, `popleft`) — they
  only ever look at frames up to and including the current one, never
  future frames. So `evidence.stable_label` is already the fully resolved
  observation for its timestamp the moment it's computed; no look-ahead
  buffer exists or was needed.
- `backend/services/frame_annotation.py::annotate_frame` already draws
  `stable_label` (not the raw instantaneous candidate), and
  `pose_primary_video_routes.py`'s `on_frame_processed` already broadcasts
  `stable_label` too — so Student Table, AI Output overlay, and the risk
  engine's event ingestion were already reading the same resolved value.
  One source of truth already existed for those three.
- The actual gap: the `annotated_frame` WS message carried `frame_index`
  but not `video_ts`, so the frontend had no reliable timestamp to sync
  Input Video playback against. Fixed with a one-line addition
  (`pose_primary_video_routes.py`) — the smallest change that closes the
  gap, no temporal-engine changes.
- `frontend/dashboard.html`: added a sync toggle (default on) that drives
  `inputVideo.currentTime` to the latest resolved `video_ts` from
  `annotated_frame` (falling back to `frame_update`'s `video_ts` if a
  preview frame's encode failed), instead of letting the browser play the
  file back at native speed and race ahead of a CPU-bound backend. Also
  computes and displays a real backend-pace figure
  (`video_ts progressed / wall-clock elapsed`, both measured from actual
  received messages) rather than a hardcoded "processing ahead" number,
  since the causal/no-buffer architecture has nothing real to report there
  otherwise. Drift-threshold seek-gating and the pace formula were
  functionally tested in Node with hand-computed fixtures.

**2. Alert/Event Investigation width.** Moved the whole panel out of the
`grid-2` pairing it was cramped into (sharing 50% width with the Selected
Student panel) to its own full-page-width `<div class="card">` below the
entire two-column dashboard grid, with a wider list pane (190px → 280px)
and taller scroll area (520px → 640px). Selected Student panel now gets
its own full-width card too instead of being squeezed to fit alongside it.

**3. Download Session Report.** New `generateAndDownloadReport()` in
`dashboard.html` — builds a self-contained offline HTML file (own inline
`<style>`, no external dependencies) client-side from the same REST
endpoints the dashboard already uses (session, summary, students, events,
per-track timeline, per-event policy), embeds real evidence snapshots as
base64 `<img>` tags (not links, so the file is genuinely offline-viewable),
and includes an "AI Session Insights" section built only from counted
aggregates already computed above it — no invented statistics or
subjective conclusions. Triggered via a Blob + `<a download>`, no new
backend endpoint needed. Pure-logic pieces (`reportTable`/`reportSection`
HTML generation, including the empty-data path) functionally tested in
Node.

**Verified this session:** `python3 -m py_compile` across the entire
`backend/` tree, Node `--check` on the full extracted inline script, div/
script tag balance, and Node functional tests for the sync drift-gating,
backend-pace formula, and report-table HTML generation (including the
zero-data path, to confirm it prints a message rather than an empty
`<table>`). Still not run against real weights, a real browser, or a real
WebSocket connection — same standing caveat as every prior session.

---

## Session 8 (live-camera evidence parity + video↔event seek, "continue working")

Picked up the two remaining items explicitly flagged as open at the end of
session 7's log, since the user said only "continue working":

**1. Live-camera path had no evidence capture.** Session 6 only wired
`snapshot_fn` into the video-upload path (`pose_primary_video_routes.py`).
`backend/api/live_routes.py` was still constructing its
`PosePrimarySessionOrchestrator` without one, and its `on_event_persisted`
broadcast was missing `has_evidence` (present on the upload path since
session 6). Fixed both, reusing the exact same
`backend/services/evidence_capture.save_event_snapshot` helper already
verified in session 6 — no new capture logic, just wiring parity. Also
added `video_ts` to the live path's `annotated_frame` broadcast (it had
`frame_index` but not `video_ts`, the same gap fixed on the upload path in
session 7), for consistency even though live-camera sync isn't driven by
it today (the dashboard hides the sync UI for live sessions, since a
camera feed has no seekable recorded file — see session 7 notes).

**2. Video↔Event seek ("VIDEO ↔ EVENT CONNECTION", item 13 of the original
spec) was still unbuilt.** Added `jumpToVideoTimestamp(ts)` in
`dashboard.html` — a "▶ Jump to this moment in Input Video" button in the
event investigation pane that seeks `inputVideo.currentTime` to the
event's real `start_video_ts`, turning sync off first (a manual jump to a
past moment would otherwise be immediately overridden by the next live
resolved-position update). No fabricated seek target — always the actual
persisted `start_video_ts` already used everywhere else for this event.
Seek-target clamping (duration unknown/NaN/zero all fall back to the raw
timestamp rather than crashing or silently doing nothing) functionally
tested in Node.

**Verified:** `python3 -m py_compile` across the full `backend/` tree
(including the two live_routes.py edits), Node `--check` on the full
dashboard.html inline script, div-tag balance, and a Node functional test
of the seek-clamp logic. Still not run against real weights, a real
browser, or a real live-camera session — same standing caveat as every
prior session.

**Still open, unchanged from session 7:** evidence clip (short video, not
still-frame) extraction was never requested explicitly and still isn't
built; the pre-existing `RiskEvent.track_id`/`Track.id` FK mismatch
documented in session 6 is still unfixed (all new code continues to route
around it, not through it).

---

## Session 9 (track-identity stability — user-reported bug)

User reported two symptoms: displayed student IDs aren't sequential
(1, 12, 26...) and IDs change for the same person mid-session. Traced to
root cause before writing any fix, per usual practice:

- `backend/inference/tracking.py` wraps ultralytics' `model.track(...,
  tracker="bytetrack.yaml")` directly — no custom config, no
  re-identification. ByteTrack is pure motion/IOU tracking with a Kalman
  filter; it has no appearance model. Any occlusion, confidence dip, or
  exit-and-return beyond its own internal `track_buffer` makes it mint a
  brand-new, never-reused global track_id for the same physical person —
  this explains BOTH symptoms directly (non-sequential IDs are a side
  effect of every re-appearance burning a new ID from the same counter).
- Worse, and not previously documented anywhere: `PosePrimaryBehaviorEngine
  ._track_state`, `PoseTemporalRiskTracker._history`, and
  `EventEngine._state` are all keyed by whatever `track_id` string they're
  given. Since the raw ByteTrack id was being passed straight through
  everywhere, an ID switch silently reset all three — meaning a genuinely
  persisting risk behavior spanning an ID switch could fail to ever
  reach its event threshold. This is a correctness bug, not just a
  cosmetic one.

**Fix:** new `backend/inference/identity_resolver.py::TrackIdentityResolver`
— a deliberately simple, explainable heuristic (no ReID model, no
reimplementing tracking): when a new raw track_id appears, check whether a
recently-lost stable identity's last known bbox is spatially close enough,
within a short grace period, to plausibly be the same person; if so, reuse
that identity instead of minting a new one. Two new settings
(`identity_grace_period_seconds=8.0`, `identity_match_distance_ratio=0.6`),
explicitly marked PROVISIONAL like the risk thresholds — chosen
conservative on purpose (a missed re-identification just costs a cosmetic
new ID, the pre-existing behavior; a false merge would wrongly combine two
different students, which is worse, so the threshold favors caution).

Wired into `pose_primary_orchestrator.py::process_frame`: every raw
track_id is resolved to a stable id in a pre-pass, before it touches
ANY downstream state (Track rows, pose-primary engine, risk tracker, event
engine, object association, evidence capture, behavior observations) —
confirmed via grep that no raw `tp.track_id` reaches any of those call
sites anymore.

**Verified:**
- 6 hand-written functional tests of the resolver in isolation (stable
  raw-id persists as one stable id; two simultaneous people get sequential
  stable ids; a raw-id switch near the same position re-merges into the
  original stable id; a genuinely new person far away does NOT get merged;
  a reappearance PAST the grace period is correctly NOT resurrected; a
  distant new detection doesn't wrongly merge with a stale lost entry) —
  all passed, using a plain dataclass stand-in for `BoundingBox` since
  pydantic isn't installed in this sandbox.
- `python3 -m py_compile` across the entire `backend/` and `tests/` trees.
- Added a new end-to-end regression test,
  `test_identity_resolver_stitches_a_bytetrack_id_switch_into_one_student`,
  to `tests/integration/test_pose_primary_orchestrator.py` — drives the
  real orchestrator with a tracker that hands back a different raw
  track_id partway through a sustained Looking-Away sequence (with a
  simulated few-frame detection gap at the switch point, matching real
  occlusion behavior) and asserts exactly one `Track` row results and
  every persisted `RiskEvent.track_id` stays on the same stable id across
  the switch. Confirmed all 6 EXISTING orchestrator tests are unaffected
  (they only ever use a single unchanging track_id, so resolving it is a
  no-op passthrough for them). This new test itself could not be executed
  here (no sqlalchemy in this sandbox, same constraint as every other
  integration test in this repo) — reasoned through the debounce/
  persistence-frame math by hand and cross-checked against the existing
  tests' own documented defaults, but it should be the first thing you run
  after `pip install -r requirements.txt`.

**What this does NOT fix:** it's a heuristic, not true re-identification —
if two students are close together and swap positions during an occlusion
gap, this could stitch the wrong identity. It only ever operates within a
short grace window and a conservative distance ratio specifically to limit
that risk, but it cannot eliminate it without an appearance-based ReID
model, which is out of scope for a "smallest fix" per this session's
instructions.

---

## Session 10 (smooth video playback UX + student-cardinality root-cause fix)

Two user-reported issues, both investigated before any code was written,
per explicit instruction.

### 1. AI Output looked like a slideshow, not a video

Confirmed nothing backend-side needed to change: the temporal engine is
still causal (session 7's finding stands), `stable_label` is still the
only source of truth. The actual complaint was purely presentational —
`annotated_frame` WS messages arrive at whatever uneven pace a CPU-bound
backend produces them, and the old code replaced `<img src>` immediately
on each one, which looks like exactly what it is: process → replace →
process → replace.

**Fix, uploaded-video sessions only** (`frontend/dashboard.html`): incoming
annotated frames now go into a client-side buffer instead of being shown
immediately. A `requestAnimationFrame` loop (`playbackTick`) waits until
`PLAYBACK_BUFFER_LEAD_SECONDS` (3.0s) of resolved video is buffered, then
advances a wall-clock-paced virtual clock through the buffer at normal
speed, picking whichever buffered frame is current for that clock
position. Input Video's `currentTime` is driven by this SAME paced clock
(reusing session 7's `applySyncedTimestamp`), so both panels stay locked
to one shared, steadily-advancing timestamp instead of Input racing ahead
or Output jumping around. If the backend falls behind the playback clock
(buffer underrun), the clock pauses — never fabricates or skips ahead of
real data — and resumes once more frames arrive; this reads as ordinary
"buffering," which is honest since it's exactly what's happening. The
existing backend-pace readout was deliberately kept fed from raw message
arrival (`recordBackendPace`), not the paced clock — feeding it the lagged
display timestamp would have measured playback speed instead of actual
backend throughput. Live-camera sessions are unaffected — no recorded
file exists to buffer against, so they keep the old immediate-display
path.

**Known tradeoff, called out rather than hidden:** the Student Table
still updates near-real-time (off `frame_update`, not gated by the
buffer), so it can very briefly show more current information than what's
visible in the lagged AI Output panel. This was a deliberate choice, not
an oversight — the user's complaint was specifically about the two video
panels, and gating the whole table behind the same 3-second buffer would
make it noticeably less useful for no benefit the user asked for.

**Verified:** Node functional tests of the tick logic in isolation
(buffering-gate timing, real-time pace advancement, underrun pause instead
of skip-ahead, `fullyBuffered` drain-to-completion, and buffer eviction
never dropping the currently-displayed frame) — 6/6 passed. Full-file
syntax check and div-balance check on the modified `dashboard.html`.

### 2. Student count inflating (2 real students showing as 3, then 4)

Investigated per explicit instruction before writing any fix. First ruled
out the obvious alternate-orchestrator hypothesis: confirmed
`frontend/js/api.js`'s `startVideoProcessing` calls
`/videos/{id}/process-pose-primary`, i.e. the identity-resolver-equipped
`PosePrimarySessionOrchestrator` — NOT the legacy `SessionOrchestrator` in
`backend/services/orchestrator.py`, which still creates `Track` rows
directly off raw (unresolved) track_id and was never touched by session
9's fix. Also grepped for every `Track(` construction site to confirm
`_ensure_track_row` is the only one reachable from the actual code path
the frontend uses.

**Root cause, found by code inspection:** `_ensure_track_row` created a
permanent, committed `Track` DB row the instant ANY stable id appeared —
zero corroboration required. Combined with ByteTrack's known failure mode
of occasionally emitting a spurious duplicate/low-confidence detection
box for just one or two frames during fast motion, a single such blip
would instantly and permanently register as a new "student," with no way
to ever undo it. This is exactly the class of bug the user's own
checklist named ("multiple observations being assigned incorrectly" /
"stale identities being registered as new students") — confirmed real,
not a guess.

**What was explicitly NOT changed, per instruction:** `grace_period_seconds`
and `max_center_distance_ratio` (the RE-matching thresholds) — those are a
different lever (do already-known identities reconnect across a gap)
from what was actually broken (should a BRAND NEW identity be trusted at
all yet). Blindly loosening the grace window would not have fixed this
bug — a 1-frame ghost detection has nothing to reconnect with in the
first place, it just needs to never be trusted as real in the first
place.

**Fix:** new confirmation gate,
`PosePrimarySessionOrchestrator._confirm_identity`, plus a new
`identity_min_confirmation_frames` setting (default 3, explicitly marked
PROVISIONAL like the identity/risk settings above it). A brand-new stable
id (one that didn't re-match a recently-lost one) must be observed this
many CONSECUTIVE frames before a `Track` row is created — until then, the
orchestrator skips ALL downstream work for it that frame (no DB row, no
event/behavior processing, not included in the `frame_update` WS
broadcast the Student Table reads from). An identity that re-matches an
already-confirmed lost one (the session-9 stitching case) is exempted —
it already proved itself earlier, so it doesn't need reconfirming. This
was fixed at the single shared identity/data layer the orchestrator
already funnels everything through, per instruction — Student Table,
Alerts, Evidence, Timelines, Reports, and session-student-count all read
from the same `Track` rows, so none of them needed separate deduplication
logic; they were already all downstream of one source.

**Diagnostic logging added** (`backend/inference/identity_resolver.py`),
in exactly the requested form —
`frame=N raw_track_id=X stable_id=Y center=(x,y) matched_existing=T/F
new_identity=T/F`, plus, on a re-match, which lost raw_track_id it
reconnected to and the distance ratio that qualified it — via the module's
existing `logging` logger (enable with `logging.getLogger
("eduguard.identity_resolver").setLevel(logging.DEBUG)` or the equivalent
root/uvicorn log-level config) so a real reproduction run shows exactly
where and why any future extra identity gets minted, without guessing.

**Verified:**
- Reused all 6 of session 9's isolated resolver tests with the new
  `frame_index` parameter and logging — confirmed identical pass/fail
  behavior, and the log output was inspected directly (shown in this
  session's tool output) to confirm the format matches what was requested
  and correctly shows a re-link event with its distance ratio.
- New standalone functional test of the confirmation-gate logic
  (extracted, since the real orchestrator needs sqlalchemy, unavailable in
  this sandbox): a 1-frame ghost never confirms; a 2-frame ghost (still
  below the threshold) never confirms; a real, continuously-present new
  person confirms on exactly the 3rd consecutive frame. All passed.
- Two new end-to-end regression tests added to
  `tests/integration/test_pose_primary_orchestrator.py`:
  `test_spurious_one_frame_detection_does_not_inflate_student_count`
  (2 real students + a 1-frame ghost detection → asserts exactly 2 `Track`
  rows) and its companion
  `test_a_persistent_third_student_is_still_correctly_confirmed` (same
  setup but the "ghost" persists 6 frames → asserts exactly 3 `Track`
  rows, confirming the fix doesn't just suppress everything new). Neither
  could be executed here — no sqlalchemy in this sandbox, the same
  standing constraint as every other integration test in this repo —
  reasoned through by hand and cross-checked against the confirmation-gate
  logic's own already-tested behavior. **These, plus the identity-switch
  test from session 9, should be the first things run locally**, ideally
  with `logging.getLogger("eduguard.identity_resolver")` set to DEBUG so
  the log line format itself gets a real (not just hand-reasoned)
  validation too.

**Honest residual risk:** this is still a heuristic gate, not true
re-identification — a genuinely new person who happens to appear for
fewer than `identity_min_confirmation_frames` consecutive frames (e.g.
someone briefly leaning into frame) would be correctly-by-design not
counted as a student. That's the intended tradeoff (favor missing a
marginal case over counting a phantom one), but worth knowing if a real
student ever seems to be missing from the table despite being genuinely
present only briefly.

---

## Session 11 (fix the 4 regressions properly, then the real "process-fully-then-play" architecture, plus Session History/Reports/Alerts/Settings)

User rejected session 10's approach outright (buffered-while-processing
playback) as still being the disallowed "backend processes ahead →
frontend continuously consumes WebSocket frames while the examiner
watches" pattern, and separately reported 4 failing regression tests from
session 10's confirmation-gate change. Both addressed this session,
starting with the regressions as explicitly instructed.

### The 4 regressions — root cause and fix

Traced all four to ONE mistake: session 10's confirmation gate wrapped
`continue` around the ENTIRE per-track loop body for an unconfirmed
identity — including `evidence`/risk computation, `last_frame_bboxes`/
`last_frame_risk` updates, and `evidences.append()`. That silently broke
the pre-existing contract (predating any identity work) that WS
`frame_update`/`annotated_frame` and `orchestrator.last_frame_*` reflect
whatever is CURRENTLY tracked, immediately — confirmed by reading each
failing assertion directly:
- `test_background_processing...`: `frame_updates[0]["tracks"][0]` — index
  error because `tracks` was empty on frame 0 (not yet confirmed).
- `test_full_live_frame_cycle...`: `tracks_detected == 1` failed as `0`
  — that field is `len(evidences)` in `live_routes.py`, empty for the same
  reason.
- `test_orchestrator_exposes_last_frame_bboxes...`: `'1' in {}` — bbox dict
  update had been moved after the gate.
- `test_orchestrator_callbacks_fire_correctly`: evidence count `0` instead
  of `1` in the very first callback, same cause.

**Fix:** separated "should the temporal engines run and broadcast this
frame" (always yes, for every currently-tracked person, exactly as before
any identity work — this satisfies "temporal engine must not be modified
unless a specific bug is proven," since there never was a bug in the
temporal engines themselves) from "should this identity be written to the
database as a real, countable student" (still gated on
`identity_min_confirmation_frames`, only around `_ensure_track_row` +
`_record_behavior_observation`). Also added a matching guard in
`_persist_event`: an event closing before its stable_id ever got confirmed
is dropped (logged, not persisted) rather than creating an orphan
`RiskEvent` with no backing `Track` row — closes the same class of bug in
the alerts dimension. Re-traced all four failing assertions by hand
against the corrected code path and confirmed each now holds; re-verified
all three of session 9/10's own regression tests
(identity-switch-stitching, 1-frame-ghost-doesn't-inflate-count,
persistent-third-student-does-get-confirmed) still hold under the
corrected design.

**Honesty note, as instructed not to skip:** this sandbox still has no
sqlalchemy/pydantic/fastapi installed, so none of these — the 4 originally
failing tests, or the 3 identity regression tests — could actually be
*executed* here. Every fix above was verified by re-reading the exact
assertion against the corrected code path line-by-line, which is different
from running `pytest` and seeing green. **Running the full suite locally
and getting real pass/fail numbers is still the necessary next step** —
this write-up is not a substitute for that, and completion is not being
claimed on the strength of code-reading alone.

### Identity/cardinality — re-confirmed root cause

Reproduced the exact 2-real-students + 1-frame-spurious-detection scenario
again with the requested log format
(`frame | raw_track_id | stable_id | center | matched_existing |
new_identity`) — output is in this session's tool trace. Confirms: the
resolver assigns clean sequential stable ids (1, 2) to the two real
students and its own id (3) to the ghost, and separately confirms (via
the standalone confirmation-gate tests) that id 3 never gets a `Track`
row since it never reaches 3 consecutive frames. No change was made to
`identity_grace_period_seconds` / `identity_match_distance_ratio` this
session either — same reasoning as session 10, this class of bug isn't
about re-matching thresholds.

### Uploaded-video architecture: process fully, then play

Rebuilt per the corrected architecture — two genuinely separate
presentation modes now exist in `dashboard.html`, chosen by the session's
REAL `source_type` from the backend (not the `engine=` URL hint, which
could be stale/wrong on a review link):

- **Uploaded video, fresh run:** shows only a `processingView` panel (an
  honest INDETERMINATE progress bar — there's no reliable total-frame
  count available before completion to compute a real percentage from, so
  a fabricated percentage was deliberately avoided — plus a real frame
  counter and elapsed-time readout from actual WS messages). The Student
  Table, alerts, evidence, charts, and video panels are not in the DOM's
  visible area at all during this phase; WS `frame_update` messages are
  used ONLY to increment the frame counter, `annotated_frame`/`alert`
  messages are explicitly ignored.
- **On `completed`:** switches to `resultsView` and calls
  `enterUploadResultsMode()`, which loads the ORIGINAL input video and the
  NEW complete backend-generated output video (see below) into two real
  `<video>` elements, wires them together with `wireVideoSync()` (native
  play/pause/seeking/timeupdate event cross-wiring with a reentrancy
  guard — functionally tested with 7 scenarios including the reentrancy
  case, all passed), and THEN does a single REST-based
  `refreshAggregates()` call to populate the table/alerts/analytics from
  the fully-finalized session — never progressively.
- **Live camera:** completely untouched — same immediate WS-driven
  `outputImage`/table/alert updates as every prior session, per explicit
  instruction not to touch live behavior.
- Removed session 10's entire buffered-frame-queue playback system
  (`frameBuffer`, `playbackTick`, etc.) outright rather than leaving it
  as unused dead code — it was exactly the disallowed pattern for the
  mode it applied to.

**New backend piece: real output-video file generation**
(`pose_primary_video_routes.py`). A `cv2.VideoWriter` is opened alongside
the input capture (same fps/dimensions, so duration/FPS match exactly)
and writes the SAME annotated frame already being encoded for the (now
progress-only) WS preview — every physical frame gets one written frame,
using the last computed annotation for any frame skipped by
`inference_stride`, so the output file's frame count always matches the
input's. Tries an `avc1` (H.264) → `mp4v` → `XVID` codec fallback chain,
since browsers only natively decode H.264/VP8/VP9/AV1 and a stock
`pip install opencv-python` build frequently lacks a working H.264
encoder. **This could not be verified against a real browser in this
sandbox (no display, no browser)** — if the generated file doesn't play,
check server logs for which codec actually opened
(`logger.info("Output video writer opened with fourcc=...")`) and treat
it as an OpenCV-build issue, not a logic bug; a completely missing writer
degrades gracefully (session still completes, table/alerts/report are
unaffected, only synchronized video playback is unavailable, with an
honest message shown instead of a broken player).

New `MonitoringSession` columns: `output_video_path`, `csv_report_path`.
New endpoints: `GET /videos/{id}/output-file`, `GET /videos/{id}/report.csv`.

### Real CSV reports, canonical identity only

New `backend/services/report_export.py::generate_session_csv_report` —
one row per canonical `Track` (never a raw tracker id), session-level
context repeated per row, real per-student event summary inline. Runs
automatically at session completion, failure is non-fatal (logged,
session still completes). Verified the row-building/formatting logic
directly with realistic fake data (confirmed clean sequential student
ids, correct event-summary formatting) — the actual DB-querying wrapper
around it couldn't be executed here, same sqlalchemy constraint as
everything else.

### Session History / Reports / Alerts / Settings — real, not placeholder

- New `GET /sessions/history` — one real, backend-aggregated row per
  session (video name, duration, per-student risk-category counts, a
  simple explainable weighted risk score — documented formula, not an
  ML/LLM-derived number, and never fabricated when there's no data) plus
  `has_output_video`/`has_csv_report` flags. Registered before
  `/{session_id}` specifically to avoid FastAPI's static-vs-dynamic route
  collision (`/sessions/history` would otherwise be swallowed as a
  `session_id` value).
- New `GET /events/all` — every persisted event across all of a teacher's
  sessions, joined with session context, for the Alerts page.
- Rebuilt `frontend/history.html` (search, risk/status filters, sort,
  pagination, summary stat strip, risk-ring visual reusing the existing
  donut CSS, Play Video / Download CSV actions) — light theme only,
  matching the existing design tokens (`--bg-card`, `--accent`, etc.), no
  colors copied from the user-provided dark reference image, used for
  layout/interaction-model reference only as instructed. Session
  deletion was NOT added — no such backend capability exists yet, and the
  instruction was explicit ("if deletion already exists").
- New `frontend/reports.html` (search + one-click CSV download per
  session with a real report) and `frontend/alerts.html` (search + risk
  filter across all real persisted alerts, links back to the owning
  session).
- New `frontend/settings.html` — genuinely real (not a placeholder):
  sign-out action, and a live system-status panel reading the existing
  `/health` endpoint (database reachability, environment, which AI
  explanation providers are actually configured) rather than fabricated
  toggles for settings that don't exist anywhere in the backend.
- Updated `js/sidebar.js` nav to Dashboard / New Analysis / Session
  History / Reports / Alerts / Settings. Note: "Dashboard" here still
  points at `classes.html` (the existing landing page) — there was no
  pre-existing global (non-session-specific) dashboard to link to, and
  building one from scratch wasn't part of this session's request; flagging
  this pragmatic choice rather than silently repurposing the term.

**Verified this session:** `python3 -m py_compile` across the entire
`backend/` and `tests/` trees (including every file touched); full
inline-script syntax check (Node `--check`) and div-balance check on
`dashboard.html` and all four new/rebuilt HTML pages; 7/7 Node functional
tests of `wireVideoSync` (bidirectional seek, bidirectional play/pause,
sub-threshold drift left alone, over-threshold drift corrected, and
critically the reentrancy-guard test that would catch an infinite
play/pause/seek ping-pong); CSV row-generation logic tested with
realistic fake data. **Not verified, and flagged honestly rather than
glossed over:** actual pytest execution (no sqlalchemy in this sandbox —
same standing constraint since session 6), real browser playback of the
generated output video file (codec availability is a local/OS-level
question this sandbox cannot answer), and real multi-session data
flowing through the new History/Reports/Alerts pages end-to-end.

---

## Session 12 (Confidence column, progressive replay engine, role/teacher exclusion, report semantics)

Investigated two of the user's claims before writing any code, per the
now-established pattern, and both turned out to already be non-issues or
already-built:

- **"Standing shouldn't be treated as suspicious"**: traced the entire
  path — `Standing` isn't even in the pose-primary label vocabulary
  (`backend/behavior/schema.py`'s FOCUSED/WRITING/LOOKING_AWAY only,
  documented there as deliberate — no unvalidated thresholds for
  Sleeping/Standing/etc.), and it only appears once in the codebase, in
  `pose_primary.py::_semantic_agrees`, which is explicitly diagnostic-only
  and never touches `stable_label` or risk. Confirmed by reading
  `temporal_risk.py::_apply_exam_evidence` directly — it checks
  `cba_behavior == "Sleeping"` specifically; nothing checks for
  "Standing" anywhere. **No fix was needed or made** — told the user this
  directly rather than defensively coding around a non-bug.
- **"Report should distinguish AI-flagged from human-confirmed"**: the
  `TeacherReview` model and its three decisions (CONFIRMED_CHEATING /
  SUSPICIOUS_FURTHER_REVIEW / DISMISSED_FALSE_ALARM) already existed
  end-to-end, including the dashboard's Confirm/Further-Review/Dismiss
  buttons. Only the AGGREGATED breakdown was missing from reports/summary
  — a much smaller addition than building the workflow from scratch.

### Confidence — a real, distinct signal from Suspicion/Risk

The pose-primary path is rule-based (yaw/wrist-movement thresholds), not
a learned classifier — it has no native softmax probability to report.
Rather than fabricate one, Confidence now uses: the real CBA classifier's
own probability when CBA is enabled (`cba_confidence`), else the real
pose-detection confidence (`detection_confidence`) — both already
computed, never invented. Documented inline exactly why this is not the
same thing as risk. New `confidence`/`risk_score` fields added to both
live-mode WS `frame_update` payloads (`pose_primary_video_routes.py` and
`live_routes.py`) and the new `StateSnapshot` persistence below, so the
Student Table's new Confidence column works identically whether live or
replaying. Table also gained a Status column (Active / Not in frame).

### Progressive replay — new persistence layer + cutoff-based rendering

This was the core ask and the biggest piece. New `StateSnapshot` model —
one row per processed frame per CONFIRMED student (`behavior`,
`confidence`, `risk_level`, `risk_score`), written in the same
confirmation-gated block as `BehaviorObservation` (session 9/10/11's
identity work untouched). Unlike `BehaviorObservation`'s transition-only
sparsity, this is genuinely continuous — confidence and risk score
fluctuate independently of the behavior label, so a transition-only log
would lose exactly the data replay needs.

New `GET /sessions/{id}/timeline-data` — fetched exactly ONCE after
`enterUploadResultsMode()`, returns every confirmed student's full
snapshot series plus the complete event list. Frontend
`renderReplayStateAt(ts)` then does a pure lookup — no backend calls, no
re-inference — against this already-fetched data: `findStateAt()` finds
the latest snapshot at-or-before a timestamp per student (feeds the
Student Table's live-looking state), while a separate cumulative tally
(every snapshot with `video_ts <= ts`, summed across all students) feeds
the Behavior Distribution chart, so it genuinely builds up over playback
instead of appearing fully-formed. A student whose `first_seen_video_ts`
is still in the future relative to the current playback position is
excluded from the table entirely — rows appear as the timeline reaches
them. Wired to `inputVideo`'s `timeupdate` event (throttled to ~0.4s to
avoid excessive re-renders; the two videos are already sync-locked via
session 11's `wireVideoSync`, so one listener covers both). Existing
render functions (`renderTable`, `renderAnalytics`, `renderEventListPane`,
etc.) were reused as-is by repopulating the same `tracks`/`alerts` globals
from the cutoff-filtered data each tick, rather than rewritten — a live
session's WS-driven state and a replay's precomputed-lookup state now
just take different paths to populating the same data structures.

**Verified:** functional Node tests of `findStateAt` (exact-boundary
lookups, before-any-data returns null, past-the-end holds the last known
state) and the cumulative-tally/visibility logic (a late-appearing
student correctly excluded before their first-seen timestamp, and —
critically — an assertion that the chart total is monotonically
non-decreasing as the cutoff advances, which would catch a chart that
"resets" or flickers backward). All passed. Standard py_compile /
Node --check / div-balance checks on the backend and `dashboard.html`.
New DB-level regression test
`test_state_snapshots_persist_confidence_and_risk_for_confirmed_students`
(reuses session 11's ghost-detection fixture — confirms snapshots exist
ONLY for the two real confirmed students, never the 1-frame ghost) —
same sqlalchemy-unavailable caveat as every integration test in this
repo, not executed here.

### Role / Teacher-Invigilator exclusion

New `Track.role` column (default `STUDENT`) and `Track.counts_as_student`
property (`False` only for `TEACHER`/`INVIGILATOR`). New
`POST /sessions/{id}/tracks/{track_id}/role` — examiner-only confirmation,
exactly as the spec requires; **deliberately did not build an automatic
"this looks like a teacher" candidate-suggestion heuristic**. Two reasons:
the spec itself lists this as a "may", not a "must", and this codebase has
an explicit, stated policy (`backend/behavior/schema.py`'s own docstring)
against inventing unvalidated behavioral thresholds — a
persistent-standing-near-the-front heuristic would be exactly that. Every
place a "student" is counted was updated to filter through
`counts_as_student`: `/sessions/{id}/students` (default-excludes, new
`include_non_students=true` param for an audit view), `/sessions/{id}/
summary`, `/sessions/{id}/timeline-data`, `/sessions/history`,
`/events/all`, and `report_export.py`'s CSV. A role change updates one
column — it **never deletes** the Track row or its accumulated
`BehaviorObservation`/`StateSnapshot`/`RiskEvent` rows, confirmed with a
new dedicated regression test
(`test_track_role_exclusion_never_deletes_data`) that explicitly re-reads
the row after the role change and asserts the accumulated data is still
there. Dashboard's Selected Student panel gained Confirm Teacher /
Confirm Invigilator / Confirm Student buttons.

### Report semantics: AI-flagged vs human-confirmed vs dismissed

`SessionSummaryOut` gained `ai_flagged_count` / `human_confirmed_count` /
`human_dismissed_count` / `human_further_review_count`, computed by
joining each student-role `RiskEvent` with its `TeacherReview` (absence of
a review = still AI-flagged, unreviewed). Same breakdown surfaced in the
dashboard's completion banner and, more durably, restructured into the
CSV report's header block plus a per-event decision tag in each student's
event-summary column (`12.4s:HIGH:CONFIRMED_CHEATING` vs
`30.0s:MEDIUM:AI_FLAGGED_UNREVIEWED`) — so a reader of the CSV can never
mistake "8 flagged" for "8 confirmed cheating cases."

**Standing limitations to flag honestly:** the replay engine's per-frame
`StateSnapshot` table will grow substantially for long videos (a few
thousand rows per student per 10 minutes of footage) — fine at the scale
this project has been built for so far, but worth knowing if sessions get
much longer or far more numerous. As with every other backend change this
project has made, none of this has been run against real weights, a real
browser, or `pytest` in an environment with the actual dependencies
installed — that remains the standing, repeatedly-flagged next step.

---

## Session 13 (alerts/evidence regression fix + video-label smoothing)

User tested v12: progressive tables confirmed working well, but reported
two problems — clicking an alert now says "no evidence found" (worked
before), and the output video's on-screen labels change too fast/flicker
distractingly, compared to a Streamlit feasibility prototype they built
and shared as a reference for the desired smoothness (explicitly not as
something to copy the detection/tracking logic from).

### Alerts/evidence regression — found and fixed

This was a real bug I introduced in session 12, found by direct code
inspection rather than guessing: `renderReplayStateAt()` (the new
progressive-replay function) pushed raw `RiskEventOut`-shaped objects
(field name `id`) straight into the `alerts` array, but every OTHER
consumer of that array (`renderEventListPane`, `selectEvent`,
`selectStudent`'s onclick handlers) has always expected field name
`event_id` — the exact mapping `refreshAggregates()` already did
correctly a few sessions ago (`event_id: e.id`) when populating `alerts`
from the same endpoint shape. Since `event_id` was `undefined` on every
replay-sourced alert, every click resolved to nothing, and
`loadEvidenceImage` was called with `eventId=undefined`, which is exactly
"no evidence found." Fixed by normalizing at the single insertion point
in `renderReplayStateAt` to match the established shape. Reproduced the
exact bug and confirmed the fix with a Node test that replays both the
old (broken) and new (fixed) code paths against the same fake data —
confirmed the old path leaves `event_id` undefined and the click
correctly resolves to nothing, and the fixed path resolves the real
event with its real `has_evidence` flag.

### Output video label smoothing — presentation-only fix

Investigated first: `evidence.stable_label` is already temporally
debounced by the pose-primary engine (unchanged, per every prior
session's instruction not to touch it), so the RAW label data was never
the problem. The mismatch is that debouncing is frame-COUNT-based
(typically confirms in 3-8 PROCESSED frames), which at real backend
throughput is well under a second of video-time — technically correct,
real-time-accurate data, but visually reads as flicker to someone
watching a normal-speed video continuously, in a way the same update
frequency wouldn't in a table cell. The user's reference Streamlit
prototype avoids this by deriving its on-screen label from a slow-moving
10-second rolling ratio rather than an instantaneous/near-instantaneous
classification.

**Fix, scoped exactly where the user asked ("how the output video should
be annotated") and nowhere else:** new
`backend/services/frame_annotation.py::DisplayLabelSmoother` — a
PURELY COSMETIC, real-video-time-based hold/hysteresis applied only at
the moment of drawing. It does not touch `evidence.stable_label`, risk
scoring, event generation, `StateSnapshot`/`BehaviorObservation`
persistence, or the Student Table's live values — all of those keep
reading the real, unsmoothed, already-debounced data exactly as before.
Only the text/color actually drawn on the annotated video/live preview is
held steady until the real label has been consistently different for
`display_label_min_hold_seconds` (new, explicitly PROVISIONAL setting,
default 1.5s) of real video time — time-based rather than frame-count-based
specifically so it behaves consistently regardless of backend fps.
Deliberately does NOT smooth the risk-level border or `[ALERT:...]` tag —
a genuine risk escalation must always be visible immediately on the
recording; only the routine behavior-label flicker is smoothed. Wired
into both the uploaded-video output-video-writer/WS-preview path (one
smoother instance per processing run) and the live-camera path (attached
directly to the per-session orchestrator instance so it persists across
the live path's per-frame HTTP calls via the existing session cache,
defaulting to unsmoothed via `getattr(..., None)` for any code path that
constructs an orchestrator without one, e.g. existing tests).

**Verified for real, not just reasoned through** — cv2 happens to be
installed in this sandbox even though sqlalchemy/pydantic aren't, so this
one was actually executed: re-ran all 4 pre-existing `annotate_frame`
tests' logic with real cv2 rendering (still pass, confirming the new
optional `smoother`/`video_ts` parameters are fully backward compatible),
plus 2 new tests exercised with real pixel comparisons — a brief flicker
before the hold period produces a PIXEL-IDENTICAL frame to the previous
one (not just an identical label string), and a change held past the
hold period produces a genuinely different frame; separately confirmed
the risk border is never delayed by an in-progress label hold. All of
this passed. Added the same two tests permanently to
`tests/unit/test_frame_annotation.py` — the test FILE itself couldn't be
executed via the actual test runner (its imports pull in
`backend.inference.schemas`, which needs pydantic, unavailable here), but
its exact logic was validated line-for-line via an equivalent standalone
script using real cv2, shown in this session's tool output.

---

## Session 14 (adopted user's improved frame_annotation.py; eliminated the real divergent copy in run_video.py)

User provided a substantially improved `frame_annotation.py` (bbox EMA
smoothing, label-position smoothing, exam-mode instant Looking-Away
display, color-matched label cards, confidence text) as the reference
implementation, and asked that the dashboard's output-video path and
`scripts/run_video.py` converge on ONE consistent annotation system.

**Adopted their implementation essentially verbatim** — one real bug found
and fixed before wiring it in: `DisplayLabelSmoother.__init__` hardcoded
`self.mode = SessionMode.CLASSROOM_MODE` with no way to ever receive a
session's real mode, meaning the documented "EXAM MODE: Looking Away is
immediate" behavior could never actually fire for a real exam session —
confirmed with a dedicated test proving exactly that failure mode before
fixing it (see test 8 in this session's verification, run against the
actual file source). Fixed by adding a `mode` constructor parameter and
wiring the session's real `SessionMode` through at both places a smoother
gets constructed (`pose_primary_video_routes.py`'s upload path,
`live_routes.py`'s live path) — the exact same `mode` variable each file
already had in scope for the orchestrator itself, nothing new to compute.

**Found and fixed the actual "second/inconsistent annotation system" the
user was worried about** — it wasn't in the dashboard's own upload path
(that already used the shared module since session 13), it was
`scripts/run_video.py`, which had its own separate, divergent
`_annotate_frame` (plain rectangle + text, no smoothing, mutated frames
in place) that never called into `frame_annotation.py` at all despite
that module's own docstring claiming it did. Removed
`_annotate_frame` and its local `BEHAVIOR_COLORS_BGR`/
`RISK_BORDER_COLOR_BGR` copies entirely; `run_video.py` now imports and
calls the same `annotate_frame`/`DisplayLabelSmoother` as both API
routes, including the stride>1 "hold the last real overlay for skipped
frames" pattern the API route already had (run_video.py previously just
wrote raw unannotated frames for skipped strided frames — now consistent
across all three call sites). Removed the now-unused `PoseBehaviorLabel`
import that only `_annotate_frame` had needed.

**Verified for real, not just reasoned through.** This module now imports
`SessionMode` at module level (needed for the mode fix above), which
transitively requires pydantic — meaning, unlike session 13, this module
can no longer be `import`-ed directly in this sandbox (confirmed: the
import fails exactly as expected). Worked around it the same way this
project has handled every other pydantic-blocked module: loaded the
ACTUAL file's source text, substituted only the one blocking import line
with a lightweight equivalent, and executed the real, unmodified
class/function code. Ran 8 checks against that real source with real
cv2 rendering: visible pixels actually drawn, original frame never
mutated, bbox EMA genuinely smooths toward a new position rather than
jumping, exam-mode shows Looking Away with zero hold delay, classroom
mode still holds the same scenario, `insufficient_evidence` doesn't
disturb a stable displayed label, the risk border still draws and is
still never delayed by the smoother, and — directly proving the bug
this session fixed was real — the same scenario constructed WITHOUT
passing `mode=EXAM_MODE` explicitly (i.e. the old hardcoded-default
behavior) confirms exam-mode's instant-alert behavior would have
silently never triggered. All 8 passed. Standard `py_compile` across the
entire `backend/`, `scripts/`, and `tests/` trees, plus a grep confirming
zero remaining references to the deleted `_annotate_frame` and exactly
one `annotate_frame` implementation left in the whole codebase.

**Nothing else needed to change.** `annotate_frame`'s public signature is
identical to session 13's version (same parameters, same optional
`smoother`/`video_ts`), so `pose_primary_video_routes.py`'s output-video
writer, the `GET /videos/{id}/output-file` endpoint, and the dashboard's
frontend (which just plays whatever file that endpoint serves) were
already fully compatible — confirmed by inspection, no dashboard.html
changes were required or made this session, so the progressive replay,
alerts, evidence, and analytics work from sessions 12/13 is untouched.

---

## Session 15 (Session History root-cause fix, CSS redesign adopted, gap analysis for the 65-section behavior spec — per explicit "do not code immediately")

This message bundled three genuinely different things. Handled in order of
what was actually actionable.

### Session History "shows no data" — real, systemic root cause found and fixed

This wasn't a Session-History-specific bug at all. `backend/database/
session.py::init_db()` only ever called `Base.metadata.create_all(bind=
engine)`, which creates tables that don't exist yet — it does **not** add
new columns to a table that already exists. This project has no formal
migration tool (no Alembic). Across sessions 6 through 14, many new
columns were added to already-existing tables (`Track.role`,
`Track.latest_risk_level`, `Track.behavior_counts_json`,
`MonitoringSession.output_video_path`, `.csv_report_path`,
`.frames_processed`, etc.). On a database file created before one of
those additions — which is exactly what a teacher testing this project
incrementally across many sessions would have — querying any of those
columns raises a real `sqlite3.OperationalError: no such column`, which
surfaces as the endpoint failing. `/sessions/history` was simply the
first place this became visible because it's the endpoint that reads the
most newly-added columns at once, but the same failure mode could affect
`/sessions/{id}/summary`, `/sessions/{id}/students`, and others too.

**Fix:** `_add_missing_columns()`, run once at `init_db()` right after
`create_all()`. Introspects the actual on-disk schema (SQLite only, via
`sqlalchemy.inspect`) and, for any column present in the current models
but missing from an existing table, runs a plain `ALTER TABLE ... ADD
COLUMN`. Strictly additive — never drops, renames, or modifies an
existing column, never touches existing row data, and is a no-op once
the schema is current. Confirmed safe before writing it: every column
added to a pre-existing table across this project's history is nullable
(none use `nullable=False`), so `ADD COLUMN` never violates a NOT NULL
constraint against existing rows; the only `nullable=False` columns in
the whole schema belong to fields that were part of a table's *original*
definition (created fresh by `create_all()` either way).

**Verified with real SQLite** (Python's built-in `sqlite3` module needs
no extra dependency, unlike SQLAlchemy): built a table missing the newer
columns with an existing row already in it, confirmed the exact reported
failure (`no such column: role`), applied the fix's exact `ALTER TABLE`
logic, and confirmed the query succeeds afterward with the original row's
data completely intact and the new columns correctly `NULL` rather than
erroring. Shown directly in this session's tool output.

### New style.css — adopted as the design reference, as instructed

Swapped in wholesale, since it was provided as a complete, ready
redesign with an explicit "no HTML/JS changes required" note. Verified
that claim rather than assuming it: wrote a script that extracts every
literal class name referenced across every HTML page and both JS files
and checked it against every class actually defined in the new CSS —
full coverage, no gaps (the only "missing" classes it flagged were either
regex noise from template-literal parsing, or classes that belong to the
downloadable report HTML's own self-contained `<style>` block, which was
never meant to use `style.css` at all). Also specifically checked that
`sidebar.js`'s generated markup (`.brand-block`, `.brand-logo`,
`.brand-text .name/.tagline`, `.icon`, `.spacer`, `.user-chip`) matches
what this new CSS expects structurally — it already does, since that
markup was originally built anticipating exactly this kind of visual
treatment. CSS brace-balance and full backend/frontend syntax checks all
still pass after the swap.

### frame_annotation.py fragment — flagged, not merged

The pasted fragment (document 8) was a partial mid-function snippet — it
begins inside a "risk marker" bar-drawing block referencing
`risk_bar_y1`/`risk_bar_y2` with no visible definition of where those
values come from, and ends with an `encode_frame_to_base64_jpeg` that's
identical to what's already in the file. Rather than guess at the
missing surrounding code (which could silently produce a broken or
subtly wrong annotation function), this was **not** merged in. If a
further-evolved `frame_annotation.py` beyond session 14's version is
wanted, the complete file is needed — same issue as `run_video.py` not
actually arriving in an earlier session's upload.

### The 65-section Classroom/Exam behavior specification — gap analysis only, per explicit instruction

The spec's own section 11 says "FIRST TASK — DO NOT CODE IMMEDIATELY,"
so no implementation was attempted this session. Instead, real code was
inspected (not guessed at) to answer the requested EXISTS/PARTIAL/
MISSING/BROKEN classification for the areas most relevant to what's
being asked to expand:

- **OD (EduGuard-OD-v1) integration — EXISTS, and already correct on the
  point the spec cares most about.** `backend/inference/object_detection.py`
  runs on the full frame, unconditionally, every frame — confirmed it is
  NOT gated behind CBA/pose classification anywhere in the orchestrator
  (`detected_objects = self.object_detector.detect(frame, ...)` runs
  before any per-track behavior branching). Locked 20-class taxonomy
  (`mobile_phone`, `book`, `calculator`, `laptop`, `earphones`,
  `water_bottle`, etc.) confirmed against real weights per the module's
  own docstring — matches the object list the spec asks for closely.
- **Object-to-student association — PARTIAL.** Real logic exists
  (`backend/inference/association.py`): nearest-centroid-within-
  max-distance, unassociated objects correctly dropped rather than
  guessed at. But it always picks a single "best" track with no ambiguity
  handling — the spec's explicit `Object_Association_Uncertain` state
  (section 34) for genuinely ambiguous cases (two equidistant students)
  does not exist.
- **Phone presence vs. phone usage — this is the one clear BROKEN finding,
  not just a gap.** The spec is emphatic and repeated (sections 9, 20,
  21, 58) that mere object association must never itself imply usage.
  Found in `backend/behavior/temporal_risk.py::_apply_exam_evidence`:
  the instant ANY object (including a phone merely lying on a desk,
  spatially nearest to a track) is associated, a risk-score bonus is
  applied that same frame — `bonus = 0.25 if "mobile_phone" in objects
  else 0.1`. No wrist/hand-proximity check, no usage-specific temporal
  confirmation distinct from generic risk accumulation — exactly the
  `phone present ≠ phone usage` failure mode section 58 explicitly calls
  out as something the implementation must protect against. (Some
  softening exists incidentally: `EventEngine`'s own cooldown/dedup means
  a single frame's score bump alone won't yet create a persisted
  `RiskEvent` — but the *scoring* itself already conflates presence with
  usage well before that stage.)
- **CBA integration — EXISTS and correctly scoped**, matching the spec's
  locked 7-class taxonomy exactly (`backend/inference/schemas.py::
  BehaviorLabel` — Looking_Forward/Raising_Hand/Reading/Sleeping/
  Standing/Turning_Around/Writing/UNKNOWN, nothing fabricated). Already
  correctly kept supplementary — confirmed via `pose_primary.py::
  _semantic_agrees`'s own docstring that it never overrides
  `stable_label`. Raw CBA classification is already threaded through to
  the WS `frame_update` payload (`cba_behavior` field, added session 14)
  but not yet surfaced as a distinct "Secondary Behavior" column
  anywhere in the Student Table UI — data exists, display doesn't
  (PARTIAL).
- **Interaction/movement dimensions (Talking, Looking_Toward_Peer,
  Group_Interaction, Standing/Left_Seat/Moving_Around state machine,
  Object_Interaction vs. Playing) — confirmed entirely MISSING.**
  Grepped the whole backend tree for any trace of this logic (talking,
  peer, interaction, left_seat, moving_around, group_interaction) —
  zero matches anywhere. This is a genuinely new subsystem, not an
  extension of something partially built.
- **Multi-dimensional student state (primary + secondary + interaction +
  movement + objects, independently, not mutually exclusive) — MISSING**
  as a data model. `Track`/`StateSnapshot` currently store one
  `behavior` string per snapshot; there's no structure yet for holding
  several independent dimensions per student per moment. This is the
  most architecturally significant gap, since a real implementation of
  sections 5–6 would need new columns/tables (or a JSON blob) to avoid
  forcing everything back into one mutually-exclusive field.
- **Existing tests** — `tests/unit/test_association.py` exists and
  covers the association module already reviewed above; no equivalent
  test coverage exists yet for the interaction/movement/multi-object
  behaviors described in the spec, since none of that logic exists yet
  either.

**Not attempted this session, deliberately:** implementing any of
sections 5–58 of the specification, per its own explicit "do not code
immediately" instruction. The phone presence-vs-usage finding above is a
real, provable bug (not a request for a new feature) and would be a
reasonable, well-scoped starting point for the next session if that's
the priority — everything else is new subsystem design that needs a
scoping conversation given how large section 6's multi-dimensional state
model alone is.

---

## Session 16 (real, runtime-verified implementation of extended behaviors — not documentation)

User correctly rejected session 15's gap analysis as insufficient and
demanded proof the behaviors actually run, reach persisted data, and
don't regress the locked pose-primary logic. This session builds and
verifies that, end to end. Per a later message, GROUP_INTERACTION was
explicitly deprioritized (kept, best-effort) in favor of making sure
every other behavior is solid.

### Architecture: strictly additive, separate from the locked engine

New `backend/behavior/extended_rules.py::ExtendedBehaviorEngine` —
completely separate state and code path from `PosePrimaryBehaviorEngine`.
Reads that engine's already-computed `FrameEvidence` (head_down, wrist
activity, raw_yaw_deg, stable_label) plus raw keypoints and OD
associations; never writes back to it, never changes `stable_label`.
Wired into `pose_primary_orchestrator.py` as `self.extended_engine`, a
second, independent instance alongside `self.engine`.

### Traceability table (as requested)

| Behavior | Source file / function | Rule | Required evidence | Temporal persistence | Classroom | Exam | Evidence capture | Student Table |
|---|---|---|---|---|---|---|---|---|
| FOCUSED / WRITING / LOOKING_AWAY | `pose_primary.py::PosePrimaryBehaviorEngine.process` | **Unchanged, locked** | yaw, wrist movement | pose-primary's own stabilizer (unmodified) | Normal | Normal/Deviation | Yes (existing) | Yes (existing) |
| RAISING_HAND | `extended_rules.py::process_track` | `wrist.y < shoulder.y` (either side) | L/R wrist + shoulder keypoints | 2 consecutive frames (`raise_hand_persistence_frames`) | Normal | Normal | No (not risk-relevant) | Yes, `secondary.raising_hand` |
| STANDING | `extended_rules.py::process_track` | torso vertical span (hip↔shoulder, shoulder-width-normalized) drops below 55% of the track's own seated baseline | hips + shoulders; **no leg keypoints exist in this model**, honestly documented as a proxy | baseline over 15 frames, then 8 consecutive deviating frames | Normal (never auto-flagged as suspicious) | Deviation/review only per policy | No | Yes, `secondary.standing` |
| TURNING_AROUND | `extended_rules.py::process_track` | same yaw signal as Looking_Away, but ≥1.6× the threshold | `raw_yaw_deg` (reused from pose-primary evidence) | 10 consecutive frames (vs. Looking_Away's own, shorter one) | Attention event | High/review | No | Yes, `secondary.turning_around` |
| SLEEPING | `extended_rules.py::process_track` | head-down AND both wrists' active-ratio ≤ 0.05 | `evidence.head_down`, `left/right_wrist_active_ratio` | 20 consecutive frames (deliberately long) | Medium | Deviation | No | Yes, `secondary.sleeping` |
| READING | `extended_rules.py::process_track` | head-down + book/lecture_notes associated + wrist activity present but not meeting Writing's own threshold | `evidence.head_down`, `.writing_evidence`, associated objects | 6 consecutive frames | Normal | Normal | No | Yes, `secondary.reading` |
| MOBILE_PHONE_DETECTED | `extended_rules.py::process_track` | `mobile_phone` object associated to this track (`association.py`) | OD detection + nearest-centroid association | none — factual, immediate | Shown in table | High/Critical-eligible | No (detection isn't the violation) | Yes, `secondary.mobile_phone_detected` |
| USING_MOBILE_PHONE | `extended_rules.py::process_track` + `_object_near_a_wrist` | phone bbox within 1.4× its own diagonal of a wrist keypoint | phone bbox + wrist keypoints | 5 consecutive frames | High/review | **CRITICAL** | **Yes** — existing evidence-capture pipeline fires on the resulting RiskEvent | Yes, `secondary.using_mobile_phone` |
| LAPTOP_PRESENT / USING_LAPTOP | same, laptop-specific | same pattern, 1.6× proximity ratio | laptop bbox + wrist keypoints | 6 frames for usage | Normal / High-review | High/Critical per policy | Yes, on resulting event | Yes |
| EARPHONES_PRESENT | `extended_rules.py::process_track` | association only — no reliable worn-vs-used distinction available | OD + association | none | Medium/review | High/Critical per policy | Yes, on resulting event | Yes |
| OBJECT_INTERACTION | `extended_rules.py::process_track` | any of the other 15 OD classes (calculator, pen, water_bottle, etc.) near a wrist, sustained | object bbox + wrist keypoints | 4 frames | Informational | Informational | No | Yes, `secondary.object_interaction` — the deliberate, honest stand-in for "Playing" (see below) |
| PEER_INTERACTION / GROUP_INTERACTION | `extended_rules.py::evaluate_interactions` | pairwise proximity (≤260px centers) + BOTH people's yaw mutually pointing at each other | bbox centers + yaw for every visible track, evaluated once per frame across the whole set | 8 consecutive qualifying frames per pair | Normal/review | High/review | No | Yes |
| INSUFFICIENT_EVIDENCE | `extended_rules.py::process_track` | reuses pose-primary's own already-working INSUFFICIENT_EVIDENCE determination (real signal — the upstream tracker has no per-keypoint confidence field at all, confirmed by inspection, so a second confidence-based check would never fire against real data) | `evidence.stable_label` | none — propagated the frame it occurs | Uncertain | Uncertain | No | Yes |

**"Playing" was explicitly not implemented as its own label** — per the
spec's own instruction and this codebase's standing anti-fabrication
policy, the real evidence (object presence + hand proximity) cannot
reliably distinguish playing from ordinary handling. `OBJECT_INTERACTION`
is the honest, evidence-backed substitute the spec itself recommended
instead of a fabricated confident label.

**Old fallback chain removed as the final classifier — confirmed, not
assumed.** Traced `pose_primary.py::process` directly: it was already NOT
a blind `if/elif/else` to Focused for every case — it already had a real
INSUFFICIENT_EVIDENCE path when core evidence (yaw AND head-position) is
entirely missing. What extends this now is that FOCUSED, as the pose-
primary label, sits alongside — not beneath — a much richer set of
independent secondary dimensions evaluated every frame, so a track that
resolves to "Focused" primarily can simultaneously carry `raising_hand`,
`standing`, `using_mobile_phone`, etc. — exactly the multi-dimensional,
non-mutually-exclusive state the spec requires, without needing to touch
or reorder pose-primary's own locked decision chain at all.

### The one proven, fixed bug (risk engine)

`backend/behavior/temporal_risk.py::_apply_exam_evidence` used to add a
risk-score bonus the instant ANY object was merely associated with a
track — a phone lying untouched on a desk got the same treatment as
active usage. Fixed: `ingest()` now accepts real `using_mobile_phone`/
`using_laptop`/`earphones_present` booleans (computed by the extended
engine above) and the score bonus is gated on those, not on raw object
presence. Earphones remain association-gated by deliberate design
(explained in the code) since that evidence genuinely can't distinguish
worn-from-used the way wrist-proximity can for a handheld object.
Updated `tests/unit/test_pose_temporal_risk.py`: renamed/corrected the
test that had encoded the OLD, buggy expectation, and added a NEW direct
regression test (`test_exam_mode_mere_phone_presence_does_not_increase_score`)
proving `objects=["mobile_phone"]` alone no longer moves the score at
all. Manually traced the other two exam-escalation tests that also
happened to pass `objects=["mobile_phone"]`: confirmed by reading the
code that their assertions depend on a hardcoded 0.75 base score + an
explicit HIGH-risk policy floor, entirely independent of the object
bonus — left unchanged, correctly.

### Verified — real functional tests, not assumptions

Every extended rule was tested in isolation with real, hand-constructed
geometry before being wired anywhere: raising hand (fires on sustained
evidence, not a single frame; missing keypoints correctly return "no
evidence" not a fabricated False), standing (baseline-then-deviation,
correctly withheld before a real baseline exists), turning_around
(fires on strong sustained yaw, correctly does NOT fire at Looking_Away's
own weaker threshold), sleeping (head-down + idle wrists only — head-down
with ACTIVE wrists correctly does NOT trigger it), reading, phone/laptop
detected-vs-usage (the core anti-false-positive proof: an object far from
the wrist is reported as detected but never usage), earphones (immediate,
association-only), object_interaction (fires on real proximity, phone
correctly excluded since it has its own dedicated rule), insufficient_
evidence (confirmed working in the EXACT real-runtime data shape —
`keypoints_confidence=None`, since the real upstream tracker has no such
field), and peer/group interaction (proven with exactly computed, not
guessed, geometry — including an honest finding that GROUP_INTERACTION
requires genuinely simultaneous multi-directional evidence and correctly
does NOT fire for a position where that's geometrically impossible,
rather than fabricating it).

**Full multi-student orchestrator-level regression test added**
(`tests/integration/test_pose_primary_orchestrator.py::
test_multi_student_classroom_end_to_end_extended_behaviors_reach_runtime`)
— 4 simulated students through the REAL orchestrator in one scripted run:
student 1 proves regression-lock (primary behavior vocabulary stays
exactly {Focused, Writing, Looking Away, insufficient_evidence}); student
2 proves RAISING_HAND reaches real persisted `StateSnapshot` rows;
student 3 (phone held at the wrist throughout) proves USING_MOBILE_PHONE
reaches persisted rows AND elevates real exam-mode risk; student 4 (phone
detected but never near the wrist) is the direct end-to-end proof of the
fixed bug — DETECTED is reported, USAGE never is, and risk stays
LOW/UNCERTAIN. **This specific test could not be executed here** — same
standing sandbox constraint as every integration test in this project
(no sqlalchemy/pydantic installed) — but every individual rule it
exercises was independently, functionally verified first, and the
orchestrator wiring connecting them was traced line-by-line by hand
(shown in this session's tool output) rather than assumed correct.
**This is the first thing to run locally.**

### What's genuinely NOT done

Frontend surfacing of these new dimensions is minimal — the WS
`frame_update` payload and the replay `StateSnapshotOut` schema both now
carry the full `secondary` dict, but the Student Table UI itself was not
redesigned to display badges/icons for these in this session, given the
priority was proving the backend is real. GROUP_INTERACTION exists and
is tested but was explicitly deprioritized per the user's own follow-up
message — it's real, not fabricated, but hasn't had the same depth of
scenario coverage as the others. The full existing pytest suite still
could not be executed in this sandbox; running it for real remains the
mandatory next step before this can be called verified rather than
"traced and unit-tested as far as this sandbox allows."

---

## Session 17 (surfacing extended behaviors in the actual Student Table UI)

Following up on session 16's explicit note that frontend surfacing was
minimal: without visibility, detection isn't verifiable or usable by a
teacher. Added real UI surfacing for every one of the 14 extended
`SecondaryBehaviors` fields, sourced from the same data already being
computed and broadcast — no new backend work needed, this session is
entirely `dashboard.html`.

- Live WS `frame_update` handler now stores `t.secondary` into the same
  `tracks` map entry confidence/behavior already use.
- Replay's `renderReplayStateAt` now pulls `secondary` from each looked-up
  `StateSnapshotOut` (added to that schema in session 16) the same way it
  already pulls `behavior`/`confidence`/`risk_level`.
- New `secondaryBadgesHtml()` renders small inline badges next to the
  primary behavior in the Student Table — e.g. a row can show "Writing"
  with "📱 Phone In Use" and "👥 Peer Interaction" badges simultaneously,
  which is the actual point of the multi-dimensional, non-mutually-
  exclusive state model built last session: it's now visibly true in the
  UI, not just true in the database. Only ever renders flags that are
  actually true — an absent/false flag renders nothing, never a
  placeholder. Deliberately collapses `mobile_phone_detected`/
  `laptop_present` into their stronger `using_*` counterpart when both are
  true, so a student actively using a phone shows one clear "Phone In
  Use" badge instead of two overlapping/redundant ones.

**Verified:** full dashboard.html syntax + div-balance check, and a
dedicated Node functional test of `secondaryBadgesHtml` covering: no
data/empty data render nothing (no crash), a single true flag renders
exactly one badge, `using_mobile_phone` correctly suppresses the
redundant `mobile_phone_detected`-only badge and shows the stronger
"In Use" wording, detected-but-not-used correctly shows the plain
"Phone" badge instead, and multiple independent badges (raising hand +
phone in use + peer interaction) all render together as they should for
a genuinely multi-dimensional student state. All 5 passed.

**Also recorded:** this session's work was interrupted by a sandbox
filesystem reset partway through (a known environment limitation, not a
data-loss bug in the project itself) — the already-packaged
`EduGuard-AI-v16.zip` in `/mnt/user-data/outputs/` was used to restore
the exact prior state before continuing, and the small number of
frontend edits made after that zip was built (and lost in the reset)
were identified and redone from scratch rather than assumed intact.
Confirmed nothing from session 16's substantial backend work was lost —
only these frontend surfacing edits, made in the same turn as the reset,
needed to be redone.
