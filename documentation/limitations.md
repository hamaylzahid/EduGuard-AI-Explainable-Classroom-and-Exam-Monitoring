# Known Limitations

- **No model weights were available during this build.** All object
  detection, behavior classification, pose estimation, and tracking
  components are therefore unverified in this environment. See
  `VERIFICATION_MATRIX.md`.
- **Thresholds are provisional.** Risk score boundaries, association
  distance, temporal persistence windows, cooldown duration, and decay
  half-life are engineering defaults, not the result of any calibration
  study. See `backend/config/thresholds.yaml`.
- **No ground truth exists for tracking identity accuracy or spatial
  association correctness.** Neither should be claimed as validated until
  measured against labeled data.
- **The system never determines guilt.** Risk levels (LOW/MEDIUM/HIGH/
  CRITICAL/UNCERTAIN) are review signals for a human teacher, not findings
  of misconduct. This is enforced in code (risk scorer never emits a
  verdict) but the ultimate safeguard is the human teacher review workflow,
  which has not been built yet in this pass.
- **RAG is explanation-only.** The provider abstraction is built and
  tested with fake providers; it has not been exercised against real
  Gemini/Groq/Llama endpoints, and retrieval (embeddings/vector search)
  over the IUB knowledge base has not been implemented yet — only the
  structured seed data exists.
- **No frontend, authentication, evidence-clip extraction, or reporting**
  exist yet in this build.
- **Observation now upgraded to a real concern, backed by two independent
  real runs**: in the first real Pose→CBA run (2 sample photos), 14/18
  detected persons were classified `Sleeping`. In a second, larger real run
  against an actual video (313 frames, 6 tracked people), `Sleeping`
  accounted for 987 of 990 (99.7%) classifications, with `Looking_Forward`,
  `Raising_Hand`, `Reading`, `Turning_Around`, and `Writing` never appearing
  even once. Two different real inputs both collapsing almost entirely onto
  one class is a real signal, not noise. Before trusting this model in any
  live deployment: (1) visually confirm what the sample video actually
  shows — it may not be genuine classroom content; (2) sanity-check the
  crop pipeline (`crop_fn` in `run_video.py`/`video_routes.py`) isn't
  distorting aspect ratio/orientation in a way that resembles `Sleeping`
  training images; (3) if possible, run CBA against a small labeled
  validation set to measure real per-class accuracy rather than inferring
  it from unlabeled video.
- **Tracking identity persistence is unverified and now has a concerning
  real signal**: a 10.4-second real video produced track IDs
  `1, 2, 3, 16, 18, 25` — jumping past 25 within 10 seconds is consistent
  with frequent ID switching/re-acquisition rather than 6 genuinely
  distinct people. This directly caused zero risk events to be generated
  despite `Sleeping` (a deviation behavior) dominating almost every frame,
  because each new track_id starts a fresh temporal window (by design —
  see `TemporalBuffer`'s docstring on not re-linking reappearing tracks).
  The temporal/risk/event logic is behaving correctly given its inputs;
  the gap is upstream in tracking stability. Quantifying the real ID-switch
  rate (e.g. with a longer single-person clip) is the next priority.
- **Combined pipeline throughput is measured and slow on CPU**: 0.75 FPS
  on a 1080x1920 video with up to 6 people per frame. This build is not
  real-time on CPU as currently configured; live monitoring would need
  GPU, `INFERENCE_STRIDE` frame sampling, and/or downscaled input to be
  practically usable.
- **No frontend, evidence-clip extraction, or reporting** exist yet in this
  build.
