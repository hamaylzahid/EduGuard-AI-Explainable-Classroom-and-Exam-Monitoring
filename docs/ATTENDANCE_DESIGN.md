# Attendance module design

Attendance is isolated under `backend/attendance`, `backend/api/attendance_routes.py`, and the `attendance_*` database tables. It never reads or writes monitoring sessions, tracks, risk events, canonical state, or inference model instances.

The additive tables are `attendance_students`, `student_face_embeddings`, `attendance_sessions`, and `attendance_records`. All mutable attendance actions create an existing `AuditLog` row with an `ATTENDANCE_*` action.

The model contract is local SCRFD + ArcFace through InsightFace/ONNX Runtime. The service reports an explicit unavailable state when either dependency or the model directory is missing; it never fabricates embeddings or attendance records. Threshold calibration is dataset-dependent and must be measured on known, unknown, low-quality, angled, and similar-looking faces before production values are selected.

Implemented contracts include student CRUD, model status, and record confirmation/rejection/status correction. Video/live/image recognition workers remain separate follow-up endpoints and must use temporary face tracks, repeated confirmation, and secure upload handling before marking records present.
