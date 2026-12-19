# Security and privacy controls

- Provider keys belong only in `.env`; `.env` is ignored and the local Groq key was removed. Any previously exposed provider key must be revoked in its provider console.
- `/developer/diagnostics` requires a signed-in user and is read-only. It does not grant developer or admin permissions.
- Session, class, event, attendance, and student endpoints enforce owner scoping.
- `DELETE /attendance/students/{student_id}/biometric-data` removes enrolled face embeddings while preserving attendance history for audit.
- Uploaded video and biometric retention windows are configurable with `VIDEO_RETENTION_DAYS` and `BIOMETRIC_RETENTION_DAYS`.
- Face enrollment should require explicit consent and should be limited to the configured workspace owner.
- Do not commit videos, face images, embeddings, evidence, database files, or secrets.

To grant a trusted account developer access, update its `users.role` value to `developer` or `admin` in the database through an authenticated administrative procedure.
