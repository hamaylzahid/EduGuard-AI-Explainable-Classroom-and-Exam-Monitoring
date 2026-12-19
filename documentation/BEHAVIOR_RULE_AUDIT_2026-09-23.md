# Behavior policy and logic audit — 23 September 2026

This is a code-logic audit, not a measured camera/model accuracy claim. No labeled
real-world evaluation was performed during this change. Automated tests use
controlled geometry, detections and images to verify behavior and persistence.

Verification completed:

- `tests/unit` and `tests/integration`: **231 passed** (14 warnings); backend
  compilation passed.
- Real-model smoke check: installed `yolo11m-pose.pt` and `EduGuard-OD-v1.pt`
  processed three consecutive frames of an existing uploaded video without error.
  Each frame produced 12 tracked people, 17 keypoints and 17 confidence values per
  person; object output was two bags. Both behavior engines accepted the outputs.
  These counts are model outputs, not ground-truth correctness measurements.

## Required risk policy

| Evidence | Classroom | Exam |
|---|---|---|
| Associated mobile phone detection or confirmed use | HIGH | HIGH |
| Confirmed Turning Around | LOW | HIGH |
| Looking Away, including sustained/repeated observations | LOW | LOW |
| Writing, Reading, Raising Hand, Sleeping, Standing | LOW | LOW |
| Object handling, peer/group interaction, laptop, earphones | LOW | LOW |
| Missing pose without independent phone evidence | UNCERTAIN | UNCERTAIN |

HIGH score is the midpoint between configured HIGH and CRITICAL cutoffs:
`(0.60 + 0.85) / 2 = 0.725`. No exam multiplier or CBA score addition is used.
Phone presence alone is sufficient; use is not required. A speculative
`possible_mobile_phone_use` flag without detected phone/use evidence cannot alert.
CBA remains optional supplementary evidence, never a primary label/risk override.

Implemented in `backend/behavior/temporal_risk.py`. Both video HTTP entrypoints
and live-camera processing use the pose-primary orchestrator. Historical CBA
scoring/fusion modules remain for compatibility/reference, not the video API path.

## Current detection rules

All geometry is an image-space heuristic, not calibrated 3D head pose or proof
of a student's intent. Persistence counts fresh inference updates, not cached
display frames; the duration therefore depends on actual inference sampling rate.

Let `C=(left_shoulder+right_shoulder)/2`, `S=distance(left_shoulder,right_shoulder)`.

| Signal | Formula and default |
|---|---|
| Yaw proxy | `degrees(atan((nose.x-C.x)/S))` |
| Head height | `(C.y-nose.y)/S` |
| Head down | `max_observed_head_height-current_head_height >= 0.10` |
| Normalized wrist | `(wrist-C)/S` |
| Wrist displacement | Euclidean distance between consecutive normalized wrist samples |
| Wrist activity | Fraction of known displacements `>=0.025`, over at most 15 samples |
| Writing | Head down, at least one non-raised eligible wrist with activity `>=0.20` and mean displacement `>=0.025` |
| Looking Away | Absolute yaw `>=15°` for 5 consecutive usable updates |
| Primary stabilization | 3 consecutive new candidates to switch; initial label insufficient evidence |
| Focused | Usable head geometry with neither Writing nor Looking Away candidate; this is a fallback, not proof of attention |
| Raising Hand | Wrist above same-side shoulder for 2 updates |
| Turning Around | Absolute yaw `>=1.6 * primary_yaw_threshold` (24° default), for 10 updates |
| Standing | Both visible legs: hip-knee-ankle angle `>=160°`, vertical hip-to-ankle span / combined leg-segment length `>=0.75`, for 8 updates |
| Sleeping | Head down, both known wrist activity ratios `<=0.05`, no associated book/notes/phone/laptop, for 20 updates |
| Reading | Head down, associated book/lecture notes, writing evidence false, both wrist activity ratios known, for 6 updates; stationary hands are allowed |
| Phone / laptop / earphones presence | Current associated object class; independent of face visibility |
| Phone use | Any associated phone near a usable wrist for 5 fresh joint pose/object observations |
| Laptop use | Any associated laptop near a usable wrist for 6 fresh joint pose/object observations |
| Object handling | Any eligible associated object near a wrist for 4 fresh joint pose/object observations |
| Peer interaction | Two nearby students showing opposite horizontal yaw toward one another, sustained for 8 updates |
| Group interaction | At least two confirmed interaction partners for a student |

Wrist/object distance is distance to the nearest point of the object rectangle
(zero inside). The limit is object diagonal times 1.4 for phone/handling or 1.6
for laptop. These are provisional proximity heuristics, not proof of actual use.

Eligible handling classes: calculator, bag, pencil, charging cable, glasses,
keyboard, markers, mouse, PC, pen, screen, student ID card, wallet, watch, water bottle.

Interaction requires center distance <=260 pixels AND <=2.5 times the larger
person-box width, horizontal separation >=0.25 times that width, and each yaw
toward the other student at least the primary yaw threshold. It indicates possible
interaction; it cannot determine whether speech occurred.

Keypoints require finite nonzero coordinates and confidence >=0.35 when supplied.
Confidence now passes from the tracker to the rules. Missing current wrist data
clears that hand's activity history. Missing yaw breaks consecutive yaw evidence.
Rules requiring other visible body parts can still work with an occluded face.

## Association and state fixes

The object path optionally loads `models/yolo11n.pt` (COCO class 67, cell
phone) alongside EduGuard-OD-v1. This covers small phones that the custom
model misses or labels as laptops. The fallback is phone-only and overlapping
boxes are merged. Object analysis uses 768px input; pose runs every 3 frames
and object detection every 10 frames by default on CPU. The output writer
continues to receive the original frame dimensions and frame rate, so analysis
resizing does not reduce output-video quality.

- Objects rank by distance to person-box boundary, then normalized center distance.
- Phones must be within both the configured 250px limit and 0.15 times person-box
  diagonal. Near-tied phone ownership candidates are left unassigned.
- All associated phones/laptops are checked, not just the first.
- Reused pose frames do not accumulate behavior or identity confirmation.
- Reused object detections do not accumulate phone/laptop/handling confirmation.
- New wrist evidence moving away cancels usage even when the object is cached.
- Missing people reset behavior continuity; a pose gap >1.5 seconds also resets it.
- Cached object evidence expires after 1.5 seconds or the frame-based cache limit.
- Interactions are computed before canonical output, database snapshots and labels.
- Track behavior records store the same canonical label as live/snapshot output.
- Earphone presence displays as **Earphones Present**, not a claim of use.
- Pen handling no longer hides an underlying Writing label.
- Secondary flags remain available even though the main overlay selects one label.

Display priority: Phone Use, Raising Hand, Turning Around, Group Interaction,
Possible Peer Interaction, Laptop Use, Sleeping, Reading, Standing, Phone Presence,
Earphones Present, Handling Object (unless primary is Writing), primary pose label.
Phone labels display immediately in both modes; Turning Around does so in exams.

## Alert and snapshot lifecycle

- A student identity requires 3 fresh pose detections before publishing/persisting
  a student alert, preventing cached one-frame ghost detections from confirming.
- A HIGH event is saved OPEN immediately, with the actual triggering image/bbox.
- Its callback is delivered after saving evidence and a deterministic explanation,
  before optional remote RAG enrichment.
- Continuing observations update the same event. Session end closes it without
  losing its already-saved image. Quiet/missing tracks can close stale events.
- A changed trigger (for example, a phone appearing during Turning Around) closes
  the old event and captures a separate snapshot for the new evidence.
- Same-trigger recurrence uses the existing 20-second cooldown; a changed trigger
  may bypass it. New snapshots are not generated for every repeated HIGH frame.
- New event foreign keys point to actual Track records. Public stable student IDs
  remain unchanged through an accessor that also reads historical event rows.
- Classroom phone explanations do not retrieve examination-misconduct policy.
- Snapshot I/O failures are logged and reflected by missing evidence; the system
  never invents a replacement image or guarantees storage success.

## Configuration and validation

`POSE_BEHAVIOR` and `EXTENDED_BEHAVIOR` accept JSON objects in `.env`, mapped to
their respective dataclasses. For example:

```dotenv
POSE_BEHAVIOR={"yaw_threshold_deg":15.0,"wrist_activity_combination":"max"}
EXTENDED_BEHAVIOR={"turning_persistence_frames":10,"reading_persistence_frames":6}
```

The primary yaw threshold is shared with the extended engine. Invalid thresholds
are rejected. Wrist combination supports `max` (any eligible hand) or `all`;
the formerly misleading `average` option is rejected.

The ground-truth evaluator now includes missing predictions as **Missing Detection**
instead of silently excluding them and inflating reported accuracy.

## Remaining model limits

- 100% detection accuracy cannot be established by code inspection or unit tests.
- Playing versus ordinary object handling is not identifiable from proximity alone.
  Chatting requires speech/mouth evidence not supplied by this pose model. The app
  therefore reports Handling Object and Possible Peer/Group Interaction signals.
- Sleeping versus quiet head-down activity is inherently ambiguous. Reading depends
  on detecting material; material outside view can still lead to mistakes.
- Standing is unknown when legs are occluded; shortened torso is no longer treated
  as standing. Side/back views may hide the facial points required for yaw.
- Head-down calibration needs an upright observation; camera movement, viewpoint,
  occlusion, small students/phones and tracking switches can affect results.
- Stronger attribution rejection reduces wrong-student alerts but can miss ambiguous
  phones. Frame scheduling can miss actions between inference samples.
- Existing historical event records are not migrated or rewritten by this change.

Before claiming deployment accuracy, label representative videos per camera/view,
evaluate per-behavior precision/recall and phone/turning false-alert rates, and count
occluded/missed students as misses. Include independent videos not used for tuning.
