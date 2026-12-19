# EduGuard AI evaluation workspace

Place consented, de-identified data under:

```text
evaluation/
  data/raw/       original videos (never committed)
  data/frames/    sampled frames
  annotations/    verified JSON labels
  predictions/    model outputs
  reports/        generated metrics
```

Use the annotation schema in `annotations.schema.json`. Every label must be reviewed by a human before it is used as ground truth. The system must report uncertainty instead of treating model-generated labels as truth.

Recommended splits are `train`, `validation`, and `test` by video, never by randomly mixed frames from the same video.

