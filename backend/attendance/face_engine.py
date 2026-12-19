from __future__ import annotations
import importlib.util
import numpy as np
from functools import lru_cache
from threading import RLock
import time
import os
from dataclasses import dataclass
from pathlib import Path

@dataclass(frozen=True)
class AttendanceModelStatus:
    available: bool
    detector: str
    embedder: str
    reason: str = ""

class AttendanceModelUnavailable(RuntimeError):
    pass

class ArcFaceEngine:
    MATCH_MARGIN = 0.05  # minimum gap between best and second-best student for an automatic match
    """Optional local ArcFace/SCRFD adapter. No fake embeddings are generated."""
    def __init__(self, model_dir: str = "./models/attendance"):
        self.model_dir = Path(model_dir)
        self._lock = RLock()
        self.status = self._inspect()
        self._app = None
        self.initialization_ms = 0.0
        self.last_timing = {}
        self.det_size = int(os.getenv("ATTENDANCE_DET_SIZE", "320"))
        os.environ.setdefault("OMP_NUM_THREADS", os.getenv("ATTENDANCE_OMP_THREADS", "4"))
        os.environ.setdefault("ORT_NUM_THREADS", os.getenv("ATTENDANCE_ORT_THREADS", "4"))

    def _inspect(self):
        if importlib.util.find_spec("insightface") is None:
            return AttendanceModelStatus(False, "SCRFD", "ArcFace", "insightface is not installed")
        if importlib.util.find_spec("onnxruntime") is None:
            return AttendanceModelStatus(False, "SCRFD", "ArcFace", "onnxruntime is not installed")
        standard_cache = Path.home() / ".insightface" / "models" / "buffalo_l"
        if not self.model_dir.exists() and not standard_cache.exists():
            return AttendanceModelStatus(False, "SCRFD", "ArcFace", f"model directory missing: {self.model_dir} (or InsightFace cache {standard_cache})")
        return AttendanceModelStatus(True, "SCRFD", "ArcFace", "")

    def require_available(self):
        if not self.status.available:
            raise AttendanceModelUnavailable(self.status.reason)

    def embed_one(self, image):
        """Return one L2-normalized ArcFace embedding; never fabricates output."""
        self.require_available()
        with self._lock:
            return self._embed_one_locked(image)

    def _embed_one_locked(self, image):
        try:
            if self._app is None:
                from insightface.app import FaceAnalysis
                cache_root = Path.home() / ".insightface"
                started = time.perf_counter()
                self._app = FaceAnalysis(name="buffalo_l", root=str(cache_root if cache_root.exists() else self.model_dir.parent), providers=["CPUExecutionProvider"])
                self._app.prepare(ctx_id=0, det_size=(self.det_size, self.det_size))
                self.initialization_ms = (time.perf_counter() - started) * 1000.0
            started = time.perf_counter()
            infer_image = image
            h, w = image.shape[:2]
            max_dim = 640
            if max(h, w) > max_dim:
                scale = max_dim / float(max(h, w))
                import cv2
                infer_image = cv2.resize(image, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
            faces = self._app.get(infer_image)
            detection_ms = (time.perf_counter() - started) * 1000.0
        except AttendanceModelUnavailable:
            raise
        except Exception as exc:
            raise AttendanceModelUnavailable(f"ArcFace/SCRFD inference failed: {exc}") from exc
        if len(faces) != 1:
            raise ValueError(f"expected exactly one usable face, detected {len(faces)}")
        face = faces[0]
        quality = float(getattr(face, "det_score", 0.0) or 0.0)
        if quality < 0.60:
            raise ValueError("face quality is too low")
        vector = np.asarray(getattr(face, "embedding", None), dtype=np.float32)
        norm = float(np.linalg.norm(vector))
        if vector.size == 0 or norm <= 1e-8:
            raise ValueError("ArcFace returned an invalid embedding")
        self.last_timing = {
            "model_init_ms": round(self.initialization_ms, 2),
            "face_detection_ms": round(detection_ms, 2),
            "face_alignment_ms": 0.0,
            "embedding_generation_ms": round(detection_ms, 2),
        }
        return (vector / norm).tolist(), quality

    def identify(self, image, enrolled):
        started = time.perf_counter()
        embedding, quality = self.embed_one(image)
        vector = np.asarray(embedding, dtype=np.float32)
        best = None
        for student, stored in enrolled:
            candidate = np.asarray(stored, dtype=np.float32)
            score = float(np.dot(vector, candidate / max(float(np.linalg.norm(candidate)), 1e-8)))
            if best is None or score > best[2]:
                best = (student, score, score)
        if best is None:
            self.last_timing.update({"embedding_lookup_ms": 0.0, "embedding_comparison_ms": 0.0, "image_total_ms": round((time.perf_counter()-started)*1000.0, 2)})
            return {"status": "UNKNOWN_PERSON", "confidence": 0.0, "quality": quality}
        student, score, _ = best
        threshold = 0.45
        if score < threshold:
            status = "UNKNOWN_PERSON"
        elif score < threshold + 0.08:
            status = "LOW_CONFIDENCE_MATCH"
        else:
            status = "KNOWN_STUDENT"
        self.last_timing.update({"embedding_lookup_ms": 0.0, "embedding_comparison_ms": 0.0, "image_total_ms": round((time.perf_counter()-started)*1000.0, 2)})
        return {"status": status, "student_id": student.id if status != "UNKNOWN_PERSON" else None,
                "student_code": student.student_code if status != "UNKNOWN_PERSON" else None,
                "full_name": student.full_name if status != "UNKNOWN_PERSON" else "Unknown Person",
                "confidence": round(score, 4), "quality": quality}

    def identify_many(self, image, enrolled):
        """Identify every detected face in one model pass (identification only)."""
        self.require_available()
        with self._lock:
            if self._app is None: self.warmup()
            faces = self._app.get(image)
            results = []
            gallery = [(s, np.asarray(v, dtype=np.float32)) for s, v in enrolled]
            for index, face in enumerate(faces):
                try:
                    vector = np.asarray(getattr(face, "embedding", None), dtype=np.float32)
                    norm = float(np.linalg.norm(vector))
                    if vector.size == 0 or norm <= 1e-8: continue
                    vector = vector / norm; quality = float(getattr(face, "det_score", 0.0) or 0.0)
                    # Best score PER STUDENT (a student may have several reference photos), then compare the top two
                    # different students. A face that is almost as close to a second student is not a safe automatic match.
                    per_student = {}
                    for s_, v_ in gallery:
                        sc_ = float(np.dot(vector, v_ / max(float(np.linalg.norm(v_)), 1e-8)))
                        if s_.id not in per_student or sc_ > per_student[s_.id][1]:
                            per_student[s_.id] = (s_, sc_)
                    ranked = sorted(per_student.values(), key=lambda x: -x[1])
                    student, score = ranked[0] if ranked else (None, 0.0)
                    runner_up = ranked[1][1] if len(ranked) > 1 else None
                    status = "UNKNOWN_PERSON" if student is None or score < 0.45 else ("LOW_CONFIDENCE_MATCH" if score < 0.53 else "KNOWN_STUDENT")
                    if status == "KNOWN_STUDENT" and runner_up is not None and score - runner_up < self.MATCH_MARGIN:
                        status = "LOW_CONFIDENCE_MATCH"  # ambiguous between two students: send to teacher review
                    box = getattr(face, "bbox", [0, 0, 0, 0]); box = [float(x) for x in box]
                    results.append({"face_index": index, "bbox": box, "status": status, "student_id": student.id if student and status != "UNKNOWN_PERSON" else None, "student_code": student.student_code if student and status != "UNKNOWN_PERSON" else None, "full_name": student.full_name if student and status != "UNKNOWN_PERSON" else "Unknown Person", "class_section": student.class_section if student and status != "UNKNOWN_PERSON" else None, "match_confidence": round(score, 4), "quality": quality})
                except Exception:
                    continue
            return results

    def warmup(self):
        """Load model handles once without fabricating a recognition result."""
        self.require_available()
        with self._lock:
            if self._app is None:
                from insightface.app import FaceAnalysis
                cache_root = Path.home() / ".insightface"
                started = time.perf_counter()
                self._app = FaceAnalysis(name="buffalo_l", root=str(cache_root if cache_root.exists() else self.model_dir.parent), providers=["CPUExecutionProvider"])
                self._app.prepare(ctx_id=0, det_size=(self.det_size, self.det_size))
                self.initialization_ms = (time.perf_counter() - started) * 1000.0

@lru_cache(maxsize=1)
def get_attendance_engine(model_dir: str = "./models/attendance"):
    """Process-local model/status cache; attendance only."""
    return ArcFaceEngine(model_dir)
