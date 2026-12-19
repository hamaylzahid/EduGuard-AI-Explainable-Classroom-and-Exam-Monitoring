from __future__ import annotations
import datetime as dt
import uuid
from sqlalchemy import Boolean, Column, DateTime, Float, ForeignKey, Integer, String, Text, UniqueConstraint
from sqlalchemy.orm import relationship
from backend.database.models import Base

def _uuid(): return str(uuid.uuid4())

class AttendanceStudent(Base):
    __tablename__ = "attendance_students"
    id = Column(String, primary_key=True, default=_uuid)
    owner_id = Column(String, ForeignKey("users.id"), nullable=False, index=True)
    student_code = Column(String, nullable=False)
    full_name = __import__('sqlalchemy').Column(String, nullable=False)
    class_section = __import__('sqlalchemy').Column(String, nullable=True)
    is_active = __import__('sqlalchemy').Column(Boolean, default=True, nullable=False)
    enrollment_date = __import__('sqlalchemy').Column(DateTime, default=dt.datetime.utcnow)
    created_at = __import__('sqlalchemy').Column(DateTime, default=dt.datetime.utcnow)
    updated_at = __import__('sqlalchemy').Column(DateTime, default=dt.datetime.utcnow, onupdate=dt.datetime.utcnow)
    embeddings = relationship("StudentFaceEmbedding", back_populates="student", cascade="all, delete-orphan")
    records = relationship("AttendanceRecord", back_populates="student")
    __table_args__ = (UniqueConstraint("owner_id", "student_code", name="uq_attendance_owner_student_code"),)

class StudentFaceEmbedding(Base):
    __tablename__ = "student_face_embeddings"
    id = __import__('sqlalchemy').Column(String, primary_key=True, default=_uuid)
    student_id = __import__('sqlalchemy').Column(String, ForeignKey("attendance_students.id", ondelete="CASCADE"), nullable=False, index=True)
    embedding_vector = __import__('sqlalchemy').Column(Text, nullable=False)
    model_name = __import__('sqlalchemy').Column(String, nullable=False)
    model_version = __import__('sqlalchemy').Column(String, nullable=False)
    source_image_path = __import__('sqlalchemy').Column(String, nullable=False)
    created_at = __import__('sqlalchemy').Column(DateTime, default=dt.datetime.utcnow)
    student = relationship("AttendanceStudent", back_populates="embeddings")

class AttendanceSession(Base):
    __tablename__ = "attendance_sessions"
    id = __import__('sqlalchemy').Column(String, primary_key=True, default=_uuid)
    owner_id = __import__('sqlalchemy').Column(String, ForeignKey("users.id"), nullable=False, index=True)
    session_name = __import__('sqlalchemy').Column(String, nullable=False)
    source_type = __import__('sqlalchemy').Column(String, nullable=False)
    source_path = __import__('sqlalchemy').Column(String, nullable=True)
    status = __import__('sqlalchemy').Column(String, default="RUNNING", nullable=False)
    started_at = __import__('sqlalchemy').Column(DateTime, default=dt.datetime.utcnow)
    completed_at = __import__('sqlalchemy').Column(DateTime, nullable=True)
    total_registered_students = __import__('sqlalchemy').Column(Integer, default=0)
    total_present_students = __import__('sqlalchemy').Column(Integer, default=0)
    total_unknown_faces = __import__('sqlalchemy').Column(Integer, default=0)
    timing_json = __import__('sqlalchemy').Column(Text, nullable=True)
    created_at = __import__('sqlalchemy').Column(DateTime, default=dt.datetime.utcnow)
    records = relationship("AttendanceRecord", back_populates="session", cascade="all, delete-orphan")

class AttendanceRecord(Base):
    __tablename__ = "attendance_records"
    id = __import__('sqlalchemy').Column(String, primary_key=True, default=_uuid)
    attendance_session_id = __import__('sqlalchemy').Column(String, ForeignKey("attendance_sessions.id", ondelete="CASCADE"), nullable=False, index=True)
    student_id = __import__('sqlalchemy').Column(String, ForeignKey("attendance_students.id"), nullable=False, index=True)
    status = __import__('sqlalchemy').Column(String, default="NOT_YET_SEEN", nullable=False)
    first_seen_time = __import__('sqlalchemy').Column(Float, nullable=True)
    last_seen_time = __import__('sqlalchemy').Column(Float, nullable=True)
    observation_count = __import__('sqlalchemy').Column(Integer, default=0)
    best_confidence = __import__('sqlalchemy').Column(Float, nullable=True)
    average_confidence = __import__('sqlalchemy').Column(Float, nullable=True)
    evidence_image_path = __import__('sqlalchemy').Column(String, nullable=True)
    manually_confirmed = __import__('sqlalchemy').Column(Boolean, default=False)
    created_at = __import__('sqlalchemy').Column(DateTime, default=dt.datetime.utcnow)
    updated_at = __import__('sqlalchemy').Column(DateTime, default=dt.datetime.utcnow, onupdate=dt.datetime.utcnow)
    session = relationship("AttendanceSession", back_populates="records")
    student = relationship("AttendanceStudent", back_populates="records")
