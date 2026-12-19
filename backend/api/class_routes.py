from __future__ import annotations

from typing import List

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from backend.api.schemas import ClassCreate, ClassOut
from backend.auth.dependencies import get_current_user
from backend.database.models import ClassRoom, User
from backend.database.session import get_db

router = APIRouter(prefix="/classes", tags=["classes"])


@router.post("", response_model=ClassOut, status_code=201)
def create_class(payload: ClassCreate, db: Session = Depends(get_db), current_user: User = Depends(get_current_user)):
    class_room = ClassRoom(
        teacher_id=current_user.id, name=payload.name, course=payload.course,
        room=payload.room, student_count=payload.student_count,
    )
    db.add(class_room)
    db.commit()
    db.refresh(class_room)
    return class_room


@router.get("", response_model=List[ClassOut])
def list_classes(db: Session = Depends(get_db), current_user: User = Depends(get_current_user)):
    return (
        db.query(ClassRoom)
        .filter(ClassRoom.teacher_id == current_user.id)
        .order_by(ClassRoom.created_at.desc())
        .all()
    )


@router.get("/{class_id}", response_model=ClassOut)
def get_class(class_id: str, db: Session = Depends(get_db), current_user: User = Depends(get_current_user)):
    class_room = db.query(ClassRoom).filter(ClassRoom.id == class_id).first()
    if class_room is None or class_room.teacher_id != current_user.id:
        raise HTTPException(status_code=404, detail="Class not found")
    return class_room
