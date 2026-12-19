from __future__ import annotations

import hmac
import json

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from backend.api.schemas import LoginRequest, TokenResponse, UserCreate, UserOut
from backend.auth.dependencies import get_current_user
from backend.auth.security import create_access_token, hash_password, verify_password
from backend.config.settings import settings
from backend.database.models import AuditLog, User
from backend.database.session import get_db

router = APIRouter(prefix="/auth", tags=["auth"])


def _privileged_exists(db: Session) -> bool:
    return db.query(User).filter(User.role.in_(("developer", "admin"))).first() is not None


@router.get("/signup-options")
def signup_options(db: Session = Depends(get_db)):
    """Tells the sign-up page whether a developer account can be created and whether it needs a code."""
    first = not _privileged_exists(db)
    code_set = bool((settings.developer_signup_code or "").strip())
    return {"developer_available": first or code_set, "first_developer": first, "code_required": not first}


@router.post("/register", response_model=UserOut, status_code=status.HTTP_201_CREATED)
def register(payload: UserCreate, db: Session = Depends(get_db)):
    existing = db.query(User).filter(User.email == payload.email).first()
    if existing:
        raise HTTPException(status_code=409, detail="Email already registered")
    role = "teacher"
    if payload.role in ("developer", "admin"):
        # "admin" cannot be requested publicly; a developer account needs the access code, except for the
        # very first privileged account on a fresh install (so the operator can get in without touching code).
        if not _privileged_exists(db):
            role = "developer"
        else:
            expected = (settings.developer_signup_code or "").strip()
            given = (payload.access_code or "").strip()
            if not expected:
                raise HTTPException(status_code=403, detail="Developer sign-up is disabled. Ask an existing developer to set a developer sign-up code in the Developer Console.")
            if not hmac.compare_digest(expected.encode(), given.encode()):
                raise HTTPException(status_code=403, detail="Incorrect developer access code.")
            role = "developer"
    user = User(
        email=payload.email,
        hashed_password=hash_password(payload.password),
        full_name=payload.full_name,
        role=role,
    )
    db.add(user)
    db.commit()
    db.refresh(user)
    if role == "developer":
        db.add(AuditLog(actor_id=user.id, action="DEVELOPER_SIGNUP", details_json=json.dumps({"email": user.email})))
        db.commit()
    return user


@router.post("/login", response_model=TokenResponse)
def login(payload: LoginRequest, db: Session = Depends(get_db)):
    user = db.query(User).filter(User.email == payload.email).first()
    if not user or not verify_password(payload.password, user.hashed_password):
        raise HTTPException(status_code=401, detail="Invalid credentials")
    token = create_access_token(subject=user.id)
    return TokenResponse(access_token=token)


@router.get("/me", response_model=UserOut)
def me(current_user: User = Depends(get_current_user)):
    """Real account info for the Settings page — no fabricated profile data."""
    return current_user
