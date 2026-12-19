from __future__ import annotations

import copy
import datetime as dt
import json
import re

from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, EmailStr, Field, field_validator
from sqlalchemy.orm import Session

from backend.database.models import AuditLog, ProjectProfile

DEFAULT_PROFILE = {
    "project_name": "EduGuard AI",
    "authors": [
        {"name": "Hamayl Zahid", "role": "Developer", "linkedin_url": "", "github_url": "", "portfolio_url": "", "bio": ""},
        {"name": "Zahra Batool", "role": "Developer", "linkedin_url": "https://www.linkedin.com/in/zahra-batool-94673a31a", "github_url": "https://github.com/ZahraBatool2024", "portfolio_url": "", "bio": ""},
    ],
    "supervisor": {"name": "Dr. Mobeen Shahroz", "profile_url": "", "email": "mobeen.shahroz@iub.edu.pk"},
    "university": "The Islamia University of Bahawalpur",
    "department": "",
}

class Author(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(min_length=1, max_length=120)
    role: str = Field(default="Developer", max_length=120)
    linkedin_url: str = ""
    github_url: str = ""
    portfolio_url: str = ""
    bio: str = Field(default="", max_length=1000)

class Supervisor(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(default="", max_length=120)
    profile_url: str = ""
    email: str = ""

class ProjectProfilePayload(BaseModel):
    model_config = ConfigDict(extra="forbid")
    project_name: str = Field(min_length=1, max_length=160)
    authors: list[Author] = Field(min_length=1, max_length=20)
    supervisor: Supervisor = Supervisor()
    university: str = Field(default="", max_length=200)
    department: str = Field(default="", max_length=200)

    @field_validator("authors")
    @classmethod
    def unique_names(cls, value):
        names = [a.name.strip().casefold() for a in value]
        if any(not n for n in names) or len(names) != len(set(names)):
            raise ValueError("Author names must be non-empty and unique")
        return value

    @field_validator("authors", "supervisor")
    @classmethod
    def safe_links(cls, value):
        values = value if isinstance(value, list) else [value]
        for item in values:
            for key in ("linkedin_url", "github_url", "portfolio_url", "profile_url"):
                url = getattr(item, key, "")
                if url and not (url.startswith("https://") or url.startswith("http://localhost") or url.startswith("http://127.0.0.1")):
                    raise ValueError(f"{key} must use HTTPS or localhost")
                if "<" in url or ">" in url:
                    raise ValueError("HTML is not allowed in profile links")
            email = getattr(item, "email", "")
            if email and not re.fullmatch(r"[^\s@]+@[^\s@]+\.[^\s@]+", email):
                raise ValueError("supervisor email must be a valid email address")
        return value

def profile_dict(db: Session) -> dict:
    row = db.query(ProjectProfile).filter(ProjectProfile.id == "default").first()
    if row is None:
        row = ProjectProfile(id="default", profile_json=json.dumps(DEFAULT_PROFILE))
        db.add(row); db.commit(); db.refresh(row)
    try:
        return json.loads(row.profile_json)
    except (TypeError, json.JSONDecodeError):
        return copy.deepcopy(DEFAULT_PROFILE)

def save_profile(db: Session, payload: ProjectProfilePayload, actor_id: str) -> dict:
    data = payload.model_dump()
    row = db.query(ProjectProfile).filter(ProjectProfile.id == "default").first()
    if row is None:
        row = ProjectProfile(id="default")
        db.add(row)
    row.profile_json = json.dumps(data)
    row.updated_at = dt.datetime.utcnow()
    db.add(AuditLog(actor_id=actor_id, action="PROJECT_PROFILE_UPDATED", details_json=json.dumps({"project_name": data["project_name"], "author_count": len(data["authors"])})))
    db.commit(); db.refresh(row)
    return data | {"updated_at": row.updated_at.isoformat() if row.updated_at else None}
