"""Promote an existing account to developer/admin for internal diagnostics."""
from __future__ import annotations
import argparse
from backend.database.session import SessionLocal
from backend.database.models import User

def main():
    parser = argparse.ArgumentParser(); parser.add_argument("email"); parser.add_argument("--role", choices=["developer", "admin"], default="developer"); args = parser.parse_args()
    db = SessionLocal()
    try:
        user = db.query(User).filter(User.email == args.email).first()
        if user is None: raise SystemExit("User not found")
        user.role = args.role; db.commit(); print(f"Updated {user.email} to {user.role}")
    finally: db.close()

if __name__ == "__main__": main()
