"""Create or promote a developer/admin account from the command line.

Public sign-up only creates teacher accounts, so this is how the first developer
or admin is created (or how a forgotten admin password is reset).

Examples (run from the project root):
    python -m backend.tools.create_admin --email you@example.com
    python -m backend.tools.create_admin --email you@example.com --role developer --name "Your Name"
"""
from __future__ import annotations

import argparse
import getpass
import sys

from backend.auth.security import hash_password
from backend.database.models import AuditLog, User
from backend.database.session import SessionLocal, init_db


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Create or promote a developer/admin account.")
    parser.add_argument("--email", required=True)
    parser.add_argument("--name", default=None, help="Full name (only used when creating)")
    parser.add_argument("--role", choices=("admin", "developer"), default="admin")
    parser.add_argument("--password", default=None, help="Omit to be prompted (recommended)")
    args = parser.parse_args(argv)

    init_db()
    db = SessionLocal()
    try:
        email = args.email.strip().lower()
        user = db.query(User).filter(User.email == email).first()
        password = args.password
        if user is None or password is not None or input("Account exists. Reset its password too? [y/N] ").strip().lower() == "y":
            password = password or getpass.getpass("Password (min 8 characters): ")
            if len(password) < 8:
                print("Password must be at least 8 characters.", file=sys.stderr)
                return 1
        if user is None:
            user = User(email=email, hashed_password=hash_password(password), full_name=args.name, role=args.role)
            db.add(user)
            action = "created"
        else:
            user.role = args.role
            if password:
                user.hashed_password = hash_password(password)
            action = "updated"
        db.add(AuditLog(actor_id=None, action="USER_ROLE_CLI", details_json='{"email": "%s", "role": "%s"}' % (email, args.role)))
        db.commit()
        print(f"Account {email} {action} with role '{args.role}'.")
        return 0
    finally:
        db.close()


if __name__ == "__main__":
    raise SystemExit(main())
