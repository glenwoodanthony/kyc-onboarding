"""Add, change or remove a reviewer account for the staff dashboard.

    uv run python scripts/add_reviewer.py USERNAME            # asks for the password
    uv run python scripts/add_reviewer.py USERNAME --remove

Writes REVIEWERS_FILE (default secrets/reviewers.json, git-ignored). The password is
read with getpass, so it never appears on screen or in shell history, and only its
scrypt hash is stored. Removing a user ends their sessions on their next request.

The dashboard also needs SESSION_SECRET (at least 32 characters) in the environment
or .env. One way to make one:

    uv run python -c "import secrets; print(secrets.token_urlsafe(48))"
"""

import argparse
import getpass
import re
import sys
from pathlib import Path

# Run as a file, Python puts scripts/ on the path, not the repo root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from api import auth

USERNAME_PATTERN = re.compile(r"^[A-Za-z0-9._-]{2,50}$")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Manage reviewer accounts.")
    parser.add_argument("username", help="letters, digits, dot, dash or underscore")
    parser.add_argument("--remove", action="store_true", help="delete this reviewer")
    parser.add_argument(
        "--file", type=Path, help="reviewers file (default: REVIEWERS_FILE setting)"
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    path: Path = args.file or auth.get_settings().reviewers_file
    if not USERNAME_PATTERN.fullmatch(args.username):
        print(
            "error: usernames are 2-50 letters, digits, '.', '-' or '_'",
            file=sys.stderr,
        )
        return 2

    reviewers = auth.load_reviewers(path) if path.is_file() else {}

    if args.remove:
        if reviewers.pop(args.username, None) is None:
            print(f"error: no reviewer {args.username!r}", file=sys.stderr)
            return 1
        auth.save_reviewers(path, reviewers)
        print(f"removed {args.username} from {path}")
        return 0

    password = getpass.getpass(f"Password for {args.username}: ")
    if len(password) < auth.MIN_PASSWORD_LENGTH:
        print(
            f"error: use at least {auth.MIN_PASSWORD_LENGTH} characters",
            file=sys.stderr,
        )
        return 2
    if getpass.getpass("Repeat it: ") != password:
        print("error: the passwords don't match", file=sys.stderr)
        return 2

    action = "updated" if args.username in reviewers else "added"
    reviewers[args.username] = auth.hash_password(password)
    auth.save_reviewers(path, reviewers)
    print(f"{action} {args.username} in {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
