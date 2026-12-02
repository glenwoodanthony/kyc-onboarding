"""scripts/add_reviewer.py: adds, replaces and removes reviewer accounts."""

import json
from collections.abc import Iterator
from pathlib import Path

import pytest

from api import auth
from scripts import add_reviewer

PASSWORD = "a long enough password"


@pytest.fixture
def typed(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Answers getpass will give, in order."""
    answers: list[str] = []
    replies: Iterator[str] = iter(answers)

    def fake_getpass(prompt: str = "") -> str:
        return next(replies)

    monkeypatch.setattr(add_reviewer.getpass, "getpass", fake_getpass)
    return answers


def run(path: Path, *args: str) -> int:
    return add_reviewer.main([*args, "--file", str(path)])


def test_adds_a_reviewer_with_only_a_hash(tmp_path: Path, typed: list[str]) -> None:
    path = tmp_path / "secrets" / "reviewers.json"
    typed += [PASSWORD, PASSWORD]
    assert run(path, "rev.one") == 0
    stored = json.loads(path.read_text())
    assert list(stored) == ["rev.one"]
    assert PASSWORD not in path.read_text()
    assert auth.verify_password(PASSWORD, stored["rev.one"])


def test_replaces_a_password(tmp_path: Path, typed: list[str]) -> None:
    path = tmp_path / "reviewers.json"
    auth.save_reviewers(path, {"rev.one": auth.hash_password("old password 123")})
    typed += [PASSWORD, PASSWORD]
    assert run(path, "rev.one") == 0
    assert auth.verify_password(PASSWORD, auth.load_reviewers(path)["rev.one"])


def test_removes_a_reviewer(tmp_path: Path) -> None:
    path = tmp_path / "reviewers.json"
    auth.save_reviewers(path, {"a.b": "x", "c.d": "y"})
    assert run(path, "a.b", "--remove") == 0
    assert auth.load_reviewers(path) == {"c.d": "y"}
    assert run(path, "a.b", "--remove") == 1


@pytest.mark.parametrize(
    "answers", [["short", "short"], [PASSWORD, PASSWORD + "x"]], ids=["short", "typo"]
)
def test_refuses_bad_passwords(
    tmp_path: Path, typed: list[str], answers: list[str]
) -> None:
    path = tmp_path / "reviewers.json"
    typed += answers
    assert run(path, "rev.one") == 2
    assert not path.exists()


@pytest.mark.parametrize("name", ["a", "has space", "x/../y", "é"])
def test_refuses_odd_usernames(tmp_path: Path, name: str) -> None:
    assert run(tmp_path / "reviewers.json", name) == 2
