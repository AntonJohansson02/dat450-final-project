import subprocess
from pathlib import Path

SAVED_COMMIT = Path("outputs/code-commit.txt")


def code_commit() -> str:
    head = subprocess.run(["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True)
    status = subprocess.run(["git", "status", "--porcelain"], check=True, capture_output=True, text=True)
    if status.stdout.strip():
        return head.stdout.strip() + "-uncommitted-changes"
    return head.stdout.strip()


def saved_commit() -> str:
    if not SAVED_COMMIT.exists():
        raise FileNotFoundError(f"{SAVED_COMMIT} is missing; run python commit.py before copying the repository")
    return SAVED_COMMIT.read_text(encoding="utf-8").strip()


def main() -> None:
    SAVED_COMMIT.parent.mkdir(parents=True, exist_ok=True)
    commit = code_commit()
    SAVED_COMMIT.write_text(commit + "\n", encoding="utf-8")
    print(f"{SAVED_COMMIT}: {commit}")


if __name__ == "__main__":
    main()
