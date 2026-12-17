import subprocess


def code_commit() -> str:
    head = subprocess.run(["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True)
    status = subprocess.run(["git", "status", "--porcelain"], check=True, capture_output=True, text=True)
    if status.stdout.strip():
        return head.stdout.strip() + "-uncommitted-changes"
    return head.stdout.strip()
