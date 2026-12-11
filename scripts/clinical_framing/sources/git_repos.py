"""Pinned git checkouts of the GitHub-hosted sources, and reads of a file exactly as committed."""

import subprocess
from pathlib import Path


def _git(
    repo_dir: Path, config: tuple[str, ...], *args: str, check: bool = True
) -> subprocess.CompletedProcess[bytes]:
    result = subprocess.run(["git", *config, "-C", str(repo_dir), *args], capture_output=True)
    if check and result.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed in {repo_dir}: {result.stderr.decode().strip()}")
    return result


def ensure_git_checkout(url: str, commit: str, repo_dir: Path, config: tuple[str, ...] = ()) -> None:
    """Clone ``url`` into ``repo_dir`` unless present, fetch when ``commit`` is missing, and check it out."""
    if not repo_dir.exists():
        repo_dir.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", *config, "clone", "-q", url, str(repo_dir)], check=True)
    if _git(repo_dir, config, "cat-file", "-e", f"{commit}^{{commit}}", check=False).returncode != 0:
        _git(repo_dir, config, "fetch", "-q", "origin")
    if _git(repo_dir, config, "rev-parse", "HEAD").stdout.decode().strip() != commit:
        _git(repo_dir, config, "checkout", "-q", commit)


def get_git_blob(repo_dir: Path, commit: str, path: str, config: tuple[str, ...] = ()) -> bytes:
    """The bytes of ``path`` as committed at ``commit``, whatever the working tree holds."""
    return _git(repo_dir, config, "show", f"{commit}:{path}").stdout
