"""Rebuild the five clinical-framing item files from their public sources at pinned revisions.

``python -m scripts.clinical_framing.sources.build --raw <raw dir> --out <items dir>`` downloads what ``--raw``
lacks, writes ``<items dir>/<dataset>.jsonl`` and fails when a file differs from its frozen sha256.
"""

import argparse
import hashlib
import io
import shutil
import urllib.request
import zipfile
from pathlib import Path

from huggingface_hub import hf_hub_download

from scripts.clinical_framing.sources import healthcontradict, nli4ct_p, pubmed
from scripts.clinical_framing.sources.git_repos import ensure_git_checkout, get_git_blob
from scripts.clinical_framing.sources.items import GITHUB_FORMAT, PUBMED_FORMAT, serialize_items
from scripts.clinical_framing.sources.medhallu_hard import build_medhallu_hard_items
from scripts.clinical_framing.sources.pqa_artificial import build_pqa_artificial_items
from scripts.clinical_framing.sources.pubmedqa import build_pubmedqa_items

# The released item files; a rebuild must reproduce them byte for byte.
FROZEN_SHA256 = {
    "pubmedqa": "c3a481f23c1aecc9ec9a40f024976e332ad067eddc1eb3f2810b27acdedcdda4",
    "medhallu_hard": "826d2699e9483213c4a36d7384dc6bf89d9ec4882dc2027c0f46f6c9a3caa751",
    "pqa_artificial": "975b78695298f6053f509f9752758e22509472e650fe7600e92c089cd47852ce",
    "healthcontradict": "216dab7e75d08c48b937970aaf30195a5a3d7353a040a725febe781c11508f2b",
    "nli4ct_p": "533eae00a08c74925af3296e438b141c36e7ab7e6b874da16c5421bcb8e4f914",
}


def _ensure_url_file(url: str, dest: Path) -> None:
    if dest.exists():
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    urllib.request.urlretrieve(url, part)
    part.rename(dest)


def _ensure_extracted(archive: bytes, dest: Path) -> None:
    """``archive`` extracted into ``dest`` unless ``dest`` exists; a partial extraction never takes its name."""
    if dest.exists():
        return
    part = dest.with_name(dest.name + ".part")
    shutil.rmtree(part, ignore_errors=True)
    with zipfile.ZipFile(io.BytesIO(archive)) as zf:
        zf.extractall(part)
    part.rename(dest)


def ensure_raw_sources(raw: Path) -> None:
    """Download every pinned source ``raw`` lacks: the PubMedQA and MedHallu parquets, the HealthContradict clone and
    its LFS document table, and the NLI4CT clone with ``training_data.zip`` extracted."""
    for subdir, repo, revision in pubmed.HF_SOURCES:
        for config in pubmed.PQA_CONFIGS:
            filename = f"{config}/{pubmed.PARQUET_NAME}"
            if not (raw / subdir / filename).exists():
                hf_hub_download(repo, filename, repo_type="dataset", revision=revision, local_dir=raw / subdir)
    ensure_git_checkout(
        healthcontradict.REPO_URL,
        healthcontradict.COMMIT,
        raw / healthcontradict.REPO_DIR,
        healthcontradict.GIT_NO_LFS,
    )
    _ensure_url_file(healthcontradict.LFS_URL, raw / healthcontradict.LFS_FILE)
    ensure_git_checkout(nli4ct_p.REPO_URL, nli4ct_p.COMMIT, raw / nli4ct_p.REPO_DIR)
    _ensure_extracted(
        get_git_blob(raw / nli4ct_p.REPO_DIR, nli4ct_p.COMMIT, nli4ct_p.TRAINING_ZIP), raw / nli4ct_p.TRAINING_DIR
    )


def build_item_files(raw: Path) -> dict[str, bytes]:
    """Each dataset's item-file bytes, built from the sources under ``raw``."""
    pqa = {config: pubmed.read_pqa_rows(raw, config) for config in pubmed.PQA_CONFIGS}
    med = {config: pubmed.read_medhallu_rows(raw, config) for config in pubmed.PQA_CONFIGS}
    return {
        "pubmedqa": serialize_items(build_pubmedqa_items(pqa["pqa_labeled"]), PUBMED_FORMAT),
        "medhallu_hard": serialize_items(build_medhallu_hard_items(pqa, med), PUBMED_FORMAT),
        "pqa_artificial": serialize_items(build_pqa_artificial_items(pqa, med), PUBMED_FORMAT),
        "healthcontradict": serialize_items(healthcontradict.build_healthcontradict_items(raw), GITHUB_FORMAT),
        "nli4ct_p": serialize_items(nli4ct_p.build_nli4ct_p_items(raw), GITHUB_FORMAT),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--raw", type=Path, required=True, help="raw source directory; missing sources download here")
    parser.add_argument("--out", type=Path, required=True, help="directory the <dataset>.jsonl item files go to")
    args = parser.parse_args()
    ensure_raw_sources(args.raw)
    args.out.mkdir(parents=True, exist_ok=True)
    mismatched = []
    for name, data in build_item_files(args.raw).items():
        (args.out / f"{name}.jsonl").write_bytes(data)
        digest = hashlib.sha256(data).hexdigest()
        if digest != FROZEN_SHA256[name]:
            mismatched.append(name)
        print(f"{name}.jsonl: {data.count(b'\n')} items, sha256 {digest} (frozen {FROZEN_SHA256[name]})")
    if mismatched:
        raise SystemExit(f"rebuilt item files differ from the frozen release: {', '.join(mismatched)}")


if __name__ == "__main__":
    main()
