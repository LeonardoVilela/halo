"""Resolve local inputs or an immutable public dataset without saved Hub credentials."""

import os
import re
from pathlib import Path

import yaml


def inputs(directory, names):
    os.environ.update(HF_HUB_DISABLE_IMPLICIT_TOKEN="1", HF_HUB_DISABLE_TELEMETRY="1")
    if directory.is_dir():
        return directory.resolve()
    if str(directory) != "../assets":
        raise FileNotFoundError(directory)
    manifest = yaml.safe_load((Path(__file__).resolve().parents[1] / "competition/submission.yaml").read_text())
    repo = manifest["finetune"]["dataset"]
    revision = manifest["extra"].get("dataset_revision", "")
    if not repo or not re.fullmatch("[0-9a-f]{40}", revision):
        raise ValueError("Draft requires adjacent assets until a public dataset and immutable revision are recorded")
    from huggingface_hub import snapshot_download  # noqa: PLC0415

    return Path(
        snapshot_download(
            repo_id=repo, repo_type="dataset", revision=revision, allow_patterns=list(names), token=False
        )
    )
