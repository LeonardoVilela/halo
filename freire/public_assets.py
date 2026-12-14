"""Resolve local inputs or an immutable public dataset without saved Hub credentials."""
import os
import re
from pathlib import Path
from urllib.parse import urlparse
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
    if not repo:
        raise ValueError("Draft requires adjacent assets until a public dataset is recorded")
    address = urlparse(repo)
    if address.scheme:
        path = address.path.strip("/")
        if address.scheme != "https" or address.netloc != "huggingface.co" or not path.startswith("datasets/"):
            raise ValueError("Expected an HTTPS Hugging Face dataset link")
        path = path.removeprefix("datasets/")
        tree = re.fullmatch(r"(.+?)/tree/([0-9a-f]{40})", path)
        if tree:
            path, url_revision = tree.groups()
            if revision and revision != url_revision:
                raise ValueError("Manifest revision disagrees with the dataset URL")
            revision = url_revision
        repo = path
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repo):
        raise ValueError("Expected a Hugging Face dataset in namespace/name form")
    if not re.fullmatch("[0-9a-f]{40}", str(revision or "")):
        raise ValueError("Draft requires adjacent assets until a public dataset and immutable revision are recorded")
    from huggingface_hub import snapshot_download  # noqa: PLC0415
    return Path(
        snapshot_download(
            repo_id=repo, repo_type="dataset", revision=revision, allow_patterns=list(names), token=False
        )
    )
