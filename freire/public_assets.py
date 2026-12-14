"""Resolve local inputs or an immutable public dataset without saved Hub credentials."""
import os
import re
from pathlib import Path
from urllib.parse import urlparse
import yaml


def anonymous_hub():
    os.environ.update(HF_HUB_DISABLE_IMPLICIT_TOKEN="1", HF_HUB_DISABLE_TELEMETRY="1")


def manifest():
    return yaml.safe_load((Path(__file__).resolve().parents[1] / "competition/submission.yaml").read_text())


def snapshot(repo, revision, names, repo_type):
    from huggingface_hub import snapshot_download  # noqa: PLC0415

    if not repo:
        raise ValueError(f"Record the public {repo_type} repository and immutable revision in the manifest")
    address = urlparse(repo)
    if address.scheme:
        path = address.path.strip("/")
        prefix = "datasets/" if repo_type == "dataset" else ""
        if address.scheme != "https" or address.netloc != "huggingface.co" or not path.startswith(prefix):
            raise ValueError(f"Expected an HTTPS Hugging Face {repo_type} link")
        path = path.removeprefix(prefix)
        tree = re.fullmatch(r"(.+?)/tree/([0-9a-f]{40})", path)
        if tree:
            path, url_revision = tree.groups()
            if revision and revision != url_revision:
                raise ValueError(f"Manifest revision disagrees with the {repo_type} URL")
            revision = url_revision
        repo = path
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repo):
        raise ValueError(f"Expected a Hugging Face {repo_type} in namespace/name form")
    if not re.fullmatch("[0-9a-f]{40}", str(revision or "")):
        raise ValueError(f"Record the immutable {repo_type} revision in the manifest")
    return Path(snapshot_download(
        repo_id=repo, repo_type=repo_type, revision=revision, allow_patterns=list(names), token=False,
    ))


def inputs(directory, names):
    anonymous_hub()
    if directory.is_dir():
        return directory.resolve()
    if str(directory) != "../assets":
        raise FileNotFoundError(directory)
    spec = manifest()
    if all(name.startswith("phase2/") for name in names):
        return snapshot(spec["finetune"]["eval_data"], spec["extra"].get("eval_revision", ""), names, "dataset")
    if set(names) != {"train.jsonl"}:
        raise ValueError("The artifact audit requires a local directory containing all frozen inputs")
    return snapshot(spec["finetune"]["dataset"], spec["extra"].get("dataset_revision", ""), names, "dataset")


def adapter_path(value, names):
    anonymous_hub()
    if value == "original":
        return value
    if value == "release":
        spec = manifest()
        return snapshot(spec["finetune"]["checkpoint"], spec["extra"].get("adapter_revision", ""), names, "model")
    directory = Path(value)
    if not directory.is_dir():
        raise FileNotFoundError(directory)
    return directory.resolve()
