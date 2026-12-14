"""Check anonymous access and exact hashes for the model and both datasets."""

import json
import tempfile
from pathlib import Path

from public_assets import manifest, snapshot
from reproduce import SPEC, verify


def main():
    import os

    release = manifest()
    finetune = release["finetune"]
    extra = release["extra"]
    bindings = {
        "checkpoint": ("model", "adapter_revision", ("adapter_config.json", "adapter_model.safetensors")),
        "dataset": ("dataset", "dataset_revision", ("train.jsonl",)),
        "eval_data": ("dataset", "eval_revision", tuple(name for name in SPEC["files"] if name.startswith("phase2/"))),
    }
    with tempfile.TemporaryDirectory(prefix="inkling-public-audit-") as cache:
        for name in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HF_TOKEN_PATH", "HF_HUB_CACHE",
                     "HUGGINGFACE_HUB_CACHE", "HF_OFFLINE", "HF_HUB_OFFLINE"):
            os.environ.pop(name, None)
        os.environ.update(HF_HOME=cache, HF_HUB_DISABLE_IMPLICIT_TOKEN="1", HF_HUB_DISABLE_TELEMETRY="1")
        for field, (repo_type, revision_field, files) in bindings.items():
            revision = extra[revision_field]
            asset = snapshot(finetune[field], revision, (*files, "README.md"), repo_type)
            for name in files:
                verify(asset / name, SPEC["files"][name])
            card = Path(asset / "README.md").read_text()
            if "White Circle Halo Competition" not in card:
                raise ValueError(f"Missing competition reference in {field} card")
            print(json.dumps({"asset": field, "revision": revision, "files_verified": len(files)}))


if __name__ == "__main__":
    main()
