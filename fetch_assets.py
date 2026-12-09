"""Fetch an archived XeSINE-Net dataset or the frozen inference inputs."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
from urllib.request import urlopen
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parent
URL = "https://github.com/Lee-Eee-Eee/XeSINE-Net/releases/download/v0.1.0/"


def validate(path, item):
    if not path.is_file() or path.stat().st_size != item["bytes"]:
        return False
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() == item["sha256"]


def fetch(name, item, source):
    target = ROOT / (item["path"] or f".downloads/{name}")
    target.parent.mkdir(parents=True, exist_ok=True)
    if not validate(target, item):
        if target.exists():
            raise ValueError(f"Unexpected existing file: {target}. Move it before fetching.")
        temp = target.with_suffix(target.suffix + ".part")
        try:
            original = (source / name).open("rb") if source else urlopen(URL + name, timeout=90)
            with original, temp.open("wb") as stream:
                shutil.copyfileobj(original, stream, length=2**20)
            if not validate(temp, item):
                raise ValueError(f"Checksum or size mismatch: {name}")
            temp.replace(target)
        finally:
            temp.unlink(missing_ok=True)
    print(f"Verified {name}", flush=True)
    return target


def extract_training(path):
    cache = Path("research/publication196/cache196")
    rosters = (json.loads((ROOT / cache / f"{split}.json").read_bytes()) for split in ("train", "dev"))
    expected = {(cache / name).as_posix() for roster in rosters for name in roster["files"]}
    with ZipFile(path) as archive:
        members = archive.namelist()
        if len(members) != len(expected) or set(members) != expected:
            raise ValueError("Training archive and frozen rosters disagree.")
        for name in members:
            with archive.open(name) as source, (ROOT / name).open("wb") as target:
                shutil.copyfileobj(source, target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=("inference", "evaluation", "training", "all"))
    parser.add_argument("--local-dir", type=Path, help="Use an offline copy of the release assets.")
    args = parser.parse_args()
    groups = {
        "inference": {"inference"}, "evaluation": {"inference", "evaluation"},
        "training": {"training"}, "all": {"inference", "evaluation", "training"},
    }[args.group]
    manifest = json.loads((ROOT / "assets.json").read_bytes())
    for name, item in manifest.items():
        if item["group"] in groups:
            target = fetch(name, item, args.local_dir)
            if item["group"] == "training":
                extract_training(target)


if __name__ == "__main__":
    main()
