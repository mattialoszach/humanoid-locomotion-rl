"""Build and verify the portable, checksummed G1 CPU playback directory."""

import json
from hashlib import file_digest, sha256
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from .native_policy import DEFAULT_BUNDLE
from .official_policy import DEFAULT_POLICY, POLICY_SHA256, UNITREE_REVISION

DEFAULT_ACCEPTANCE = Path("experiments/g1_m6_acceptance.json")
DEMO_MANIFEST = "bundle.json"
ACTOR_NAME = "policy.onnx"
OFFICIAL_NAME = "unitree-reference.onnx"
REFERENCE_DIR = "reference"
REFERENCE_FILES = ("manifest.json", "scene.mjb", "trace.jsonl", "LICENCE")
SCHEMA = {"schema_version": 1, "unitree_revision": UNITREE_REVISION, "task": "Unitree-G1-Flat"}


def sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def verify_demo_bundle(bundle: Path, expected_sha256: str) -> dict[str, str]:
    contents = (bundle / DEMO_MANIFEST).read_bytes()
    if sha256(contents).hexdigest() != expected_sha256:
        raise ValueError("Playback bundle manifest SHA-256 mismatch.")
    manifest = json.loads(contents)
    files = manifest.get("files_sha256") if isinstance(manifest, dict) else None
    if (not isinstance(files, dict) or set(files) != {ACTOR_NAME, OFFICIAL_NAME,
            *(f"{REFERENCE_DIR}/{name}" for name in REFERENCE_FILES)}
            or files[OFFICIAL_NAME] != POLICY_SHA256
            or any(manifest.get(field) != expected for field, expected in SCHEMA.items())):
        raise ValueError("Unsupported G1 playback bundle contract.")
    for filename, digest in files.items():
        if sha256_file(bundle / filename) != digest:
            raise ValueError(f"Playback bundle checksum mismatch for {filename}.")
    return files


def build_demo_bundle(destination: Path, *, acceptance: Path = DEFAULT_ACCEPTANCE, reference: Path = DEFAULT_BUNDLE,
                      official: Path = DEFAULT_POLICY) -> str:
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"Playback bundle already exists: {destination}.")
    accepted = json.loads(acceptance.read_text())
    reference_manifest = (reference / "manifest.json").read_bytes()
    reference_digest = accepted["scene_manifest"]["sha256"]
    if sha256(reference_manifest).hexdigest() != reference_digest or accepted["unitree_revision"] != UNITREE_REVISION:
        raise ValueError("Reference manifest or revision does not match the accepted policy.")
    reference_hashes = json.loads(reference_manifest)["files_sha256"]
    files = {ACTOR_NAME: accepted["policy"]["sha256"], OFFICIAL_NAME: POLICY_SHA256,
             f"{REFERENCE_DIR}/manifest.json": reference_digest,
             **{f"{REFERENCE_DIR}/{name}": reference_hashes[name] for name in REFERENCE_FILES[1:]}}
    source_paths = {ACTOR_NAME: Path(accepted["policy"]["path"]), OFFICIAL_NAME: official,
                    **{f"{REFERENCE_DIR}/{name}": reference / name for name in REFERENCE_FILES}}
    contents = (json.dumps({**SCHEMA, "files_sha256": files}, indent=2, sort_keys=True) + "\n").encode()
    digest = sha256(contents).hexdigest()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".g1-playback-", dir=destination.parent) as workspace:
        staging = Path(workspace) / "bundle"
        (staging / REFERENCE_DIR).mkdir(parents=True)
        (staging / DEMO_MANIFEST).write_bytes(contents)
        for filename, source in source_paths.items():
            copyfile(source, staging / filename)
        verify_demo_bundle(staging, digest)
        staging.rename(destination)
    return digest
