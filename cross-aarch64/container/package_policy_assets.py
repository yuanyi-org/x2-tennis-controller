#!/usr/bin/env python3
"""Resolve and copy explicit named policy assets for package.sh.

This helper deliberately owns only filesystem containment, the small deployment-sidecar
boundary, and the dependency closure of a version-2 VAE bundle and of a directory-based D5
diffusion bundle. The C++ catalog/loader remains the authority for YAML schema and ONNX
contracts.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys

# The store-selection parse uses the same YAML engine the builder image already relies on
# (see validate-config.py). This is deliberately ONLY path selection: the C++ catalog/loader
# remains the sole authority for sidecar schema and ONNX contracts. Fail closed rather than
# silently selecting a different store than the C++ resolver would.

NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*\Z")
HASH_RE = re.compile(r"[0-9a-fA-F]{64}\Z")
DISPLAY_ID_RE = re.compile(r"[A-Za-z0-9._-]{1,64}\Z")
ROLE_VALUES = {"named", "legacy-standing", "legacy-tracking"}

# A version-2 bundle descriptor names exactly these five files. The C++ loader enforces the
# same set (policy_loader.cc StrictYamlMap on descriptor.files), so the packaging closure and
# the runtime closure cannot drift apart.
VAE_DESCRIPTOR_VERSION = 2
VAE_COHORT_DESCRIPTOR_VERSION = 3
# A version-3 multi-teacher bundle names the shared graphs at the top level and one
# {contract.json, motion.json, parity.json} triple per member. The C++ loader enforces the
# same partition (policy_loader.cc StrictYamlMap), so the two closures cannot drift.
VAE_MEMBER_FILES = ("contract.json", "motion.json", "parity.json")
VAE_DESCRIPTOR_FORMAT = "mjlab-vae-tracking"
VAE_DESCRIPTOR_FAMILY = "vae_tracking"
VAE_BUNDLE_FILES = ("contract.json", "decoder.onnx", "encoder.onnx", "motion.json", "parity.json")

# A D5 diffusion bundle is a DIRECTORY: `<name>/descriptor.json` plus the exact asset bytes and
# the optional guidance-reference tables that descriptor declares. The C++ loader enforces the
# same seven asset keys (diffusion_bundle.cc StrictMap on `assets`), so the packaging closure and
# the runtime closure cannot drift apart. The descriptor is copied unchanged; its `simulation_only`
# field is a closure-format invariant and never authorization for a hardware launch, which the
# controller alone decides from the configuration (`--launch-mode hardware` plus a declared
# measured-state source).
D5_DESCRIPTOR_NAME = "descriptor.json"
D5_FAMILY = "diffusion_tracking"
D5_ASSET_KEYS = ("denoiser_onnx", "encoder_onnx", "decoder_onnx", "stats_json",
                 "motion_json", "vae_contract_json", "vae_descriptor_json")
D5_REFERENCE_FIELDS = ("id", "member_id", "path", "sha256", "motion_path", "motion_sha256")


def fail(message):
    print("package-policy-assets: " + message, file=sys.stderr)
    raise SystemExit(1)


def contained(root, candidate, label):
    try:
        resolved = Path(candidate).resolve(strict=True)
    except OSError as exc:
        fail("cannot resolve %s: %s" % (label, exc))
    if not resolved.is_file():
        fail("%s is not a regular file: %s" % (label, resolved))
    try:
        resolved.relative_to(root)
    except ValueError:
        fail("%s escapes selected policy store: %s" % (label, resolved))
    return resolved


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_yaml(path, label):
    """Parse a bundle document with the same engine the C++ loader uses (libyaml-backed).

    JSON descriptors/contracts/parity fixtures are valid YAML documents, so one parser covers
    all three and cannot silently disagree with yaml-cpp about a quoted or flow-style value.
    """
    try:
        import yaml
    except ImportError:
        fail("pyyaml unavailable; cannot resolve %s safely" % label)
    try:
        return yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        fail("cannot parse %s %s: %s" % (label, path, exc))


def config_store_directory(config):
    """Return the config's declared policy_store.directory, or None when unset.

    Mirrors the C++ ResolvePolicyStoreDirectory contract exactly: policy_store must be a
    mapping (a non-mapping is an error, not a fallback), an absent directory falls through
    to the caller's default, and directory must be a scalar string. Flow-style mappings and
    quoted '#' characters are handled by the YAML parser, so an unsupported or ambiguous
    form cannot silently select a different store than the C++ resolver.
    """
    try:
        import yaml
    except ImportError:
        fail("pyyaml unavailable; cannot resolve policy store safely")
    try:
        document = yaml.safe_load(Path(config).read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        fail("cannot parse config for policy store: %s" % exc)
    if not isinstance(document, dict):
        return None
    if "policy_store" not in document:
        return None
    store = document["policy_store"]
    if not isinstance(store, dict):
        fail("policy_store must be a mapping")
    if "directory" not in store:
        return None
    directory = store["directory"]
    if not isinstance(directory, str) or not directory:
        fail("policy_store.directory must be a non-empty string")
    return directory


def policy_store(config, override, default):
    if override:
        source = Path(override)
    else:
        directory = config_store_directory(config)
        if directory is not None:
            source = Path(directory)
            if not source.is_absolute():
                source = Path(config).resolve().parent / source
        else:
            source = Path(default)
    try:
        resolved = source.resolve(strict=True)
    except OSError as exc:
        fail("cannot resolve policy store: %s" % exc)
    if not resolved.is_dir():
        fail("policy store is not a directory: %s" % resolved)
    return resolved


def sidecar_adapter(sidecar):
    if sidecar is None:
        return "tracking"
    # The C++ loader is authoritative for full sidecar schema; this reads only the adapter kind
    # to enforce the hardware vendor-exclusion gate. Use the same YAML engine so flow-style and
    # quoted values cannot be misread into bypassing the simulation-only rejection.
    try:
        import yaml
    except ImportError:
        fail("pyyaml unavailable; cannot resolve sidecar adapter safely")
    try:
        document = yaml.safe_load(sidecar.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        fail("cannot parse sidecar %s: %s" % (sidecar, exc))
    if document is None:
        return ""
    if not isinstance(document, dict):
        fail("sidecar must be a mapping: %s" % sidecar)
    adapter = document.get("adapter")
    if adapter is None:
        return ""
    if not isinstance(adapter, str):
        fail("sidecar adapter must be a string: %s" % sidecar)
    return adapter.strip()


def vae_descriptor(store, name):
    """Return (path, document) when `<name>.yaml` is a version-2 VAE descriptor, else None.

    The classification mirrors the C++ catalog exactly (IsVaeDescriptor: version 2, format
    'mjlab-vae-tracking', family 'vae_tracking'), so this helper never selects a policy family
    that the resolver would resolve differently. A `.yaml` that is not a v2 VAE descriptor is
    left to the legacy single-ONNX sidecar path.
    """
    candidate = store / (name + ".yaml")
    if not candidate.exists():
        return None
    document = load_yaml(candidate, "descriptor")
    if not isinstance(document, dict):
        return None
    version = document.get("version")
    if not isinstance(version, int) or isinstance(version, bool):
        return None
    if (version not in (VAE_DESCRIPTOR_VERSION, VAE_COHORT_DESCRIPTOR_VERSION)
            or document.get("format") != VAE_DESCRIPTOR_FORMAT
            or document.get("family") != VAE_DESCRIPTOR_FAMILY):
        return None
    return candidate, document


def d5_declared_path(entry, where, name, allowed=("path", "sha256")):
    """Validate one declared `path`/`sha256` pair and return (declared_path, declared_sha256).

    Mirrors only the closure rules the C++ loader enforces on a declared asset: a non-empty
    relative path with no `..` component and a 64-hex digest. The descriptor schema itself stays
    the C++ loader's authority; this reads only what the copy must respect. `allowed` names the
    fields the caller already accepted for this entry, so one reader serves the fixed asset map
    and the guidance-reference list.
    """
    if not isinstance(entry, dict):
        fail("%s must be a mapping: %s" % (where, name))
    extra = sorted(set(entry) - set(allowed))
    if extra:
        fail("%s has unsupported field(s) %s: %s" % (where, ", ".join(extra), name))
    relative = entry.get("path")
    declared = entry.get("sha256")
    if not isinstance(relative, str) or not relative:
        fail("%s.path must be a non-empty string: %s" % (where, name))
    if not isinstance(declared, str) or not HASH_RE.fullmatch(declared):
        fail("%s.sha256 must be 64 hexadecimal characters: %s" % (where, name))
    relative_path = Path(relative)
    if relative_path.is_absolute():
        fail("%s.path must be relative to the bundle directory: %s" % (where, name))
    if any(part == ".." for part in relative_path.parts):
        fail("%s.path escapes the bundle directory: %s" % (where, relative))
    return relative, declared.lower()


def d5_relative_path(name, declared):
    """Destination-store path of a declared bundle asset.

    The C++ loader resolves every asset against the BUNDLE directory `<store>/<name>`, so the
    packaged path is the selected directory name plus the descriptor's own bundle-relative path,
    unchanged. `descriptor.json` therefore lands at `<dest>/<name>/descriptor.json`.
    """
    return (Path(name) / declared).as_posix()


def diffusion_descriptor(store, name):
    """Return (path, document) when `<name>/descriptor.json` is a D5 bundle, else None.

    The classification mirrors the C++ catalog exactly (IsDiffusionBundleDirectory: a directory
    whose descriptor.json declares family 'diffusion_tracking'), so this helper never selects a
    policy family that the resolver would resolve differently. A directory that is not a D5 bundle
    falls through to the legacy single-ONNX and VAE-descriptor paths.
    """
    directory = store / name
    try:
        if not directory.is_dir():
            return None
    except OSError:
        return None
    candidate = directory / D5_DESCRIPTOR_NAME
    if not candidate.exists():
        return None
    document = load_yaml(candidate, "diffusion descriptor")
    if not isinstance(document, dict) or document.get("family") != D5_FAMILY:
        return None
    return candidate, document


def diffusion_bundle_details(store, name, descriptor_candidate, document):
    """Validate one D5 directory bundle and return its complete packaging closure.

    The closure is the descriptor plus the seven declared asset bytes plus every optional
    guidance-reference table, because the C++ loader rejects a descriptor that omits, renames or
    escapes any of them. Every declared hash is checked against the source bytes here so a
    truncated or substituted source cannot reach a release marked as packaged.
    """
    directory = store / name
    descriptor = contained(store, descriptor_candidate, "selected diffusion descriptor")
    bundle_root = directory.resolve(strict=True)

    assets = document.get("assets")
    if not isinstance(assets, dict):
        fail("diffusion descriptor.assets must be a mapping: %s" % name)
    unsupported = sorted(set(assets) - set(D5_ASSET_KEYS))
    if unsupported:
        fail("diffusion descriptor names unsupported asset(s) %s: %s" % (", ".join(unsupported), name))
    missing = [key for key in D5_ASSET_KEYS if key not in assets]
    if missing:
        fail("incomplete diffusion closure, descriptor is missing %s: %s" % (", ".join(missing), name))

    # One claimed-source set shared by assets and references: the C++ loader rejects two
    # declarations that resolve to the same canonical file, so the closure is copied once only.
    claimed = set()
    entries = []
    for key in D5_ASSET_KEYS:
        relative, declared_sha = d5_declared_path(assets[key], "assets.%s" % key, name)
        source = contained(bundle_root, directory / relative, "diffusion asset %s" % key)
        if source == descriptor:
            fail("diffusion asset %s aliases the bundle descriptor: %s" % (key, name))
        if str(source) in claimed:
            fail("diffusion descriptor declares the same source twice: %s" % name)
        claimed.add(str(source))
        if sha256_file(source) != declared_sha:
            fail("diffusion asset %s bytes do not match the declared hash: %s" % (key, name))
        entries.append({"key": key, "relative_path": d5_relative_path(name, relative),
                        "sha256": declared_sha, "source": str(source)})

    references = document.get("guidance_references")
    if references is None:
        references = []
    if not isinstance(references, list):
        fail("diffusion descriptor.guidance_references must be an array: %s" % name)
    reference_entries = []
    seen_ids = set()
    seen_paths = set()
    for index, entry in enumerate(references):
        where = "guidance_references[%d]" % index
        if not isinstance(entry, dict):
            fail("%s must be a mapping: %s" % (where, name))
        extra = sorted(set(entry) - set(D5_REFERENCE_FIELDS))
        if extra:
            fail("%s has unsupported field(s) %s: %s" % (where, ", ".join(extra), name))
        display_id = entry.get("id")
        member_id = entry.get("member_id")
        if not isinstance(display_id, str) or not DISPLAY_ID_RE.fullmatch(display_id) \
                or display_id in (".", ".."):
            fail("%s.id must be a plain file-name id ([A-Za-z0-9._-], not '.' or '..'): %s"
                 % (where, name))
        if not isinstance(member_id, str) or not member_id:
            fail("%s.member_id must be a non-empty string: %s" % (where, name))
        if display_id in seen_ids:
            fail("%s.id duplicates '%s': %s" % (where, display_id, name))
        seen_ids.add(display_id)
        relative, declared_sha = d5_declared_path(entry, where, name, D5_REFERENCE_FIELDS)
        if relative in seen_paths:
            fail("%s.path duplicates '%s': %s" % (where, relative, name))
        seen_paths.add(relative)
        source = contained(bundle_root, directory / relative, "guidance reference %s" % display_id)
        if source == descriptor:
            fail("guidance reference %s aliases the bundle descriptor: %s" % (display_id, name))
        if str(source) in claimed:
            fail("diffusion descriptor declares the same source twice: %s" % name)
        claimed.add(str(source))
        if sha256_file(source) != declared_sha:
            fail("guidance reference %s bytes do not match the declared hash: %s" % (display_id, name))
        record = {"id": display_id, "member_id": member_id,
                  "relative_path": d5_relative_path(name, relative),
                  "sha256": declared_sha, "source": str(source)}
        # Optional per-reference motion asset. The C++ loader accepts `motion_path`/
        # `motion_sha256` on a guidance reference (diffusion_bundle.cc strict map) and uses the
        # motion for the simulated lane, so the release closure must carry it too. Both fields
        # are declared together or not at all; the same containment, alias and hash rules apply.
        if entry.get("motion_path") is not None or entry.get("motion_sha256") is not None:
            if entry.get("motion_path") is None or entry.get("motion_sha256") is None:
                fail("%s must declare motion_path and motion_sha256 together: %s" % (where, name))
            motion_relative, motion_sha = d5_declared_path(
                {"path": entry["motion_path"], "sha256": entry["motion_sha256"]},
                where + ".motion", name)
            motion_source = contained(bundle_root, directory / motion_relative,
                                      "member motion %s" % display_id)
            if motion_source == descriptor:
                fail("guidance reference %s motion aliases the bundle descriptor: %s"
                     % (display_id, name))
            if str(motion_source) in claimed:
                fail("diffusion descriptor declares the same source twice: %s" % name)
            claimed.add(str(motion_source))
            if sha256_file(motion_source) != motion_sha:
                fail("guidance reference %s motion bytes do not match the declared hash: %s"
                     % (display_id, name))
            record["motion_relative_path"] = d5_relative_path(name, motion_relative)
            record["motion_sha256"] = motion_sha
            record["motion_source"] = str(motion_source)
        reference_entries.append(record)

    return {
        "name": name,
        "family": D5_FAMILY,
        "artifact": d5_relative_path(name, D5_DESCRIPTOR_NAME),
        "model": str(descriptor),
        "descriptor_sha256": sha256_file(descriptor),
        "sidecar": "",
        "adapter": D5_FAMILY,
        "bundle": {"assets": entries, "references": reference_entries},
    }


def vae_bundle_details(store, name, descriptor_candidate, document):
    """Validate one v2 bundle descriptor and return its complete packaging closure.

    The closure is the descriptor plus the five declared component files, because the C++
    loader rejects a descriptor that omits, renames, or escapes any of them. Every declared
    hash is checked against the source bytes here so a truncated or substituted source cannot
    reach a release marked as packaged.
    """
    descriptor = contained(store, descriptor_candidate, "selected VAE descriptor")
    if document.get("policy_id") != name:
        fail("VAE descriptor policy_id does not match the selected name: %s" % name)
    identities = {}
    for field in ("model_id", "contract_id"):
        value = document.get(field)
        if not isinstance(value, str) or not HASH_RE.fullmatch(value):
            fail("VAE descriptor %s must be 64 hexadecimal characters: %s" % (field, name))
        identities[field] = value.lower()
    version = document.get("version")
    is_cohort = version == VAE_COHORT_DESCRIPTOR_VERSION
    files = document.get("files")
    if not isinstance(files, dict):
        fail("VAE descriptor.files must be a mapping: %s" % name)
    expected_files = ("decoder.onnx", "encoder.onnx") if is_cohort else VAE_BUNDLE_FILES
    unsupported = sorted(set(files) - set(expected_files))
    if unsupported:
        fail("VAE descriptor names unsupported bundle file(s) %s: %s" % (", ".join(unsupported), name))
    missing = [key for key in expected_files if key not in files]
    if missing:
        fail("incomplete VAE bundle, descriptor is missing %s: %s" % (", ".join(missing), name))

    entries = []
    targets = set()
    # Path checks run before any file is resolved or hashed so a colliding or escaping
    # declaration reports its own defect instead of a confusing hash mismatch.
    for key in expected_files:
        entry = files[key]
        if not isinstance(entry, dict):
            fail("VAE descriptor.files.%s must be a mapping: %s" % (key, name))
        extra = sorted(set(entry) - {"path", "sha256"})
        if extra:
            fail("VAE descriptor.files.%s has unsupported field(s) %s: %s" % (key, ", ".join(extra), name))
        relative = entry.get("path")
        declared = entry.get("sha256")
        if not isinstance(relative, str) or not relative:
            fail("VAE descriptor.files.%s.path must be a non-empty string: %s" % (key, name))
        if not isinstance(declared, str) or not HASH_RE.fullmatch(declared):
            fail("VAE descriptor.files.%s.sha256 must be 64 hexadecimal characters: %s" % (key, name))
        relative_path = Path(relative)
        if relative_path.is_absolute():
            fail("VAE descriptor.files.%s.path must be relative to the policy store: %s" % (key, name))
        if any(part == ".." for part in relative_path.parts):
            fail("VAE descriptor.files.%s.path escapes the policy store: %s" % (key, relative))
        # A component graph must never land at the policy-store top level: the C++ catalog
        # lists every top-level .onnx as a runnable policy candidate, so encoder.onnx beside
        # the descriptor would advertise a component graph as an ordinary tracking policy.
        if len(relative_path.parts) < 2:
            fail("VAE descriptor.files.%s.path must live in a subdirectory of the policy store: %s" % (key, relative))
        if relative in targets:
            fail("VAE bundle declares the same destination twice: %s" % relative)
        targets.add(relative)
        entries.append({"key": key, "relative_path": relative, "declared_sha256": declared.lower()})

    for entry in entries:
        source = contained(store, store / entry["relative_path"], "VAE %s" % entry["key"])
        if sha256_file(source) != entry["declared_sha256"]:
            fail("VAE %s bytes do not match the hash declared in the descriptor: %s" % (entry["key"], name))
        entry["source"] = str(source)
        entry["sha256"] = entry.pop("declared_sha256")

    # Cohort members: one {contract, motion, parity} triple per teacher, each validated with
    # the same containment/hash rules as the shared graphs. A v2 bundle has no members block
    # and is validated by the single triple below.
    member_entries = []
    members = document.get("members") if is_cohort else None
    if is_cohort:
        if not isinstance(members, list) or not members:
            fail("VAE descriptor v3 requires a non-empty members list: %s" % name)
        if len(members) > 256:
            fail("VAE descriptor v3 admits at most 256 members: %s" % name)
        seen_teachers = set()
        for index, member in enumerate(members):
            if not isinstance(member, dict):
                fail("VAE descriptor.members[%d] must be a mapping: %s" % (index, name))
            if sorted(set(member) - {"teacher_id", "contract_id", "files"}) != []:
                extra = sorted(set(member) - {"teacher_id", "contract_id", "files"})
                fail("VAE descriptor.members[%d] has unsupported field(s) %s: %s"
                     % (index, ", ".join(extra), name))
            teacher_id = member.get("teacher_id")
            if not isinstance(teacher_id, str) or not teacher_id or teacher_id in seen_teachers:
                fail("VAE descriptor.members[%d].teacher_id must be a unique non-empty string: %s"
                     % (index, name))
            seen_teachers.add(teacher_id)
            member_contract_id = member.get("contract_id")
            if not isinstance(member_contract_id, str) or not HASH_RE.fullmatch(member_contract_id):
                fail("VAE descriptor.members[%d].contract_id must be 64 hexadecimal characters: %s"
                     % (index, name))
            member_files = member.get("files")
            if not isinstance(member_files, dict):
                fail("VAE descriptor.members[%d].files must be a mapping: %s" % (index, name))
            missing = [key for key in VAE_MEMBER_FILES if key not in member_files]
            unsupported = sorted(set(member_files) - set(VAE_MEMBER_FILES))
            if missing or unsupported:
                fail("VAE descriptor.members[%d].files must name exactly %s: %s"
                     % (index, ", ".join(VAE_MEMBER_FILES), name))
            member_targets = set()
            for key in VAE_MEMBER_FILES:
                entry = member_files[key]
                if not isinstance(entry, dict):
                    fail("VAE descriptor.members[%d].files.%s must be a mapping: %s" % (index, key, name))
                extra = sorted(set(entry) - {"path", "sha256"})
                if extra:
                    fail("VAE descriptor.members[%d].files.%s has unsupported field(s) %s: %s"
                         % (index, key, ", ".join(extra), name))
                relative = entry.get("path")
                declared = entry.get("sha256")
                if not isinstance(relative, str) or not relative:
                    fail("VAE descriptor.members[%d].files.%s.path must be non-empty: %s" % (index, key, name))
                if not isinstance(declared, str) or not HASH_RE.fullmatch(declared):
                    fail("VAE descriptor.members[%d].files.%s.sha256 must be 64 hex characters: %s"
                         % (index, key, name))
                relative_path = Path(relative)
                if relative_path.is_absolute() or any(part == ".." for part in relative_path.parts):
                    fail("VAE descriptor.members[%d].files.%s.path must stay inside the store: %s"
                         % (index, key, name))
                if len(relative_path.parts) < 2:
                    fail("VAE descriptor.members[%d].files.%s.path must live in a subdirectory: %s"
                         % (index, key, name))
                if relative in targets or relative in member_targets:
                    fail("VAE bundle declares the same destination twice: %s" % relative)
                member_targets.add(relative)
                source = contained(store, store / relative_path, "VAE member %s %s" % (teacher_id, key))
                if sha256_file(source) != declared.lower():
                    fail("VAE member %s %s bytes do not match the declared hash: %s" % (teacher_id, key, name))
                member_entries.append({"teacher_id": teacher_id, "key": key,
                                       "relative_path": relative, "sha256": declared.lower(),
                                       "source": str(source)})
            # Per-member identity: the member contract must name the shared student and the
            # member's own contract_id; the member parity fixture must match the same pair.
            member_contract = load_yaml(
                [item for item in member_entries if item["teacher_id"] == teacher_id and item["key"] == "contract.json"][0]["source"],
                "VAE member contract")
            if not isinstance(member_contract, dict) or member_contract.get("model_id") != identities["model_id"] \
                    or member_contract.get("contract_id") != member_contract_id:
                fail("VAE member %s contract.json identifies a different student/contract: %s" % (teacher_id, name))
            member_parity = load_yaml(
                [item for item in member_entries if item["teacher_id"] == teacher_id and item["key"] == "parity.json"][0]["source"],
                "VAE member parity fixture")
            member_fixture = member_parity.get("fixture") if isinstance(member_parity, dict) else None
            if not isinstance(member_fixture, dict) or member_fixture.get("model_id") != identities["model_id"] \
                    or member_fixture.get("contract_id") != member_contract_id:
                fail("VAE member %s parity fixture identifies a different student/contract: %s" % (teacher_id, name))

    # Altered or mixed bundles (v2): the descriptor, the contract and the parity fixture must
    # all identify one model/contract, or the runtime would load a contract that does not
    # describe the shipped graphs.
    if not is_cohort:
        contract = load_yaml([item for item in entries if item["key"] == "contract.json"][0]["source"],
                             "VAE contract")
        if not isinstance(contract, dict) or contract.get("model_id") != identities["model_id"] \
                or contract.get("contract_id") != identities["contract_id"]:
            fail("VAE descriptor and contract.json identify different models/contracts: %s" % name)
        parity = load_yaml([item for item in entries if item["key"] == "parity.json"][0]["source"],
                           "VAE parity fixture")
        fixture = parity.get("fixture") if isinstance(parity, dict) else None
        if not isinstance(fixture, dict) or fixture.get("model_id") != identities["model_id"] \
                or fixture.get("contract_id") != identities["contract_id"]:
            fail("VAE descriptor and parity.json fixture identify different models/contracts: %s" % name)

    bundle = {"policy_id": name, "model_id": identities["model_id"],
              "contract_id": identities["contract_id"], "files": entries}
    if is_cohort:
        bundle["members"] = member_entries
    return {
        "name": name,
        "family": "vae_tracking",
        "artifact": name + ".yaml",
        "model": str(descriptor),
        "descriptor_sha256": sha256_file(descriptor),
        "sidecar": "",
        "adapter": "vae_tracking",
        "bundle": bundle,
    }


def inspect(store, name, hardware):
    if not NAME_RE.fullmatch(name) or name.endswith(".onnx"):
        fail("invalid policy name: %s" % name)
    diffusion = diffusion_descriptor(store, name)
    if diffusion is not None:
        descriptor_path, document = diffusion
        for candidate in (store / (name + ".onnx"), store / (name + ".yaml")):
            if candidate.exists():
                fail("duplicate policy identity: a .onnx or .yaml candidate claims the same name "
                     "as diffusion bundle '%s'" % name)
        return diffusion_bundle_details(store, name, descriptor_path, document)
    vae = vae_descriptor(store, name)
    if vae is not None:
        descriptor_path, document = vae
        if (store / (name + ".onnx")).exists():
            fail("duplicate policy identity: VAE descriptor and PPO ONNX both claim '%s'" % name)
        return vae_bundle_details(store, name, descriptor_path, document)
    model = contained(store, store / (name + ".onnx"), "selected model")
    sidecar_candidate = store / (name + ".yaml")
    sidecar = contained(store, sidecar_candidate, "selected sidecar") if sidecar_candidate.exists() else None
    adapter = sidecar_adapter(sidecar)
    if adapter == "vendor_tracking" and hardware:
        fail("vendor/simulation-only policy cannot be included in a hardware bundle: %s" % name)
    if adapter and adapter not in ("tracking", "vendor_tracking"):
        fail("unsupported sidecar adapter for %s: %s" % (name, adapter))
    return {"name": name, "family": adapter or "tracking", "artifact": name + ".onnx",
            "model": str(model), "descriptor_sha256": "",
            "sidecar": str(sidecar) if sidecar else "", "adapter": adapter or "tracking"}


def copy_assets(details, destination):
    """Copy the selected policy so the C++ resolver finds it under the same name.

    The descriptor stem is preserved rather than a canonical target basename: an in-store
    symlink resolves details["model"] to its canonical target, while the C++ resolver selects
    by the requested stem, so the bundle must carry <name>.onnx / <name>.yaml (or the whole
    <name>/ bundle closure for a v2 descriptor) or the shipped model would be undiscoverable.
    """
    destination.mkdir(parents=True, exist_ok=True)
    if details["family"] == D5_FAMILY:
        # Only the declared closure is copied: the descriptor plus its seven assets plus every
        # guidance-reference table. The C++ loader reads exactly these bytes and rejects any
        # declared asset that is absent, altered or escaping, so a whole-directory copy would ship
        # files that no contract verified.
        copies = [(Path(details["model"]), details["artifact"])]
        copies += [(Path(entry["source"]), entry["relative_path"])
                   for entry in details["bundle"]["assets"]]
        copies += [(Path(entry["source"]), entry["relative_path"])
                   for entry in details["bundle"]["references"]]
        # A reference may also declare a motion asset; it is part of the same closure.
        copies += [(Path(entry["motion_source"]), entry["motion_relative_path"])
                   for entry in details["bundle"]["references"] if entry.get("motion_source")]
    elif details["family"] == "vae_tracking":
        copies = [(Path(details["model"]), details["artifact"])]
        copies += [(Path(entry["source"]), entry["relative_path"]) for entry in details["bundle"]["files"]]
        copies += [(Path(entry["source"]), entry["relative_path"])
                   for entry in details["bundle"].get("members", [])]
    else:
        copies = [(Path(details["model"]), details["name"] + ".onnx")]
        if details["sidecar"]:
            copies.append((Path(details["sidecar"]), details["name"] + ".yaml"))
    claimed = set()
    for source, relative in copies:
        relative_path = Path(relative)
        if relative in claimed:
            fail("destination collision inside the selected bundle: %s" % relative)
        claimed.add(relative)
        if relative_path.is_absolute() or any(part == ".." for part in relative_path.parts):
            fail("refusing to copy outside the destination: %s" % relative)
        target = destination / relative_path
        if target.exists() or target.is_symlink():
            fail("destination collision for %s" % (relative_path.as_posix(),))
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="command", required=True)
    resolve = sub.add_parser("resolve-store")
    resolve.add_argument("--config", required=True)
    resolve.add_argument("--default", required=True)
    resolve.add_argument("--override", default="")
    inspect_cmd = sub.add_parser("inspect")
    inspect_cmd.add_argument("--store", required=True)
    inspect_cmd.add_argument("--name", required=True)
    inspect_cmd.add_argument("--hardware", action="store_true")
    copy = sub.add_parser("copy")
    copy.add_argument("--store", required=True)
    copy.add_argument("--name", required=True)
    copy.add_argument("--dest", required=True)
    copy.add_argument("--hardware", action="store_true")
    args = ap.parse_args()

    if args.command == "resolve-store":
        print(policy_store(args.config, args.override, args.default))
        return 0
    store = Path(args.store).resolve(strict=True)
    details = inspect(store, args.name, args.hardware)
    if args.command == "inspect":
        print(json.dumps(details, sort_keys=True))
        return 0
    copy_assets(details, Path(args.dest))
    print(json.dumps(details, sort_keys=True))
    return 0


if __name__ == "__main__":
    main()
