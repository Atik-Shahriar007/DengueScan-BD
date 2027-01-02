"""Deterministic, non-destructive dataset versioning builder (detection_v1 -> detection_v1_1)."""

from __future__ import annotations

import json
import shutil
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from denguescan.data.hashing import sha256_file
from denguescan.data.parsers import DEFAULT_IMAGE_EXTENSIONS

SPLITS: tuple[str, ...] = ("train", "val", "test")
VALID_STATUSES: frozenset[str] = frozenset({"confirmed", "rejected", "needs_review"})


def load_audit_decisions(audit_yaml_path: Path | str) -> dict[str, Any]:
    """Load and validate a structured Stage A dataset audit decisions YAML file."""
    path = Path(audit_yaml_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Audit decisions YAML not found: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("decisions"), list):
        raise ValueError(f"Invalid audit decisions format in {path}")

    for idx, dec in enumerate(data["decisions"]):
        status = dec.get("reviewer_status")
        if status not in VALID_STATUSES:
            raise ValueError(
                f"Decision #{idx} ({dec.get('image_filename')}) has invalid "
                f"reviewer_status='{status}'; expected one of {sorted(VALID_STATUSES)}."
            )
        if dec.get("split") == "test" and status == "confirmed":
            raise ValueError(
                f"Confirmed modification on 'test' split is forbidden by experimental rules: "
                f"{dec.get('image_filename')}"
            )
    return data


def _count_split_classes(dataset_dir: Path) -> tuple[dict[str, int], dict[str, dict[str, int]]]:
    images_by_split: dict[str, int] = {}
    boxes_by_split_cls: dict[str, dict[str, int]] = {}
    for sp in SPLITS:
        img_dir = dataset_dir / "images" / sp
        lbl_dir = dataset_dir / "labels" / sp
        images_by_split[sp] = (
            sum(
                1
                for p in img_dir.iterdir()
                if p.is_file() and p.suffix.lower() in DEFAULT_IMAGE_EXTENSIONS
            )
            if img_dir.is_dir()
            else 0
        )
        cls_cnt: Counter[str] = Counter()
        if lbl_dir.is_dir():
            for lp in lbl_dir.glob("*.txt"):
                for ln in lp.read_text(encoding="utf-8").splitlines():
                    parts = ln.strip().split()
                    if len(parts) == 5:
                        cls_cnt[parts[0]] += 1
        boxes_by_split_cls[sp] = dict(sorted(cls_cnt.items(), key=lambda kv: int(kv[0])))
    return images_by_split, boxes_by_split_cls


def build_versioned_dataset(
    *,
    base_dataset_dir: Path | str,
    target_dataset_dir: Path | str,
    audit_yaml_path: Path | str,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Create a new versioned YOLO dataset by applying ONLY 'confirmed' audit decisions.

    Preserves base_dataset_dir completely untouched, never modifies the 'test' split,
    and writes a deterministic changelog.json inside target_dataset_dir.
    """
    base_dir = Path(base_dataset_dir).resolve()
    target_dir = Path(target_dataset_dir).resolve()
    if base_dir == target_dir:
        raise ValueError("target_dataset_dir must differ from base_dataset_dir.")
    if not base_dir.is_dir():
        raise FileNotFoundError(f"Base dataset directory not found: {base_dir}")

    audit = load_audit_decisions(audit_yaml_path)
    base_yaml_path = base_dir / "data.yaml"
    if not base_yaml_path.is_file():
        raise FileNotFoundError(f"Missing base data.yaml: {base_yaml_path}")
    base_yaml = yaml.safe_load(base_yaml_path.read_text(encoding="utf-8"))

    # Group confirmed actions by (split, image_filename)
    confirmed_exclusions: dict[tuple[str, str], dict[str, Any]] = {}
    confirmed_relabels: dict[tuple[str, str], list[dict[str, Any]]] = {}
    status_counts: Counter[str] = Counter()

    for dec in audit["decisions"]:
        status = dec["reviewer_status"]
        status_counts[status] += 1
        if status != "confirmed":
            continue
        key = (str(dec["split"]), str(dec["image_filename"]))
        action = dec.get("action") or {}
        action_type = action.get("type")
        if action_type == "exclude_image":
            confirmed_exclusions[key] = dec
        elif action_type == "relabel_line":
            confirmed_relabels.setdefault(key, []).append(dec)
        else:
            raise ValueError(f"Unsupported confirmed action type '{action_type}' for {key}.")

    if target_dir.exists():
        if not overwrite:
            raise FileExistsError(
                f"Target dataset directory already exists: {target_dir}. "
                "Pass overwrite=True to rebuild deterministically."
            )
        shutil.rmtree(target_dir)

    changelog_entries: list[dict[str, Any]] = []
    for sp in SPLITS:
        src_img_dir = base_dir / "images" / sp
        src_lbl_dir = base_dir / "labels" / sp
        dst_img_dir = target_dir / "images" / sp
        dst_lbl_dir = target_dir / "labels" / sp
        dst_img_dir.mkdir(parents=True, exist_ok=True)
        dst_lbl_dir.mkdir(parents=True, exist_ok=True)

        for img_path in sorted(src_img_dir.iterdir()):
            if not img_path.is_file() or img_path.suffix.lower() not in DEFAULT_IMAGE_EXTENSIONS:
                continue
            key = (sp, img_path.name)
            lbl_path = src_lbl_dir / f"{img_path.stem}.txt"

            if key in confirmed_exclusions:
                dec = confirmed_exclusions[key]
                changelog_entries.append(
                    {
                        "action": "exclude_image",
                        "split": sp,
                        "image_filename": img_path.name,
                        "sha256": sha256_file(img_path),
                        "reason": dec["action"].get("reason"),
                        "evidence": dec.get("evidence"),
                    }
                )
                continue

            shutil.copy2(img_path, dst_img_dir / img_path.name)
            if not lbl_path.is_file():
                continue

            if key in confirmed_relabels:
                lines = lbl_path.read_text(encoding="utf-8").splitlines()
                applied = []
                for dec in confirmed_relabels[key]:
                    act = dec["action"]
                    line_idx = int(act["line_number"]) - 1
                    old_cid = int(act["old_class_id"])
                    new_cid = int(act["new_class_id"])
                    if line_idx < 0 or line_idx >= len(lines):
                        raise IndexError(f"Line {line_idx + 1} out of range in {lbl_path.name}.")
                    parts = lines[line_idx].strip().split()
                    if len(parts) != 5 or int(float(parts[0])) != old_cid:
                        raise ValueError(
                            f"Expected class_id {old_cid} on line {line_idx + 1} of "
                            f"{lbl_path.name}, found '{lines[line_idx]}'."
                        )
                    parts[0] = str(new_cid)
                    lines[line_idx] = " ".join(parts)
                    applied.append(
                        {
                            "line_number": line_idx + 1,
                            "old_class_id": old_cid,
                            "new_class_id": new_cid,
                        }
                    )
                (dst_lbl_dir / lbl_path.name).write_text(
                    "\n".join(lines) + "\n",
                    encoding="utf-8",
                )
                changelog_entries.append(
                    {
                        "action": "relabel_lines",
                        "split": sp,
                        "image_filename": img_path.name,
                        "sha256": sha256_file(img_path),
                        "changes": applied,
                        "evidence": confirmed_relabels[key][0].get("evidence"),
                    }
                )
            else:
                shutil.copy2(lbl_path, dst_lbl_dir / lbl_path.name)

    # Copy manifests directory from base dataset if present for full provenance
    if (base_dir / "manifests").is_dir():
        shutil.copytree(base_dir / "manifests", target_dir / "manifests", dirs_exist_ok=True)

    new_yaml = dict(base_yaml)
    new_yaml["path"] = str(target_dir)
    (target_dir / "data.yaml").write_text(
        yaml.safe_dump(new_yaml, sort_keys=False),
        encoding="utf-8",
    )

    v1_imgs, v1_boxes = _count_split_classes(base_dir)
    v11_imgs, v11_boxes = _count_split_classes(target_dir)

    changelog = {
        "schema_version": "1.0.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "base_dataset_dir": str(base_dir),
        "target_dataset_dir": str(target_dir),
        "audit_decisions_file": str(Path(audit_yaml_path).resolve()),
        "decision_status_counts": dict(sorted(status_counts.items())),
        "applied_actions_count": len(changelog_entries),
        "test_split_untouched": v1_imgs["test"] == v11_imgs["test"]
        and v1_boxes["test"] == v11_boxes["test"],
        "comparison": {
            "v1_images_by_split": v1_imgs,
            "v1_1_images_by_split": v11_imgs,
            "v1_boxes_by_split_class": v1_boxes,
            "v1_1_boxes_by_split_class": v11_boxes,
        },
        "changes": changelog_entries,
    }
    changelog_path = target_dir / "changelog.json"
    changelog_path.write_text(
        json.dumps(changelog, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return changelog
