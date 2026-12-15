"""Manifest-verified public attachments for planning and scientific grounding."""

import hashlib
import json
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

PUBLIC_ASSET_ROOT = ContextVar("scimeld_public_asset_root", default=None)


def json_structure_preview(value, *, max_chars=10000):
    """Expose source paths after large arrays without copying the whole dataset.

    Array samples describe only the sampled element; heterogeneous elements are
    not claimed to have the same schema. No values are inferred or transformed.
    """
    rows = []
    remaining = max_chars

    def visit(item, path):
        nonlocal remaining
        if remaining < 200 or len(path) > 16 or len(rows) >= 128:
            return
        row = {"path": path, "type": type(item).__name__}
        if isinstance(item, dict):
            row.update(keys=list(item)[:32], omitted_keys=max(0, len(item)-32))
        elif isinstance(item, list):
            row["length"] = len(item)
            row["item_sample_only"] = True
        else:
            raw = json.dumps(item, ensure_ascii=False)
            if len(raw) <= min(800, remaining // 2):
                row["value"] = item
            else:
                row.update(preview=raw[:min(800, remaining // 2)], truncated=True)
        size = len(json.dumps(row, ensure_ascii=False)) + 2
        if size > remaining:
            return
        rows.append(row)
        remaining -= size
        if isinstance(item, dict):
            for key in list(item)[:32]:
                visit(item[key], path + [key])
        elif isinstance(item, list) and item:
            # Compact small primitive metadata arrays (seeds, column names, IDs)
            # while never dumping a long matrix ahead of later protocol fields.
            if len(item) <= 16 and not any(isinstance(v, (dict, list)) for v in item):
                for i, v in enumerate(item):
                    visit(v, path + [i])
            else:
                visit(item[0], path + [0])

    visit(value, [])
    return rows


@contextmanager
def public_asset_scope(root):
    """Bind an explicitly selected, manifest-verified public task package."""
    token = PUBLIC_ASSET_ROOT.set(Path(root).resolve())
    try:
        yield
    finally:
        PUBLIC_ASSET_ROOT.reset(token)


def asset_previews(task, *, limit=12000):
    """Read only manifest-verified, explicitly attached public assets; label truncation."""
    if not task.get("files"):
        return []
    asset_root = PUBLIC_ASSET_ROOT.get()
    if asset_root is None:
        raise ValueError("File attachments require an explicit public asset root")
    result = []
    manifest = json.loads((asset_root / "asset_manifest.json").read_text())["files"]
    directory = (asset_root / "assets").resolve()
    for name in task.get("files", []):
        path = Path(name).resolve()
        if path.parent != directory or path.name not in manifest:
            raise ValueError("Planner attachment is outside the public release")
        content = path.read_bytes()
        if hashlib.sha256(content).hexdigest() != manifest[path.name]["sha256"]:
            raise ValueError("Public asset changed")
        try:
            text = content.decode("utf-8")
        except UnicodeDecodeError:
            result.append(
                {
                    "path": str(path),
                    "format": "binary",
                    "bytes": len(content),
                    "sha256": manifest[path.name]["sha256"],
                    "instruction": "If data are sourced from this binary file, use a documented scientific/file tool to read it. Complete values independently supplied in task.inputs may be used directly unless the task explicitly requires the file as the source.",
                }
            )
        else:
            structure = None
            shown = text[:limit]
            if limit is not None and len(text) > limit and limit >= 1000:
                try:
                    document = json.loads(text)
                except (ValueError, RecursionError):
                    pass
                else:
                    shown = text[:min(1000, limit // 4)]
                    structure = json_structure_preview(document, max_chars=limit-len(shown)-256)
            result.append(
                {
                    "path": str(path),
                    "text": shown,
                    "truncated": limit is not None and len(text) > limit,
                    **({"json_structure": structure,
                        "structure_note": "Paths address the original JSON document. Array items are samples, not exhaustive schemas. All values are public attachment previews, not executed observations."}
                       if structure is not None else {}),
                    "sha256": manifest[path.name]["sha256"],
                    "instruction": "Planning preview only, not an executed observation. If scientific data are sourced from this file, read it through a real tool and bind consumers to its output. Complete values independently supplied in task.inputs may be used directly unless the task explicitly requires the file as the source.",
                }
            )
    return result


def evidence_sources(task):
    sources = [
        task.get("question", ""),
        json.dumps(task.get("inputs", {}), ensure_ascii=False),
    ]
    if task.get("files"):
        sources.extend(
            a["text"]
            for a in asset_previews(task, limit=None)
            if "text" in a
        )
    return sources
