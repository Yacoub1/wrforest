"""Grouped inventory of a large legacy folder: one row per (sub)folder.

Read-only. Emits a markdown table: folder | files | size | extensions (count) | newest mtime.
Groups at depth 2 below ROOT (e.g. `data/trail0_02_8`, `notebooks/dX_RFmodel_10_4_f`); files
directly in a depth-1 folder are grouped under that folder.

Usage:
    python3 -I tools/triage/folder_summary.py ROOT [LABEL]
"""

from __future__ import annotations

import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path


def human(n: float) -> str:
    for unit in ("B", "kB", "MB", "GB"):
        if n < 1000:
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1000
    return f"{n:.1f} TB"


def main(root: Path, label: str) -> None:
    groups: dict[str, list[Path]] = defaultdict(list)
    for p in root.rglob("*"):
        if not p.is_file():
            continue
        rel = p.relative_to(root).parts
        key = "/".join(rel[:2]) if len(rel) > 2 else (rel[0] if len(rel) == 2 else ".")
        groups[key].append(p)
    print("| Folder | Files | Size | Extensions | Newest |")
    print("|---|---|---|---|---|")
    total_n = total_b = 0
    for key in sorted(groups):
        files = groups[key]
        size = sum(f.stat().st_size for f in files)
        exts = Counter(f.suffix.lower() or "(none)" for f in files)
        newest = max(f.stat().st_mtime for f in files)
        ext_s = ", ".join(f"{e}×{c}" for e, c in exts.most_common())
        day = datetime.fromtimestamp(newest, tz=timezone.utc).strftime("%Y-%m-%d")
        print(f"| `{label}/{key}` | {len(files)} | {human(size)} | {ext_s} | {day} |")
        total_n += len(files)
        total_b += size
    print(f"| **Total** | **{total_n}** | **{human(total_b)}** | | |")


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2] if len(sys.argv) > 2 else sys.argv[1])
