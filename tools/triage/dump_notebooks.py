"""Phase 0 triage helper: dump notebook code cells to text, read-only.

Reads .ipynb files as JSON (stdlib only; nothing is executed) and writes one text file per
notebook into OUT_DIR, with cell indices so excerpts can be cited as path:cell.

Usage: python3 -I dump_notebooks.py LEGACY_DIR OUT_DIR
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def main(legacy: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for nb_path in sorted(legacy.rglob("*.ipynb")):
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        cells = nb.get("cells", [])
        kernel = nb.get("metadata", {}).get("kernelspec", {}).get("display_name", "?")
        lang = nb.get("metadata", {}).get("language_info", {}).get("version", "?")
        rel = nb_path.relative_to(legacy)
        lines = [f"# {rel}  kernel={kernel} python={lang} cells={len(cells)}"]
        for i, c in enumerate(cells):
            src = "".join(c.get("source", []))
            kind = c.get("cell_type")
            ec = c.get("execution_count")
            n_img = sum(
                1
                for o in c.get("outputs", [])
                if "data" in o and any(k.startswith("image/") for k in o["data"])
            )
            text_out = []
            for o in c.get("outputs", []):
                if o.get("output_type") == "stream":
                    text_out.append("".join(o.get("text", [])))
                elif "data" in o and "text/plain" in o["data"]:
                    text_out.append("".join(o["data"]["text/plain"]))
            lines.append(f"\n----- cell {i} [{kind}] exec={ec} images={n_img}")
            lines.append(src)
            if text_out:
                joined = "\n".join(text_out)
                lines.append(">>> OUTPUT (truncated 1500 chars):\n" + joined[:1500])
        name = str(rel).replace("/", "__") + ".txt"
        (out / name).write_text("\n".join(lines), encoding="utf-8")
        print(f"{len(cells):4d} cells  {rel}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
