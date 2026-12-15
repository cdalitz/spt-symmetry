#
# This file is part of the Scalar Product Transform.
# See https://github.com/cdalitz/spt-symmetry
#
# Author of this file: Jan Beeker, 2026
#

"""Laden der Ground-Truth-Annotationsdateien.

Jedes annotierte Bild besitzt:
- `<name>.symmetries`: eine Python-Literal-Liste rotierter Ellipsen
  `((cx, cy), (rx, ry), angle_deg)`, in *originalen* Pixelkoordinaten.
- `<name>.type`: Freitext-Label detail/normal (erste Zeile). Die Winkel-Gruppe wird aus
  `categories.csv` bezogen (maßgebliche Zuordnung `category/image_name,code`)
"""

import ast
from pathlib import Path

CATEGORY_CODE_TO_GROUP = {"f": "front", "l": "light_skew", "s": "strong_skew"}

_categories_cache: dict = {}


def _load_categories(categories_path: Path) -> dict:
    """Lädt und cached die category/image -> Winkel-Gruppe-Zuordnung aus categories.csv."""
    cached = _categories_cache.get(categories_path)
    if cached is not None:
        return cached

    mapping = {}
    with open(categories_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            key, code = line.rsplit(",", 1)
            mapping[key.strip()] = CATEGORY_CODE_TO_GROUP.get(code.strip(), code.strip())

    _categories_cache[categories_path] = mapping
    return mapping


def load_ground_truth(gt_dir: Path, image_name: str):
    """Lädt Ground-Truth-Zentren, Bildtyp und Winkel-Gruppe aus den Annotationsdateien."""
    sym_path = gt_dir / f"{image_name}.symmetries"
    type_path = gt_dir / f"{image_name}.type"

    with open(sym_path) as f:
        centers = ast.literal_eval(f.read().strip())

    with open(type_path) as f:
        lines = f.read().strip().splitlines()
    detail_type = lines[0] if len(lines) > 0 else ""

    categories = _load_categories(gt_dir.parent / "categories.csv")
    angle_type = categories.get(f"{gt_dir.name}/{image_name}", "")
    if not angle_type or not detail_type:
        print(f"  [skip] detail or angle not found for {image_name}")

    return centers, detail_type, angle_type
