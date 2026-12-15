#
# This file is part of the Scalar Product Transform.
# See https://github.com/cdalitz/spt-symmetry
#
# Author of this file: Jan Beeker, 2026
#

"""IoU-Metrik ("Area precision")."""

import math

import numpy as np
from PIL import Image, ImageDraw


def iou_xyxy(box_a, box_b) -> float:
    """IoU zweier achsenparalleler Boxen im Format (x1, y1, x2, y2)."""

    # Entpacken der Koordinaten für Box A (x1, y1 = oben links, x2, y2 = unten rechts)
    ax1, ay1, ax2, ay2 = box_a
    # Entpacken der Koordinaten für Box B
    bx1, by1, bx2, by2 = box_b

    # Bestimmen der Koordinaten für das Rechteck der Schnittmenge (Intersection)
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    inter_area = max(0.0, inter_x2 - inter_x1) * max(0.0, inter_y2 - inter_y1)

    # Berechnen der jeweiligen Einzelflächen der beiden Boxen
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)

    union_area = area_a + area_b - inter_area

    if union_area <= 0:
        return 0.0
    return inter_area / union_area

def ellipse_to_bbox(cx, cy, rx, ry, angle_deg):
    """Erzeugt eine bbox für eine rotierte Ellipse"""

    # Maskengröße wählen, sodass die Ellipse reinpasst
    half = math.ceil(math.hypot(rx, ry)) + 2
    size = 2 * half

    # Ellipse in Maske zentrieren
    mask = Image.new("L", (size, size), 0)
    draw = ImageDraw.Draw(mask)
    draw.ellipse((half - rx, half - ry, half + rx, half + ry), fill=255)
    # und maske rotieren, sodass die ellipse richtig gedreht ist
    mask = mask.rotate(angle_deg, resample=Image.BICUBIC, center=(half, half))

    #Bounding Box bestimmen
    ys, xs = np.nonzero(np.asarray(mask))
    x1, x2 = xs.min(), xs.max() + 1
    y1, y2 = ys.min(), ys.max() + 1
    #Maskenkoordinaten in das Ursprungskoordinatensystem umformen
    return (cx + (x1 - half), cy + (y1 - half), cx + (x2 - half), cy + (y2 - half))


def predicted_bbox(pixel_x, pixel_y, rx, ry, patch_size, cut_x=0, cut_y=0):
    """Box der vorhergesagten Symmetrieregion in Original-Bildkoordinaten."""
    x = pixel_x + cut_x  # Crop-Versatz zurückrechnen: vorverarbeitete -> Original-Koordinaten
    y = pixel_y + cut_y
    half_w = ry * patch_size  # ry/rx sind Halbachsen in Patch-Einheiten, daher mit PATCH_SIZE skalieren
    half_h = rx * patch_size
    return (x - half_w, y - half_h, x + half_w, y + half_h)
