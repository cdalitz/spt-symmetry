#
# This file is part of the Scalar Product Transform.
# See https://github.com/cdalitz/spt-symmetry
#
# Author of this file: Jan Beeker, 2026
#

"""Bildladen und Zuschnitt auf ein Patch-Raster-Vielfaches."""

from transformers.image_utils import load_image

from .extraction import PATCH_SIZE


def image_preprocess_with_offset(path):
    """Lädt ein Bild, passt die Größe auf ein Vielfaches von PATCH_SIZE an und liefert den Crop-Versatz mit."""
    image = load_image(str(path))
    img_width, img_height = image.size
    # Symmetrisch auf nächstkleineres PATCH_SIZE-Vielfaches zuschneiden
    w_crop = (img_width // PATCH_SIZE) * PATCH_SIZE
    h_crop = (img_height // PATCH_SIZE) * PATCH_SIZE
    cut_x = (img_width - w_crop) // 2
    cut_y = (img_height - h_crop) // 2
    base = image.crop((cut_x, cut_y, cut_x + w_crop, cut_y + h_crop))
    return base, cut_x, cut_y


def image_preprocess(path):
    """Lädt ein Bild und passt die Größe auf ein Vielfaches von PATCH_SIZE an."""
    image, _, _ = image_preprocess_with_offset(path)
    return image
