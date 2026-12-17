#
# This file is part of the Scalar Product Transform.
# See https://github.com/cdalitz/spt-symmetry
#
# Author of this file: Jan Beeker, 2026
#

"""Matplotlib-Rendering von Symmetrie-Score-Heatmaps und Detection-Overlays."""

import matplotlib.pyplot as plt
import torch.nn.functional as F
from matplotlib.patches import Rectangle


def heatmap_figure(image, heatmap, ax=None, title=None):
    """Zeichnet ein Heatmap-Overlay über das Originalbild."""
    img_width, img_height = image.size

    heatmap_4d = heatmap.unsqueeze(0).unsqueeze(0)
    heatmap_scaled = F.interpolate(
        heatmap_4d,
        size=(img_height, img_width),
        mode='bilinear',
        align_corners=False,
    )
    heatmap_np = heatmap_scaled.squeeze().cpu().numpy()

    dpi = 100
    if ax is None:
        #fig, ax = plt.subplots(figsize=(8, 8))
        fig, ax = plt.subplots(
            figsize=(img_width / dpi, img_height / dpi),
            dpi=dpi
        )
    else:
        fig = ax.figure
    ax.imshow(image.convert('L'))
    ax.imshow(heatmap_np, cmap='jet', alpha=0.5)
    if title:
        ax.set_title(title)
    ax.axis('off')
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)

    return fig


def draw_symmetry_overlay(ax, pixel_x, pixel_y, rx, ry, patch_size, gt_centers=None):
    """Zeichnet die gefundene Symmetrieregion und optionale Ground-Truth-Punkte auf ax.
    """
    ax.add_patch(Rectangle(
        (pixel_x - ry * patch_size, pixel_y - rx * patch_size),
        2 * ry * patch_size, 2 * rx * patch_size,
        linewidth=2, edgecolor='cyan', facecolor='none', alpha=0.8,
    ))

    if gt_centers:
        for gt_x, gt_y in gt_centers:
            ax.plot(gt_x, gt_y, 'o', markerfacecolor='none', markeredgecolor='white', markersize=10, markeredgewidth=1.5)


def render_symmetry_heatmap(image, score_map, pixel_x, pixel_y, rx, ry, patch_size,
                             gt_centers=None, title=None):
    """Baut die vollständige Heatmap-Figur (Overlay + Symmetrieregion) für ein einzelnes Ergebnis."""
    fig = heatmap_figure(image, score_map, title=title)
    ax = fig.gca()
    draw_symmetry_overlay(ax, pixel_x, pixel_y, rx, ry, patch_size, gt_centers=gt_centers)
    return fig
