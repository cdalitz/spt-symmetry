#
# This file is part of the Scalar Product Transform.
# See https://github.com/cdalitz/spt-symmetry
#
# Author of this file: Jan Beeker, 2026
#

"""Der Suchalgorithmus für den Punktsymmetrie-Punkt."""

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import torch
from symmetry import visualization
from symmetry.extraction import extract_features, PATCH_SIZE
from symmetry.preprocessing import image_preprocess, image_preprocess_with_offset


def compute_score_map(features_a, features_b, rx=2, ry=2, prev_score=None):
    """Summe der Skalarprodukte aller Patch-Paare für jeden möglichen Mittelpunkt."""

    def compute_score(da: int, db: int, features_a, features_b, map_h: Any, map_w: Any, rx: int, ry: int):
        nonlocal score_map
        row1, col1 = rx - 1 + da, ry - 1 + db  # Start-Offset für Patch p, je Mittelpunkt-Kandidat
        row2, col2 = rx - da, ry - db  # Start-Offset für den punktgespiegelten Gegen-Patch p'
        # Skalarprodukt <a(p), b(p')> für alle Mittelpunkt-Kandidaten auf einmal
        w__sum = (features_a[row1:row1 + map_h, col1:col1 + map_w] * features_b[
            row2:row2 + map_h, col2:col2 + map_w]).sum(dim=-1)
        # dieselbe Paarung in vertauschter Zuordnung und gemittelt
        x__sum = (features_b[row1:row1 + map_h, col1:col1 + map_w] * features_a[
            row2:row2 + map_h, col2:col2 + map_w]).sum(dim=-1)
        score_map = score_map + ((w__sum + x__sum) / 2)

    H, W, _ = features_a.shape  # Patch-Gitterhöhe/-breite des Merkmalstensors
    map_h = H - 2 * rx + 1  # Anzahl gültiger Mittelpunkte in X
    map_w = W - 2 * ry + 1  # Anzahl gültiger Mittelpunkte in Y

    # Siehe Algorithmus 1 in der Bachelorarbeit (Kapitel 3.4.2)
    if min(rx, ry) == 1:
        # Basisfall: alle Paare direkt berechnen
        score_map = torch.zeros(map_h, map_w, device=features_a.device)
        for da in range(-(rx - 1), 1):
            for db in range(-(ry - 1), ry + 1):
                compute_score(da, db, features_a, features_b, map_h, map_w, rx, ry)
        return score_map

    # Siehe Algorithmus 2 in der Bachelorarbeit (Kapitel 3.4.2)
    # Vorherigen Score zuschneiden und neuen äußeren Ring hinzufügen (nur wenn rx,ry >= 2)
    if prev_score is not None:
        score_map = prev_score[1:-1, 1:-1].clone()
    else:
        # Score für (rx-1, ry-1) berechnen, falls nicht vorhanden und dann den äußeren Ring hinzufügen
        score_map = compute_score_map(features_a, features_b, rx - 1, ry - 1)[1:-1, 1:-1].clone()

    def add_pair(da, db):
        # Paar bei Versatz (da, db) und dessen Gegenpunkt relativ zum Mittelpunkt berechnen
        nonlocal score_map
        compute_score(da, db, features_a, features_b, map_h, map_w, rx, ry)

    # Obere Kante des neuen Rings
    for db in range(-(ry - 1), ry + 1):
        add_pair(-(rx - 1), db)

    # Linke und rechte Kante des neuen Rings
    for da in range(-(rx - 2), 1):
        add_pair(da, -(ry - 1))
        add_pair(da, ry)

    return score_map


def find_best_per_point(features_a, features_b, ceiling=None, alpha=0.5, square_only=False):
    """Bestimmt für jeden Mittelpunkt den besten normierten Score über alle (rx, ry)-Paare."""
    H, W, _ = features_a.shape
    ceiling_rx = (H - 1) // 2  # größtmögliches rx, das noch im Gitter Platz hat
    ceiling_ry = (W - 1) // 2  # größtmögliches ry, das noch im Gitter Platz hat
    if ceiling is None:
        ceiling = max(ceiling_rx, ceiling_ry)

    best_score = torch.full((H, W), float('-inf'))  # bisher bester normierter Score je Mittelpunkt
    best_rx = torch.zeros((H, W), dtype=torch.int32)  # zugehöriges rx des besten Scores
    best_ry = torch.zeros((H, W), dtype=torch.int32)  # zugehöriges ry des besten Scores
    active = torch.ones((H, W), dtype=torch.bool)  # Punkte, die noch weiter vergrößert werden
    score_cache: dict = {}  # (rx, ry) -> score_map, für die DP-Wiederverwendung in compute_score_map

    for r in range(1, ceiling + 1):  # Schale für Schale von klein nach groß vergrößern
        if not active.any():
            break

        improved_this_shell = torch.zeros((H, W), dtype=torch.bool)

        # Alle (rx, ry)-Paare mit max(rx, ry) == r
        if square_only:
            # Nur quadratische Regionen, sodass rx == ry
            pairs = [(r, r)] if r <= ceiling_rx and r <= ceiling_ry else []
        else:
            # Keine Einschränkungen
            pairs = [(r, ry) for ry in range(1, r + 1)] + [(rx, r) for rx in range(1, r)]
        for rx, ry in pairs:
            if rx > ceiling_rx or ry > ceiling_ry:
                continue

            prev = score_cache.get((rx - 1, ry - 1))
            score_map = compute_score_map(features_a, features_b, rx, ry, prev_score=prev)
            score_cache[(rx, ry)] = score_map
            # Normierung: durch (rx*ry)^alpha teilen, damit größere Regionen nicht allein wegen mehr Paaren gewinnen
            normalized = score_map / (rx * ry) ** alpha if alpha != 0 else score_map

            # Normierten Score in volle (H, W)-Karte einbetten
            canvas = torch.full((H, W), float('-inf'))
            canvas[rx - 1:H - rx, ry - 1:W - ry] = normalized.cpu()

            # Nur aktive Punkte aktualisieren
            update = active & (canvas > best_score)
            best_score[update] = canvas[update]
            best_rx[update] = rx
            best_ry[update] = ry
            improved_this_shell |= update

        # Punkte ohne Verbesserung in dieser Schale sofort deaktivieren
        active &= improved_this_shell

    return best_score, best_rx, best_ry


@dataclass
class SymmetryResult:
    """Ergebnis einer Symmetriesuche. pixel_x/pixel_y/image liegen in *vorverarbeiteten* Koordinaten."""
    pixel_x: int
    pixel_y: int
    rx: int
    ry: int
    score_display: torch.Tensor
    image: Any


def find_symmetry_point(image_path, offset_step=4, alpha=0.5, square_only=False) -> SymmetryResult:
    """Findet den Symmetriemittelpunkt mit Sub-Patch-Genauigkeit durch Gitterverschiebung.

    Rückgabe: SymmetryResult mit Pixelkoordinaten im vorverarbeiteten Bild.
    """
    image = image_preprocess(image_path)
    # image_preprocess schneidet das Bild auf ein PATCH_SIZE-Vielfaches, size entspricht also bereits w_crop/h_crop
    w_crop, h_crop = image.size

    px_h = h_crop // offset_step  # Sub-Patch-Ergebnisgitter in Pixel-Auflösung (offset_step)
    px_w = w_crop // offset_step
    pixel_score = torch.full((px_h, px_w), float('-inf'))  # bester Score je Pixelposition, über alle Verschiebungen
    pixel_rx = torch.zeros((px_h, px_w), dtype=torch.int32)
    pixel_ry = torch.zeros((px_h, px_w), dtype=torch.int32)

    ceiling = min(h_crop, w_crop) // (2 * PATCH_SIZE)

    # Das Patch-Gitter wird in offset_step-Schritten innerhalb einer Patch-Größe verschoben,
    # damit der Mittelpunkt am Ende feiner als PATCH_SIZE aufgelöst werden kann (Sub-Patch-Genauigkeit)
    for oy in range(0, PATCH_SIZE, offset_step):
        for ox in range(0, PATCH_SIZE, offset_step):
            # Kanten abschneiden, um das Patch-Gitter sauber auf PATCH_SIZE-Vielfache zu bringen
            crop_w = ((w_crop - ox) // PATCH_SIZE) * PATCH_SIZE
            crop_h = ((h_crop - oy) // PATCH_SIZE) * PATCH_SIZE
            cropped = image.crop((ox, oy, ox + crop_w, oy + crop_h))

            #Zweifachextraktion 
            features_a = extract_features(cropped, 3)
            # features_b: dieselben Merkmale, aber aus dem um 180° gedrehten Bild, danach zurückgeflippt,
            # sodass Position (i,j) in a und b demselben Bildinhalt bei Punktspiegelung entspricht
            features_b = extract_features(cropped.rotate(180), 3).flip(0).flip(1)

            score_map, rx_map, ry_map = find_best_per_point(
                features_a, features_b, ceiling=ceiling, alpha=alpha, square_only=square_only,
            )

            # Gitterpositionen (i,j) → base-Pixel → offset_step-Einheiten
            rows = torch.arange(score_map.shape[0])
            cols = torch.arange(score_map.shape[1])
            py = (oy + (rows + 1) * PATCH_SIZE) // offset_step  # (H_score,)
            px = (ox + (cols + 1) * PATCH_SIZE) // offset_step  # (W_score,)

            py_grid = py.unsqueeze(1).expand_as(score_map)
            px_grid = px.unsqueeze(0).expand_as(score_map)

            in_bounds = (py_grid >= 0) & (py_grid < px_h) & (px_grid >= 0) & (px_grid < px_w)
            py_safe = py_grid.clamp(0, px_h - 1)
            px_safe = px_grid.clamp(0, px_w - 1)
            # nur übernehmen, wenn diese Verschiebung an dieser Pixelposition bisher am besten war
            better = in_bounds & (score_map > float('-inf')) & (score_map > pixel_score[py_safe, px_safe])

            pixel_score[py_grid[better], px_grid[better]] = score_map[better]
            pixel_rx[py_grid[better], px_grid[better]] = rx_map[better]
            pixel_ry[py_grid[better], px_grid[better]] = ry_map[better]

    # Besten Mittelpunkt bestimmen
    flat_idx = pixel_score.argmax()
    center_py = (flat_idx // px_w).item()
    center_px = (flat_idx % px_w).item()
    pixel_y = center_py * offset_step  # zurück in Pixelkoordinaten des vorverarbeiteten Bildes
    pixel_x = center_px * offset_step
    rx = pixel_rx[center_py, center_px].item()
    ry = pixel_ry[center_py, center_px].item()

    # -inf-Randwerte durch Minimum ersetzen für Anzeige
    valid_scores = pixel_score[pixel_score > float('-inf')]
    score_display = pixel_score.clone()
    score_display[~(pixel_score > float('-inf'))] = valid_scores.min()

    return SymmetryResult(
        pixel_x=pixel_x, pixel_y=pixel_y, rx=rx, ry=ry,
        score_display=score_display, image=image,
    )


def _gt_centers_to_processed(image_path, gt_centers_orig):
    """Konvertiert Ground-Truth-Punkte von Original- in vorverarbeitete Bildkoordinaten."""
    if not gt_centers_orig:
        return None
    _, cut_x, cut_y = image_preprocess_with_offset(image_path)
    return [(gt_x - cut_x, gt_y - cut_y) for gt_x, gt_y in gt_centers_orig]


def _output_stem(image_path):
    image_stem = str(image_path).split(".")[0]
    return Path(image_stem).name


def _save_and_close(fig, output_path):
    """Speichert die Abbildung ohne Rand/Dekoration und schließt sie."""
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    fig.savefig(output_path, bbox_inches='tight', pad_inches=0)
    plt.close(fig)


def render_heatmap(image_path, output_path=None, gt_centers_orig=None,
                    title=None, **find_kwargs):
    """Berechnet den Symmetriemittelpunkt und rendert die Heatmap für ein einzelnes Bild."""
    result = find_symmetry_point(image_path, **find_kwargs)
    gt_centers = _gt_centers_to_processed(image_path, gt_centers_orig)

    fig = visualization.render_symmetry_heatmap(
        result.image, result.score_display, result.pixel_x, result.pixel_y,
        result.rx, result.ry, PATCH_SIZE, gt_centers=gt_centers, title=title,
    )

    if output_path:
        _save_and_close(fig, output_path)
        fig = None

    return fig, result
