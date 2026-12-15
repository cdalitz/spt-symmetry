#
# This file is part of the Scalar Product Transform.
# See https://github.com/cdalitz/spt-symmetry
#
# Author of this file: Jan Beeker, 2026
#

"""Ausgabe der Auswertungstabellen."""

import pandas as pd


def build_tables(df: pd.DataFrame, config_names: list):
    """Baut die Trefferquote- und mittlere-IoU-Tabellen aus den Ergebniszeilen.

    Rückgabe: (close, angle, iou_angle)
    """
    # Hit-Rate pro Gruppe und Konfiguration
    close = (
        df.groupby(["img_type", "config", "category"])["hit"]
        .mean()
        .unstack("config")
        .reindex(columns=config_names)
    )
    angle = (
        df.groupby(["group", "config", "category"])["hit"]
        .mean()
        .unstack("config")
        .reindex(columns=config_names)
    )

    # Zeilenanzahl aus erster Konfiguration
    counts_close = (
        df[df["config"] == config_names[0]]
        .groupby(["img_type", "category"])["hit"]
        .count()
        .rename("count")
    )
    counts_angle = (
        df[df["config"] == config_names[0]]
        .groupby(["group", "category"])["hit"]
        .count()
        .rename("count")
    )
    close.insert(0, "count", counts_close)
    angle.insert(0, "count", counts_angle)

    total_hits = df.groupby("config")["hit"].mean().reindex(config_names)
    total_count = df[df["config"] == config_names[0]]["hit"].count()
    total_row = pd.DataFrame(
        [{"count": total_count, **total_hits.to_dict()}],
        index=["total"],
    )
    angle = pd.concat([angle, total_row])

    close["count"] = close["count"].fillna(0).astype(int)
    angle["count"] = angle["count"].fillna(0).astype(int)

    # Mittlere IoU ("Area precision") für die erkannten Symmetriezentren pro Gruppe und Konfiguration
    iou_angle = (
        df[df['hit'] == True]
        .groupby(["group", "config", "category"])["iou"]
        .mean()
        .unstack("config")
        .reindex(columns=config_names)
    )
    iou_angle.insert(0, "count", counts_angle)
    iou_angle["count"] = iou_angle["count"].fillna(0).astype(int)

    total_iou = df.groupby("config")["iou"].mean().reindex(config_names)
    total_iou_row = pd.DataFrame(
        [{"count": total_count, **total_iou.to_dict()}],
        index=["total"],
    )
    iou_angle = pd.concat([iou_angle, total_iou_row])

    return close, angle, iou_angle


def print_tables(close: pd.DataFrame, angle: pd.DataFrame, iou_angle: pd.DataFrame):
    """Druckt die drei Tabellen im Standard-Berichtsformat der Pipeline."""
    print("\n" + "=" * 60)
    print(close.round(2).to_string())
    print("-" * 60)
    print(angle.round(2).to_string())
    print("-" * 60)
    print("Area precision (mean IoU)")
    print(iou_angle.round(2).to_string())
    print("=" * 60)
