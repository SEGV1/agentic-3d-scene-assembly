"""
visualizer.py
-------------
Renders the 3D scene using matplotlib's 3D toolkit.

Outputs a publication-quality PNG with:
  - Floor plane (translucent gray grid)
  - Conveyors (solid blue boxes with surface highlight)
  - Part/box (orange)
  - Connector points (green spheres at each end)
  - Declared connection lines (dashed green)
  - Floating labels for each object
  - Validation issue annotations (red markers on error locations)
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from mpl_toolkits.mplot3d import Axes3D                 # noqa: F401 (registers projection)
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np

from scene_graph import SceneGraph, SceneObject, Vec3
from validation_engine import ValidationReport, ErrorType, Severity


# ---------------------------------------------------------------------------
# Colour palette
# ---------------------------------------------------------------------------

COLORS = {
    "floor":     "#D6D3C4",
    "conveyor":  "#2C6FAC",
    "conveyor_surface": "#3A8FD4",
    "part":      "#E8820C",
    "station":   "#5C9E6A",
    "connector_ok":  "#22C55E",
    "connector_err": "#EF4444",
    "connection_line": "#22C55E",
    "error_marker":   "#EF4444",
    "bg":        "#F8F7F4",
    "grid":      "#C8C5B8",
    "text":      "#1A1A18",
    "text_muted":"#6B6B68",
}


# ---------------------------------------------------------------------------
# Box geometry helpers
# ---------------------------------------------------------------------------

def _box_faces(
    x: float, y: float, z: float,
    dx: float, dy: float, dz: float,
    rotation_y_deg: float = 0.0,
) -> List[np.ndarray]:
    """
    Return the 6 faces of an axis-aligned box as lists of 4 vertices,
    rotated by rotation_y_deg around the box's Y centre axis.
    """
    cx = x + dx / 2
    cz = z + dz / 2

    corners = np.array([
        [x,      y,      z     ],
        [x + dx, y,      z     ],
        [x + dx, y,      z + dz],
        [x,      y,      z + dz],
        [x,      y + dy, z     ],
        [x + dx, y + dy, z     ],
        [x + dx, y + dy, z + dz],
        [x,      y + dy, z + dz],
    ])

    # Rotate around Y axis
    if abs(rotation_y_deg) > 0.01:
        rad = math.radians(rotation_y_deg)
        cos_r, sin_r = math.cos(rad), math.sin(rad)
        for i, pt in enumerate(corners):
            dx_ = pt[0] - cx
            dz_ = pt[2] - cz
            corners[i, 0] = cx + dx_ * cos_r - dz_ * sin_r
            corners[i, 2] = cz + dx_ * sin_r + dz_ * cos_r

    faces = [
        corners[[0, 1, 2, 3]],  # bottom
        corners[[4, 5, 6, 7]],  # top
        corners[[0, 1, 5, 4]],  # front
        corners[[2, 3, 7, 6]],  # back
        corners[[0, 3, 7, 4]],  # left
        corners[[1, 2, 6, 5]],  # right
    ]
    return faces


def _add_box(
    ax: Axes3D,
    obj: SceneObject,
    facecolor: str,
    top_color: Optional[str] = None,
    alpha: float = 0.85,
    linewidth: float = 0.4,
    edgecolor: str = "#FFFFFF",
    zorder: int = 3,
) -> None:
    faces = _box_faces(
        obj.position.x, obj.position.y, obj.position.z,
        obj.dimensions.x, obj.dimensions.y, obj.dimensions.z,
        obj.rotation_y_deg,
    )
    colors = [facecolor] * 6
    if top_color:
        colors[1] = top_color  # top face gets lighter colour
    poly = Poly3DCollection(
        faces,
        facecolors=colors,
        edgecolors=edgecolor,
        linewidths=linewidth,
        alpha=alpha,
        zorder=zorder,
    )
    ax.add_collection3d(poly)


def _add_floor(ax: Axes3D, x: float, z: float, w: float, d: float) -> None:
    """Draw a floor plane as a translucent grid."""
    xs = np.linspace(x, x + w, 8)
    zs = np.linspace(z, z + d, 8)
    X, Z = np.meshgrid(xs, zs)
    Y = np.zeros_like(X)
    ax.plot_surface(X, Y, Z, color=COLORS["floor"], alpha=0.35, zorder=1, linewidth=0)
    # Grid lines
    for xi in xs:
        ax.plot([xi, xi], [0, 0], [z, z + d],
                color=COLORS["grid"], lw=0.3, alpha=0.5, zorder=2)
    for zi in zs:
        ax.plot([x, x + w], [0, 0], [zi, zi],
                color=COLORS["grid"], lw=0.3, alpha=0.5, zorder=2)


def _sphere_pts(cx: float, cy: float, cz: float, r: float = 0.04) -> Tuple:
    u = np.linspace(0, 2 * np.pi, 12)
    v = np.linspace(0, np.pi, 8)
    x = cx + r * np.outer(np.cos(u), np.sin(v))
    y = cy + r * np.outer(np.sin(u), np.sin(v))
    z = cz + r * np.outer(np.ones(np.size(u)), np.cos(v))
    return x, y, z


# ---------------------------------------------------------------------------
# Main render function
# ---------------------------------------------------------------------------

def render_scene(
    graph: SceneGraph,
    title: str = "3D Scene",
    validation_report: Optional[ValidationReport] = None,
    output_path: Optional[str] = None,
    figsize: Tuple[int, int] = (11, 8),
    camera_elev: float = 28,
    camera_azim: float = -55,
) -> str:
    """
    Render the scene to a PNG.

    Returns the output path.
    """
    fig = plt.figure(figsize=figsize, facecolor=COLORS["bg"])
    ax = fig.add_subplot(111, projection="3d", facecolor=COLORS["bg"])

    objects = graph.all_objects()

    # ── Collect bounds for camera framing ────────────────────────────────
    all_x, all_y, all_z = [], [], []
    for obj in objects:
        if obj.semantic_role == "floor":
            continue
        all_x += [obj.position.x, obj.position.x + obj.dimensions.x]
        all_y += [obj.position.y, obj.position.y + obj.dimensions.y]
        all_z += [obj.position.z, obj.position.z + obj.dimensions.z]

    if not all_x:
        all_x, all_y, all_z = [0, 10], [0, 2], [0, 5]

    pad = 1.5
    x_lo, x_hi = min(all_x) - pad, max(all_x) + pad
    y_lo, y_hi = -0.2,             max(all_y) + pad * 0.5
    z_lo, z_hi = min(all_z) - pad, max(all_z) + pad

    # ── Draw floor ───────────────────────────────────────────────────────
    for obj in objects:
        if obj.semantic_role == "floor":
            _add_floor(ax,
                       obj.position.x, obj.position.z,
                       obj.dimensions.x, obj.dimensions.z)

    # ── Collect error locations for annotation ───────────────────────────
    error_obj_ids = set()
    if validation_report:
        for issue in validation_report.issues:
            if issue.severity == Severity.ERROR and not issue.repaired:
                error_obj_ids.update(issue.obj_ids)

    # ── Draw objects ─────────────────────────────────────────────────────
    for obj in objects:
        if obj.semantic_role == "floor":
            continue

        if obj.semantic_role == "conveyor":
            has_error = obj.id in error_obj_ids
            face_c = "#C0392B" if has_error else COLORS["conveyor"]
            top_c  = "#E74C3C" if has_error else COLORS["conveyor_surface"]
            _add_box(ax, obj, facecolor=face_c, top_color=top_c, alpha=0.88)

            # Belt surface detail: two thin stripes along length
            cx = obj.position.x + obj.dimensions.x / 2
            cy = obj.surface_y + 0.005
            cz = obj.position.z + obj.dimensions.z / 2
            rot = math.radians(obj.rotation_y_deg)
            hl = obj.dimensions.x / 2 * 0.9
            for offset in [-0.1, 0.1]:
                ox = -math.sin(rot) * offset
                oz =  math.cos(rot) * offset
                sx = cx - math.cos(rot) * hl + ox
                ex = cx + math.cos(rot) * hl + ox
                sz = cz - math.sin(rot) * hl + oz
                ez = cz + math.sin(rot) * hl + oz
                ax.plot([sx, ex], [cy, cy], [sz, ez],
                        color="white", lw=1.0, alpha=0.35, zorder=5)

        elif obj.semantic_role == "part":
            _add_box(ax, obj, facecolor=COLORS["part"], alpha=0.95,
                     edgecolor="#FFFFFF", linewidth=0.6, zorder=6)

        elif obj.semantic_role == "station":
            _add_box(ax, obj, facecolor=COLORS["station"], alpha=0.85)

        # Object label
        lx = obj.position.x + obj.dimensions.x / 2
        ly = obj.surface_y + 0.12
        lz = obj.position.z + obj.dimensions.z / 2
        ax.text(lx, ly, lz, obj.name,
                color=COLORS["text"], fontsize=7.5, fontweight="500",
                ha="center", va="bottom", zorder=10,
                bbox=dict(boxstyle="round,pad=0.18", facecolor="white",
                          edgecolor="none", alpha=0.7))

    # ── Draw connectors ───────────────────────────────────────────────────
    snap = graph.snapshot()
    for obj_id, info in snap.items():
        for conn_name, conn_info in info.get("connectors", {}).items():
            wp = conn_info["world_pos"]
            # Determine if this connector is part of an error pair
            is_err = obj_id in error_obj_ids
            color = COLORS["connector_err"] if is_err else COLORS["connector_ok"]
            xs, ys, zs = _sphere_pts(wp["x"], wp["y"], wp["z"], r=0.05)
            ax.plot_surface(xs, ys, zs, color=color, alpha=0.9, zorder=7, linewidth=0)

    # ── Draw declared connection lines ─────────────────────────────────
    seen = set()
    for (src_id, src_conn), (tgt_id, tgt_conn) in graph._connections.items():
        key = tuple(sorted([(src_id, src_conn), (tgt_id, tgt_conn)]))
        if key in seen:
            continue
        seen.add(key)
        try:
            src_obj = graph.get(src_id)
            tgt_obj = graph.get(tgt_id)
        except KeyError:
            continue
        if src_conn not in src_obj.connectors or tgt_conn not in tgt_obj.connectors:
            continue
        sp = src_obj.connectors[src_conn].world_position(src_obj)
        tp = tgt_obj.connectors[tgt_conn].world_position(tgt_obj)
        gap = sp.distance_to(tp)
        line_color = COLORS["connector_err"] if gap > 0.05 else COLORS["connection_line"]
        ax.plot([sp.x, tp.x], [sp.y, tp.y], [sp.z, tp.z],
                color=line_color, lw=1.5, linestyle="--",
                alpha=0.85, zorder=8)
        # Midpoint gap annotation
        if gap > 0.02:
            mx, my, mz = (sp.x + tp.x)/2, (sp.y + tp.y)/2 + 0.08, (sp.z + tp.z)/2
            ax.text(mx, my, mz, f"{gap*100:.1f}cm gap",
                    color=line_color, fontsize=6.5, ha="center",
                    bbox=dict(boxstyle="round,pad=0.12", facecolor="white",
                              edgecolor=line_color, alpha=0.8, linewidth=0.6),
                    zorder=11)

    # ── Validation summary overlay ────────────────────────────────────
    if validation_report:
        n_err  = validation_report.error_count
        n_rep  = validation_report.repairs_applied
        status_color = "#16A34A" if validation_report.passed else "#DC2626"
        status_text  = "✓ PASS" if validation_report.passed else "✗ FAIL"
        summary = (
            f"{status_text}  ·  {n_err} errors  ·  {n_rep} auto-repairs"
        )
        fig.text(0.5, 0.02, summary, ha="center", fontsize=9,
                 color=status_color, fontweight="500",
                 bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                           edgecolor=status_color, alpha=0.9, linewidth=0.8))

    # ── Legend ───────────────────────────────────────────────────────────
    legend_handles = [
        mpatches.Patch(facecolor=COLORS["conveyor"], label="Conveyor"),
        mpatches.Patch(facecolor=COLORS["part"],     label="Part / box"),
        mpatches.Patch(facecolor=COLORS["floor"],    label="Floor"),
        mpatches.Patch(facecolor=COLORS["connector_ok"],  label="Connector (OK)"),
        mpatches.Patch(facecolor=COLORS["connector_err"], label="Connector (error)"),
    ]
    ax.legend(handles=legend_handles, loc="upper left",
              fontsize=7, framealpha=0.85, edgecolor="#CCCCCC",
              handlelength=1.2, handleheight=0.9)

    # ── Axis styling ──────────────────────────────────────────────────────
    ax.set_xlim(x_lo, x_hi)
    ax.set_ylim(y_lo, y_hi)
    ax.set_zlim(z_lo, z_hi)
    ax.set_xlabel("X (m)", fontsize=8, labelpad=6, color=COLORS["text_muted"])
    ax.set_ylabel("Y (m)", fontsize=8, labelpad=6, color=COLORS["text_muted"])
    ax.set_zlabel("Z (m)", fontsize=8, labelpad=6, color=COLORS["text_muted"])
    ax.tick_params(labelsize=6.5, colors=COLORS["text_muted"])
    ax.xaxis.pane.fill = False
    ax.yaxis.pane.fill = False
    ax.zaxis.pane.fill = False
    ax.xaxis.pane.set_edgecolor(COLORS["grid"])
    ax.yaxis.pane.set_edgecolor(COLORS["grid"])
    ax.zaxis.pane.set_edgecolor(COLORS["grid"])
    ax.grid(True, color=COLORS["grid"], linewidth=0.3, alpha=0.5)
    ax.view_init(elev=camera_elev, azim=camera_azim)

    fig.suptitle(title, fontsize=13, fontweight="500",
                 color=COLORS["text"], y=0.97)
    plt.tight_layout(rect=[0, 0.05, 1, 0.97])

    if output_path is None:
        output_path = f"/tmp/{title.replace(' ', '_').lower()}.png"

    plt.savefig(output_path, dpi=150, bbox_inches="tight",
                facecolor=COLORS["bg"])
    plt.close(fig)
    return output_path


# ---------------------------------------------------------------------------
# Side-by-side comparison render
# ---------------------------------------------------------------------------

def render_comparison(
    naive_graph: SceneGraph,
    naive_report: ValidationReport,
    structured_graph: SceneGraph,
    structured_report: ValidationReport,
    output_path: str = "/tmp/comparison.png",
) -> str:
    """Render both scenes side by side for the presentation."""
    fig = plt.figure(figsize=(18, 8), facecolor=COLORS["bg"])
    fig.suptitle(
        "Naive Agent vs Structured Agent — 3-Conveyor Assembly",
        fontsize=14, fontweight="500", color=COLORS["text"], y=0.99,
    )

    for col, (graph, report, label) in enumerate([
        (naive_graph,      naive_report,      "Naive Agent (baseline)"),
        (structured_graph, structured_report, "Structured Agent (proposed)"),
    ]):
        ax = fig.add_subplot(1, 2, col + 1, projection="3d",
                             facecolor=COLORS["bg"])
        _render_on_ax(ax, graph, report)

        n_err = report.error_count
        n_rep = report.repairs_applied
        ok    = report.passed
        color = "#16A34A" if ok else "#DC2626"
        status = "✓ PASS" if ok else "✗ FAIL"
        ax.set_title(
            f"{label}\n{status}  ·  {n_err} errors  ·  {n_rep} repairs",
            fontsize=10, color=color, pad=8,
        )
        ax.view_init(elev=28, azim=-55)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(output_path, dpi=150, bbox_inches="tight",
                facecolor=COLORS["bg"])
    plt.close(fig)
    return output_path


def _render_on_ax(
    ax: Axes3D,
    graph: SceneGraph,
    validation_report: Optional[ValidationReport] = None,
) -> None:
    """Render a scene onto an existing Axes3D (used by comparison render)."""
    objects = graph.all_objects()
    all_x, all_y, all_z = [], [], []
    for obj in objects:
        if obj.semantic_role == "floor":
            continue
        all_x += [obj.position.x, obj.position.x + obj.dimensions.x]
        all_y += [obj.position.y, obj.position.y + obj.dimensions.y]
        all_z += [obj.position.z, obj.position.z + obj.dimensions.z]

    if not all_x:
        all_x, all_y, all_z = [0, 10], [0, 2], [0, 5]

    pad = 1.2
    x_lo, x_hi = min(all_x) - pad, max(all_x) + pad
    y_lo, y_hi = -0.2,             max(all_y) + 0.6
    z_lo, z_hi = min(all_z) - pad, max(all_z) + pad

    error_obj_ids: set = set()
    if validation_report:
        for issue in validation_report.issues:
            if issue.severity == Severity.ERROR and not issue.repaired:
                error_obj_ids.update(issue.obj_ids)

    for obj in objects:
        if obj.semantic_role == "floor":
            _add_floor(ax, obj.position.x, obj.position.z,
                       obj.dimensions.x, obj.dimensions.z)
        elif obj.semantic_role == "conveyor":
            has_err = obj.id in error_obj_ids
            _add_box(ax, obj,
                     facecolor="#C0392B" if has_err else COLORS["conveyor"],
                     top_color="#E74C3C" if has_err else COLORS["conveyor_surface"],
                     alpha=0.88)
        elif obj.semantic_role == "part":
            _add_box(ax, obj, facecolor=COLORS["part"],
                     alpha=0.95, edgecolor="#FFFFFF", linewidth=0.6, zorder=6)

        if obj.semantic_role != "floor":
            lx = obj.position.x + obj.dimensions.x / 2
            ly = obj.surface_y + 0.10
            lz = obj.position.z + obj.dimensions.z / 2
            ax.text(lx, ly, lz, obj.name, color=COLORS["text"],
                    fontsize=6.5, fontweight="500", ha="center", va="bottom",
                    zorder=10,
                    bbox=dict(boxstyle="round,pad=0.15", facecolor="white",
                              edgecolor="none", alpha=0.7))

    snap = graph.snapshot()
    for obj_id, info in snap.items():
        for conn_name, conn_info in info.get("connectors", {}).items():
            wp = conn_info["world_pos"]
            is_err = obj_id in error_obj_ids
            color  = COLORS["connector_err"] if is_err else COLORS["connector_ok"]
            xs, ys, zs = _sphere_pts(wp["x"], wp["y"], wp["z"], r=0.05)
            ax.plot_surface(xs, ys, zs, color=color, alpha=0.9,
                            zorder=7, linewidth=0)

    seen: set = set()
    for (src_id, src_conn), (tgt_id, tgt_conn) in graph._connections.items():
        key = tuple(sorted([(src_id, src_conn), (tgt_id, tgt_conn)]))
        if key in seen:
            continue
        seen.add(key)
        try:
            src_obj = graph.get(src_id)
            tgt_obj = graph.get(tgt_id)
        except KeyError:
            continue
        if src_conn not in src_obj.connectors or tgt_conn not in tgt_obj.connectors:
            continue
        sp = src_obj.connectors[src_conn].world_position(src_obj)
        tp = tgt_obj.connectors[tgt_conn].world_position(tgt_obj)
        gap = sp.distance_to(tp)
        lc  = COLORS["connector_err"] if gap > 0.05 else COLORS["connection_line"]
        ax.plot([sp.x, tp.x], [sp.y, tp.y], [sp.z, tp.z],
                color=lc, lw=1.5, linestyle="--", alpha=0.85, zorder=8)
        if gap > 0.02:
            mx = (sp.x + tp.x) / 2
            my = (sp.y + tp.y) / 2 + 0.08
            mz = (sp.z + tp.z) / 2
            ax.text(mx, my, mz, f"{gap*100:.1f}cm",
                    color=lc, fontsize=6, ha="center",
                    bbox=dict(boxstyle="round,pad=0.1", facecolor="white",
                              edgecolor=lc, alpha=0.8, linewidth=0.5),
                    zorder=11)

    ax.set_xlim(x_lo, x_hi)
    ax.set_ylim(y_lo, y_hi)
    ax.set_zlim(z_lo, z_hi)
    ax.set_xlabel("X (m)", fontsize=7, labelpad=4, color=COLORS["text_muted"])
    ax.set_ylabel("Y (m)", fontsize=7, labelpad=4, color=COLORS["text_muted"])
    ax.set_zlabel("Z (m)", fontsize=7, labelpad=4, color=COLORS["text_muted"])
    ax.tick_params(labelsize=6, colors=COLORS["text_muted"])
    ax.xaxis.pane.fill = False
    ax.yaxis.pane.fill = False
    ax.zaxis.pane.fill = False
    ax.xaxis.pane.set_edgecolor(COLORS["grid"])
    ax.yaxis.pane.set_edgecolor(COLORS["grid"])
    ax.zaxis.pane.set_edgecolor(COLORS["grid"])
    ax.grid(True, color=COLORS["grid"], linewidth=0.3, alpha=0.5)
