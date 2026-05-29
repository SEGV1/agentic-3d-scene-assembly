"""
validation_engine.py
--------------------
Validates spatial correctness of the scene after every agent action
and applies automatic repairs for errors within tolerance.

Failure modes addressed:
  1. Gap errors        — connector distance exceeds tolerance
  2. Height errors     — conveyor surfaces not coplanar
  3. Rotation errors   — connector directions misaligned
  4. Compound errors   — partial transforms (children not moved with parent)
  5. Collision errors  — objects intersect each other
  6. Floor errors      — objects floating or below floor
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import List, Optional, Tuple

import numpy as np

from scene_graph import SceneGraph, SceneObject, Vec3


# ---------------------------------------------------------------------------
# Result types
# ---------------------------------------------------------------------------

class Severity(Enum):
    INFO    = auto()
    WARNING = auto()
    ERROR   = auto()


class ErrorType(Enum):
    GAP              = "gap_error"
    HEIGHT_MISMATCH  = "height_mismatch"
    ROTATION_MISMATCH= "rotation_mismatch"
    COLLISION        = "collision"
    FLOOR_VIOLATION  = "floor_violation"
    COMPOUND_PARTIAL = "compound_partial_transform"


@dataclass
class ValidationIssue:
    error_type: ErrorType
    severity: Severity
    message: str
    obj_ids: List[str]
    measured_value: float
    tolerance: float
    repaired: bool = False
    repair_description: str = ""


@dataclass
class ValidationReport:
    """
    Full record of a single validation pass over the scene.
    Produced after every agent tool call.
    """
    step_label: str
    issues: List[ValidationIssue] = field(default_factory=list)
    repairs_applied: int = 0
    passed: bool = True

    def add_issue(self, issue: ValidationIssue) -> None:
        self.issues.append(issue)
        if issue.severity == Severity.ERROR and not issue.repaired:
            self.passed = False

    @property
    def error_count(self) -> int:
        return sum(1 for i in self.issues if i.severity == Severity.ERROR)

    @property
    def warning_count(self) -> int:
        return sum(1 for i in self.issues if i.severity == Severity.WARNING)

    def summary(self) -> str:
        status = "PASS ✓" if self.passed else "FAIL ✗"
        lines = [
            f"[{self.step_label}] {status}  "
            f"errors={self.error_count}  warnings={self.warning_count}  "
            f"repairs={self.repairs_applied}"
        ]
        for issue in self.issues:
            icon = "✓" if issue.repaired else ("⚠" if issue.severity == Severity.WARNING else "✗")
            lines.append(
                f"  {icon} [{issue.error_type.value}] {issue.message}"
                + (f"  → {issue.repair_description}" if issue.repaired else "")
            )
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Validation engine
# ---------------------------------------------------------------------------

class ValidationEngine:
    """
    Runs spatial checks and optional auto-repair after each scene mutation.

    Thresholds:
      auto_repair_gap_m:      gaps below this are silently snapped closed
      warn_gap_m:             gaps above auto-repair but below this emit WARNING
      error_gap_m:            gaps above this emit ERROR (escalate to agent)
      height_tolerance_m:     conveyor surface Y mismatch tolerance
      rotation_tolerance_deg: connector direction angle mismatch tolerance
    """

    def __init__(
        self,
        auto_repair_gap_m: float = 0.05,
        warn_gap_m: float = 0.10,
        error_gap_m: float = 0.20,
        height_tolerance_m: float = 0.01,
        rotation_tolerance_deg: float = 2.0,
        floor_y: float = 0.0,
        auto_repair: bool = True,
    ) -> None:
        self.auto_repair_gap_m       = auto_repair_gap_m
        self.warn_gap_m              = warn_gap_m
        self.error_gap_m             = error_gap_m
        self.height_tolerance_m      = height_tolerance_m
        self.rotation_tolerance_deg  = rotation_tolerance_deg
        self.floor_y                 = floor_y
        self.auto_repair             = auto_repair
        self._full_history: List[ValidationReport] = []

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------

    def validate(self, graph: SceneGraph, step_label: str = "") -> ValidationReport:
        """
        Run all checks. If auto_repair=True, fix what we can in-place.
        Returns a ValidationReport with full audit trail.
        """
        report = ValidationReport(step_label=step_label)
        objects = graph.all_objects()

        self._check_floor_violations(graph, objects, report)
        self._check_conveyor_connections(graph, objects, report)
        self._check_surface_height_alignment(graph, objects, report)
        self._check_collision(graph, objects, report)
        self._check_compound_integrity(graph, objects, report)

        self._full_history.append(report)
        return report

    # ------------------------------------------------------------------
    # Check: objects must rest on or above the floor
    # ------------------------------------------------------------------

    def _check_floor_violations(
        self,
        graph: SceneGraph,
        objects: List[SceneObject],
        report: ValidationReport,
    ) -> None:
        for obj in objects:
            if obj.semantic_role == "floor":
                continue
            if obj.position.y < self.floor_y - 1e-3:
                issue = ValidationIssue(
                    error_type=ErrorType.FLOOR_VIOLATION,
                    severity=Severity.ERROR,
                    message=f"'{obj.id}' is below floor (y={obj.position.y:.3f}m)",
                    obj_ids=[obj.id],
                    measured_value=obj.position.y,
                    tolerance=self.floor_y,
                )
                if self.auto_repair:
                    old_y = obj.position.y
                    obj.position.y = self.floor_y
                    issue.repaired = True
                    issue.repair_description = f"snapped y {old_y:.3f} → {self.floor_y:.3f}"
                    report.repairs_applied += 1
                report.add_issue(issue)

    # ------------------------------------------------------------------
    # Check: connected conveyors must have their connectors within tolerance
    # ------------------------------------------------------------------

    def _check_conveyor_connections(
        self,
        graph: SceneGraph,
        objects: List[SceneObject],
        report: ValidationReport,
    ) -> None:
        """
        Validate only declared connections (pairs registered via align_connectors).
        This avoids false positives on non-adjacent conveyors.
        """
        seen_pairs = set()

        for (src_id, src_conn), (tgt_id, tgt_conn) in graph._connections.items():
            pair_key = tuple(sorted([(src_id, src_conn), (tgt_id, tgt_conn)]))
            if pair_key in seen_pairs:
                continue
            seen_pairs.add(pair_key)

            try:
                src = graph.get(src_id)
                tgt = graph.get(tgt_id)
            except KeyError:
                continue

            if src_conn not in src.connectors or tgt_conn not in tgt.connectors:
                continue

            src_world = src.connectors[src_conn].world_position(src)
            tgt_world = tgt.connectors[tgt_conn].world_position(tgt)
            gap = src_world.distance_to(tgt_world)
            label = f"'{src_id}'.{src_conn} → '{tgt_id}'.{tgt_conn} gap={gap:.3f}m"

            if gap <= self.auto_repair_gap_m:
                if self.auto_repair and gap > 1e-4:
                    # Snap tgt connector TO src connector world position
                    delta = src_world - tgt_world
                    graph.translate_object(tgt_id, delta)
                    report.issues.append(ValidationIssue(
                        error_type=ErrorType.GAP,
                        severity=Severity.INFO,
                        message=label,
                        obj_ids=[src_id, tgt_id],
                        measured_value=gap,
                        tolerance=self.auto_repair_gap_m,
                        repaired=True,
                        repair_description=f"auto-snapped {gap*100:.1f}cm gap",
                    ))
                    report.repairs_applied += 1

            elif gap <= self.warn_gap_m:
                report.add_issue(ValidationIssue(
                    error_type=ErrorType.GAP,
                    severity=Severity.WARNING,
                    message=label,
                    obj_ids=[src_id, tgt_id],
                    measured_value=gap,
                    tolerance=self.warn_gap_m,
                ))

            else:
                report.add_issue(ValidationIssue(
                    error_type=ErrorType.GAP,
                    severity=Severity.ERROR,
                    message=label,
                    obj_ids=[src_id, tgt_id],
                    measured_value=gap,
                    tolerance=self.error_gap_m,
                ))

            self._check_connector_direction(src, src_conn, tgt, tgt_conn, report)

    def _check_connector_direction(
        self,
        src: SceneObject,
        src_conn: str,
        tgt: SceneObject,
        tgt_conn: str,
        report: ValidationReport,
    ) -> None:
        """Output connector should point toward input connector (anti-parallel directions)."""
        src_dir = src.connectors[src_conn].world_direction(src)
        tgt_dir = tgt.connectors[tgt_conn].world_direction(tgt)

        src_arr = src_dir.to_array()
        tgt_arr = tgt_dir.to_array()

        # The ideal case: src_dir ≈ -tgt_dir (they face each other)
        dot = float(np.dot(src_arr, tgt_arr))
        # dot = -1 means perfectly opposed (good); dot = +1 means same direction (bad)
        angle_error_deg = math.degrees(math.acos(max(-1.0, min(1.0, -dot))))

        if angle_error_deg > self.rotation_tolerance_deg:
            sev = Severity.ERROR if angle_error_deg > 10.0 else Severity.WARNING
            report.add_issue(ValidationIssue(
                error_type=ErrorType.ROTATION_MISMATCH,
                severity=sev,
                message=(
                    f"'{src.id}'.{src_conn} → '{tgt.id}'.{tgt_conn} "
                    f"direction error={angle_error_deg:.1f}°"
                ),
                obj_ids=[src.id, tgt.id],
                measured_value=angle_error_deg,
                tolerance=self.rotation_tolerance_deg,
            ))

    # ------------------------------------------------------------------
    # Check: conveyor belt surfaces should be at the same height
    # ------------------------------------------------------------------

    def _check_surface_height_alignment(
        self,
        graph: SceneGraph,
        objects: List[SceneObject],
        report: ValidationReport,
    ) -> None:
        conveyors = [o for o in objects if o.semantic_role == "conveyor"]
        if len(conveyors) < 2:
            return

        # Reference is the first conveyor's surface
        ref_surface_y = conveyors[0].surface_y

        for conv in conveyors[1:]:
            delta = abs(conv.surface_y - ref_surface_y)
            if delta < 1e-4:
                continue

            issue = ValidationIssue(
                error_type=ErrorType.HEIGHT_MISMATCH,
                severity=Severity.ERROR if delta > self.height_tolerance_m else Severity.WARNING,
                message=(
                    f"'{conv.id}' surface_y={conv.surface_y:.3f}m "
                    f"vs reference {ref_surface_y:.3f}m (Δ={delta*100:.1f}cm)"
                ),
                obj_ids=[conveyors[0].id, conv.id],
                measured_value=delta,
                tolerance=self.height_tolerance_m,
            )

            if self.auto_repair and delta <= 0.1:
                old_y = conv.position.y
                conv.position.y += (ref_surface_y - conv.surface_y)
                issue.repaired = True
                issue.repair_description = (
                    f"adjusted y: {old_y:.3f} → {conv.position.y:.3f}m"
                )
                report.repairs_applied += 1

            report.add_issue(issue)

    # ------------------------------------------------------------------
    # Check: objects should not overlap (simple AABB check)
    # ------------------------------------------------------------------

    def _check_collision(
        self,
        graph: SceneGraph,
        objects: List[SceneObject],
        report: ValidationReport,
    ) -> None:
        non_floor = [o for o in objects if o.semantic_role != "floor"]

        for i, a in enumerate(non_floor):
            for b in non_floor[i + 1:]:
                # Skip parent-child pairs (intentional overlap)
                if a.id in b.children_ids or b.id in a.children_ids:
                    continue
                if self._aabb_overlap(a, b):
                    report.add_issue(ValidationIssue(
                        error_type=ErrorType.COLLISION,
                        severity=Severity.WARNING,
                        message=f"'{a.id}' and '{b.id}' bounding boxes overlap",
                        obj_ids=[a.id, b.id],
                        measured_value=0.0,
                        tolerance=0.0,
                    ))

    @staticmethod
    def _aabb_overlap(a: SceneObject, b: SceneObject) -> bool:
        a_min, a_max = a.bounds
        b_min, b_max = b.bounds
        EPSILON = 0.01  # 1cm tolerance to avoid flagging touching surfaces
        return (
            a_min.x < b_max.x - EPSILON and a_max.x > b_min.x + EPSILON and
            a_min.y < b_max.y - EPSILON and a_max.y > b_min.y + EPSILON and
            a_min.z < b_max.z - EPSILON and a_max.z > b_min.z + EPSILON
        )

    # ------------------------------------------------------------------
    # Check: compound objects — children must move with parent
    # ------------------------------------------------------------------

    def _check_compound_integrity(
        self,
        graph: SceneGraph,
        objects: List[SceneObject],
        report: ValidationReport,
    ) -> None:
        """
        Detect the classic compound-object bug: scaling/moving only the parent
        while children are left behind.

        Heuristic: if a parent and child share the same semantic role and the child
        is > 2× the parent's dimension away, something went wrong.
        """
        for obj in objects:
            if not obj.children_ids:
                continue
            for child_id in obj.children_ids:
                try:
                    child = graph.get(child_id)
                except KeyError:
                    continue
                dist = obj.position.distance_to(child.position)
                # Flag if child is unreasonably far from parent
                max_expected = math.sqrt(
                    obj.dimensions.x ** 2 +
                    obj.dimensions.y ** 2 +
                    obj.dimensions.z ** 2
                ) * 3
                if dist > max_expected:
                    report.add_issue(ValidationIssue(
                        error_type=ErrorType.COMPOUND_PARTIAL,
                        severity=Severity.ERROR,
                        message=(
                            f"Child '{child_id}' is {dist:.2f}m from parent '{obj.id}' "
                            f"(expected < {max_expected:.2f}m) — possible partial transform"
                        ),
                        obj_ids=[obj.id, child_id],
                        measured_value=dist,
                        tolerance=max_expected,
                    ))

    # ------------------------------------------------------------------
    # Aggregated history report (for baseline comparison)
    # ------------------------------------------------------------------

    def full_report(self) -> str:
        total_errors   = sum(r.error_count for r in self._full_history)
        total_warnings = sum(r.warning_count for r in self._full_history)
        total_repairs  = sum(r.repairs_applied for r in self._full_history)
        lines = [
            "=" * 60,
            "VALIDATION SUMMARY",
            f"  Steps validated : {len(self._full_history)}",
            f"  Total errors    : {total_errors}",
            f"  Total warnings  : {total_warnings}",
            f"  Auto-repairs    : {total_repairs}",
            "=" * 60,
        ]
        for report in self._full_history:
            lines.append(report.summary())
        return "\n".join(lines)
