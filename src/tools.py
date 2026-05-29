"""
tools.py
--------
Mock MCP-style tool registry for the 3D scene assembly agent.

Each function is a "tool" the agent can call via Claude's tool-use API.
Every tool mutates the shared SceneGraph, then triggers validation.
Returns structured JSON so the agent can reason about success/failure.

Design note: tools return rich error context, not just "error: true".
The agent needs enough information to self-correct without re-querying.
"""

from __future__ import annotations

import json
import traceback
from typing import Any, Dict, List, Optional

from scene_graph import (
    SceneGraph,
    SceneObject,
    Vec3,
    make_conveyor,
    make_floor,
    make_part,
)
from validation_engine import ValidationEngine, ValidationReport


# ---------------------------------------------------------------------------
# Tool result envelope
# ---------------------------------------------------------------------------

def _ok(data: Dict = None, validation: ValidationReport = None) -> Dict:
    result = {"success": True, **(data or {})}
    if validation:
        result["validation"] = {
            "passed": validation.passed,
            "errors": validation.error_count,
            "warnings": validation.warning_count,
            "repairs": validation.repairs_applied,
            "issues": [
                {
                    "type": i.error_type.value,
                    "severity": i.severity.name,
                    "message": i.message,
                    "repaired": i.repaired,
                    "repair": i.repair_description,
                }
                for i in validation.issues
            ],
        }
    return result


def _err(message: str, detail: str = "") -> Dict:
    return {"success": False, "error": message, "detail": detail}


# ---------------------------------------------------------------------------
# Tool definitions (called by the agent)
# ---------------------------------------------------------------------------

class SceneTools:
    """
    Stateful tool registry bound to a SceneGraph + ValidationEngine pair.

    Usage:
        tools = SceneTools(graph, validator)
        result = tools.create_conveyor("conv_1", x=0, y=0, z=0, length=2.0)
    """

    def __init__(self, graph: SceneGraph, validator: ValidationEngine) -> None:
        self.graph     = graph
        self.validator = validator
        self._step     = 0

    def _validate_step(self, label: str) -> ValidationReport:
        self._step += 1
        return self.validator.validate(self.graph, step_label=f"step{self._step:02d}_{label}")

    # ------------------------------------------------------------------
    # Creation tools
    # ------------------------------------------------------------------

    def create_floor(
        self,
        width: float = 20.0,
        depth: float = 20.0,
    ) -> Dict:
        """Create the factory floor base plane."""
        try:
            floor = make_floor(width=width, depth=depth)
            self.graph.add_object(floor)
            report = self._validate_step("create_floor")
            return _ok({"object_id": floor.id, "surface_y": floor.surface_y}, report)
        except Exception as e:
            return _err(str(e), traceback.format_exc())

    def create_conveyor(
        self,
        name: str,
        x: float,
        y: float,
        z: float,
        length: float = 2.0,
        width: float = 0.6,
        height: float = 0.8,
        rotation_y_deg: float = 0.0,
    ) -> Dict:
        """
        Create a conveyor belt object.

        Position (x, y, z) is the bottom-left corner of the conveyor.
        The conveyor runs along the X axis by default (rotation=0).
        Connectors are placed at each end at surface height.
        """
        try:
            conveyor = make_conveyor(
                name=name,
                position=Vec3(x, y, z),
                length=length,
                width=width,
                height=height,
                rotation_y_deg=rotation_y_deg,
            )
            self.graph.add_object(conveyor)
            snap = self.graph.snapshot()
            conn_info = snap[name]["connectors"]
            report = self._validate_step(f"create_conveyor_{name}")
            return _ok(
                {
                    "object_id": name,
                    "surface_y": conveyor.surface_y,
                    "connectors": conn_info,
                    "tip": (
                        "To connect conveyors use align_connectors. "
                        "The output connector faces +X, input faces -X (before rotation)."
                    ),
                },
                report,
            )
        except Exception as e:
            return _err(str(e), traceback.format_exc())

    def create_part(
        self,
        name: str,
        x: float,
        y: float,
        z: float,
        size: float = 0.3,
    ) -> Dict:
        """Create a box-shaped part that will travel along the conveyor line."""
        try:
            part = make_part(name=name, position=Vec3(x, y, z), size=size)
            self.graph.add_object(part)
            report = self._validate_step(f"create_part_{name}")
            return _ok({"object_id": name}, report)
        except Exception as e:
            return _err(str(e), traceback.format_exc())

    # ------------------------------------------------------------------
    # Transform tools
    # ------------------------------------------------------------------

    def move_object(self, obj_id: str, x: float, y: float, z: float) -> Dict:
        """Move object to absolute world position. Propagates to all children."""
        try:
            self.graph.move_object(obj_id, Vec3(x, y, z))
            report = self._validate_step(f"move_{obj_id}")
            return _ok({"object_id": obj_id, "new_position": {"x": x, "y": y, "z": z}}, report)
        except Exception as e:
            return _err(str(e), traceback.format_exc())

    def rotate_object(self, obj_id: str, rotation_y_deg: float) -> Dict:
        """Set absolute Y-axis rotation (yaw) in degrees. Propagates to children."""
        try:
            self.graph.rotate_object(obj_id, rotation_y_deg)
            report = self._validate_step(f"rotate_{obj_id}")
            return _ok({"object_id": obj_id, "rotation_y_deg": rotation_y_deg}, report)
        except Exception as e:
            return _err(str(e), traceback.format_exc())

    def group_objects(self, parent_id: str, child_ids: List[str]) -> Dict:
        """
        Group objects under a parent. After grouping, transforms on the parent
        automatically propagate to all children (the correct compound object behavior).
        """
        try:
            self.graph.group_objects(parent_id, child_ids)
            report = self._validate_step(f"group_{parent_id}")
            return _ok(
                {
                    "parent_id": parent_id,
                    "children": child_ids,
                    "tip": (
                        "Move/rotate the parent to move the entire group as one unit. "
                        "NEVER move children individually after grouping — use the parent."
                    ),
                },
                report,
            )
        except Exception as e:
            return _err(str(e), traceback.format_exc())

    # ------------------------------------------------------------------
    # Connector alignment (the most important tool)
    # ------------------------------------------------------------------

    def align_connectors(
        self,
        source_id: str,
        source_connector: str,
        target_id: str,
        target_connector: str,
        gap_m: float = 0.0,
    ) -> Dict:
        """
        Snap source_connector on source_id to target_connector on target_id.
        This is PREFERRED over manual move_object for connecting conveyors —
        it aligns both position AND rotation by constraint.

        Example: align_connectors("conv_2", "input", "conv_1", "output")
        will snap conv_2's input end to conv_1's output end.
        """
        try:
            self.graph.align_connectors(
                source_id, source_connector,
                target_id, target_connector,
                gap=gap_m,
            )
            snap = self.graph.snapshot()
            src_pos = snap[source_id]["position"]
            report = self._validate_step(
                f"align_{source_id}.{source_connector}->{target_id}.{target_connector}"
            )
            return _ok(
                {
                    "source_id": source_id,
                    "target_id": target_id,
                    "source_new_position": src_pos,
                },
                report,
            )
        except Exception as e:
            return _err(str(e), traceback.format_exc())

    # ------------------------------------------------------------------
    # Inspection tools
    # ------------------------------------------------------------------

    def get_scene_state(self) -> Dict:
        """Return the full scene graph snapshot. Use to understand current state."""
        return _ok({"scene": self.graph.snapshot()})

    def get_object_info(self, obj_id: str) -> Dict:
        """Get detailed info about a single object including connector world positions."""
        try:
            snap = self.graph.snapshot()
            if obj_id not in snap:
                return _err(f"Object '{obj_id}' not found", f"Available: {list(snap)}")
            return _ok({"object": snap[obj_id]})
        except Exception as e:
            return _err(str(e))

    def validate_scene(self) -> Dict:
        """
        Explicitly run a full validation pass and return the report.
        Call this after completing a section of the scene to check for issues.
        """
        report = self._validate_step("explicit_validate")
        return _ok(
            {
                "passed": report.passed,
                "summary": report.summary(),
            },
            report,
        )

    def place_part_on_conveyor(self, part_id: str, conveyor_id: str) -> Dict:
        """
        Convenience: place a part on top of a conveyor's surface at the input end.
        Automatically calculates the correct Y position.
        """
        try:
            part = self.graph.get(part_id)
            conv = self.graph.get(conveyor_id)
            if "input" not in conv.connectors:
                return _err(f"'{conveyor_id}' has no 'input' connector")

            input_world = conv.connectors["input"].world_position(conv)
            new_pos = Vec3(
                input_world.x,
                conv.surface_y,
                input_world.z,
            )
            self.graph.move_object(part_id, new_pos)
            report = self._validate_step(f"place_{part_id}_on_{conveyor_id}")
            return _ok(
                {
                    "part_id": part_id,
                    "conveyor_id": conveyor_id,
                    "placed_at": new_pos.__dict__,
                },
                report,
            )
        except Exception as e:
            return _err(str(e), traceback.format_exc())


# ---------------------------------------------------------------------------
# Claude tool-use schema definitions
# ---------------------------------------------------------------------------

TOOL_SCHEMAS = [
    {
        "name": "create_floor",
        "description": "Create the factory floor base plane. Call this first.",
        "input_schema": {
            "type": "object",
            "properties": {
                "width": {"type": "number", "description": "Floor width in meters", "default": 20.0},
                "depth": {"type": "number", "description": "Floor depth in meters", "default": 20.0},
            },
        },
    },
    {
        "name": "create_conveyor",
        "description": (
            "Create a conveyor belt. The conveyor runs along the X axis by default. "
            "It has 'input' (left end) and 'output' (right end) connectors at surface height. "
            "After creating, use align_connectors to chain conveyors — do NOT guess coordinates."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "name":           {"type": "string",  "description": "Unique ID for this conveyor"},
                "x":              {"type": "number",  "description": "X position of bottom-left corner"},
                "y":              {"type": "number",  "description": "Y position (floor level = 0)"},
                "z":              {"type": "number",  "description": "Z position of bottom-left corner"},
                "length":         {"type": "number",  "description": "Belt length in meters", "default": 2.0},
                "width":          {"type": "number",  "description": "Belt width in meters",  "default": 0.6},
                "height":         {"type": "number",  "description": "Belt height from floor", "default": 0.8},
                "rotation_y_deg": {"type": "number",  "description": "Yaw in degrees (0 = along +X)", "default": 0.0},
            },
            "required": ["name", "x", "y", "z"],
        },
    },
    {
        "name": "create_part",
        "description": "Create a box-shaped part (e.g. a product) that will travel on the conveyors.",
        "input_schema": {
            "type": "object",
            "properties": {
                "name": {"type": "string",  "description": "Unique ID"},
                "x":    {"type": "number",  "description": "X position"},
                "y":    {"type": "number",  "description": "Y position (set to conveyor surface_y)"},
                "z":    {"type": "number",  "description": "Z position"},
                "size": {"type": "number",  "description": "Box side length in meters", "default": 0.3},
            },
            "required": ["name", "x", "y", "z"],
        },
    },
    {
        "name": "align_connectors",
        "description": (
            "PREFERRED way to connect two conveyors. "
            "Snaps source_connector on the source object to target_connector on the target object. "
            "This handles BOTH position and rotation automatically. "
            "Example: connect conv_2 input to conv_1 output: "
            "align_connectors(source_id='conv_2', source_connector='input', "
            "target_id='conv_1', target_connector='output')"
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "source_id":         {"type": "string", "description": "ID of object to move"},
                "source_connector":  {"type": "string", "description": "'input' or 'output'"},
                "target_id":         {"type": "string", "description": "ID of fixed reference object"},
                "target_connector":  {"type": "string", "description": "'input' or 'output'"},
                "gap_m":             {"type": "number", "description": "Optional gap in meters", "default": 0.0},
            },
            "required": ["source_id", "source_connector", "target_id", "target_connector"],
        },
    },
    {
        "name": "move_object",
        "description": "Move object to absolute world coordinates. Prefer align_connectors for conveyor chaining.",
        "input_schema": {
            "type": "object",
            "properties": {
                "obj_id": {"type": "string", "description": "Object ID"},
                "x":      {"type": "number"},
                "y":      {"type": "number"},
                "z":      {"type": "number"},
            },
            "required": ["obj_id", "x", "y", "z"],
        },
    },
    {
        "name": "rotate_object",
        "description": "Set Y-axis rotation in degrees. Propagates to children in a group.",
        "input_schema": {
            "type": "object",
            "properties": {
                "obj_id":          {"type": "string", "description": "Object ID"},
                "rotation_y_deg":  {"type": "number", "description": "Absolute rotation in degrees"},
            },
            "required": ["obj_id", "rotation_y_deg"],
        },
    },
    {
        "name": "group_objects",
        "description": (
            "Group children under a parent. After grouping, move/rotate the PARENT to transform "
            "the whole assembly as one unit. This prevents the compound-object bug."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "parent_id":  {"type": "string",                        "description": "Parent object ID"},
                "child_ids":  {"type": "array", "items": {"type": "string"}, "description": "List of child IDs"},
            },
            "required": ["parent_id", "child_ids"],
        },
    },
    {
        "name": "place_part_on_conveyor",
        "description": "Place a part on top of a conveyor at its input end (auto-calculates Y).",
        "input_schema": {
            "type": "object",
            "properties": {
                "part_id":     {"type": "string"},
                "conveyor_id": {"type": "string"},
            },
            "required": ["part_id", "conveyor_id"],
        },
    },
    {
        "name": "get_scene_state",
        "description": "Retrieve the full scene graph. Use to understand the current state before making decisions.",
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "get_object_info",
        "description": "Get connector world positions and transform details for a single object.",
        "input_schema": {
            "type": "object",
            "properties": {"obj_id": {"type": "string"}},
            "required": ["obj_id"],
        },
    },
    {
        "name": "validate_scene",
        "description": "Run a full spatial validation pass. Returns all errors, warnings, and repairs applied.",
        "input_schema": {"type": "object", "properties": {}},
    },
]
