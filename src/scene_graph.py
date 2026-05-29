"""
scene_graph.py
--------------
Core data structures for the 3D scene assembly system.

Design principles:
  - All transforms stored in world space (no implicit inheritance until explicitly resolved)
  - Connector points are the single source of truth for spatial relationships
  - 2D-first: X/Y are the planning axes; Z is derived from object height + surface constraints
  - Rotations are stored as Y-axis degrees only (conveyor lines live on a flat floor)
"""

from __future__ import annotations

import math
import uuid
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import numpy as np


# ---------------------------------------------------------------------------
# Primitives
# ---------------------------------------------------------------------------

@dataclass
class Vec3:
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0

    def to_array(self) -> np.ndarray:
        return np.array([self.x, self.y, self.z], dtype=float)

    @staticmethod
    def from_array(arr: np.ndarray) -> "Vec3":
        return Vec3(float(arr[0]), float(arr[1]), float(arr[2]))

    def __add__(self, other: "Vec3") -> "Vec3":
        return Vec3(self.x + other.x, self.y + other.y, self.z + other.z)

    def __sub__(self, other: "Vec3") -> "Vec3":
        return Vec3(self.x - other.x, self.y - other.y, self.z - other.z)

    def distance_to(self, other: "Vec3") -> float:
        return float(np.linalg.norm(self.to_array() - other.to_array()))

    def __repr__(self) -> str:
        return f"Vec3({self.x:.3f}, {self.y:.3f}, {self.z:.3f})"


@dataclass
class Connector:
    """
    A named attachment point on a SceneObject.

    local_offset: position relative to object center (in object-local space)
    direction:    unit vector pointing outward in object-local space
                  e.g. the output connector of a conveyor faces +X by default
    """
    name: str                        # e.g. "input", "output"
    local_offset: Vec3               # local-space offset from object center
    direction: Vec3                  # local-space outward direction unit vector

    def world_position(self, obj: "SceneObject") -> Vec3:
        """Resolve connector to world-space position given its parent object."""
        rot_rad = math.radians(obj.rotation_y_deg)
        cos_r, sin_r = math.cos(rot_rad), math.sin(rot_rad)
        lx, lz = self.local_offset.x, self.local_offset.z
        wx = obj.position.x + lx * cos_r - lz * sin_r
        wz = obj.position.z + lx * sin_r + lz * cos_r
        wy = obj.position.y + self.local_offset.y
        return Vec3(wx, wy, wz)

    def world_direction(self, obj: "SceneObject") -> Vec3:
        """Resolve connector outward direction to world space."""
        rot_rad = math.radians(obj.rotation_y_deg)
        cos_r, sin_r = math.cos(rot_rad), math.sin(rot_rad)
        dx, dz = self.direction.x, self.direction.z
        wx = dx * cos_r - dz * sin_r
        wz = dx * sin_r + dz * cos_r
        return Vec3(wx, self.direction.y, wz)


# ---------------------------------------------------------------------------
# Scene object
# ---------------------------------------------------------------------------

@dataclass
class SceneObject:
    """
    A single object in the 3D scene.

    Position is the world-space center of the object's bottom face
    (i.e. the object sits ON TOP of its position.y value).
    This makes floor/surface reasoning trivial: surface_y = position.y + dimensions.height
    """
    id: str
    name: str
    semantic_role: str               # "conveyor" | "floor" | "part" | "station"
    position: Vec3                   # world center of bottom face
    dimensions: Vec3                 # (length_x, height_y, width_z)
    rotation_y_deg: float            # rotation around Y axis (yaw); conveyors rotate in XZ plane
    connectors: Dict[str, Connector] = field(default_factory=dict)
    parent_id: Optional[str] = None
    children_ids: List[str] = field(default_factory=list)
    metadata: Dict = field(default_factory=dict)

    @property
    def surface_y(self) -> float:
        """Top surface Y coordinate in world space."""
        return self.position.y + self.dimensions.y

    @property
    def bounds(self) -> Tuple[Vec3, Vec3]:
        """
        Axis-aligned bounding box (min, max) in world space.
        Note: this is approximate for rotated objects; used only for rough collision checks.
        """
        half = Vec3(self.dimensions.x / 2, self.dimensions.y / 2, self.dimensions.z / 2)
        center = Vec3(
            self.position.x + half.x,
            self.position.y + half.y,
            self.position.z + half.z,
        )
        # Expand AABB to account for rotation
        rot_rad = math.radians(self.rotation_y_deg)
        cos_r, sin_r = abs(math.cos(rot_rad)), abs(math.sin(rot_rad))
        rx = half.x * cos_r + half.z * sin_r
        rz = half.x * sin_r + half.z * cos_r
        return (
            Vec3(center.x - rx, self.position.y, center.z - rz),
            Vec3(center.x + rx, self.position.y + self.dimensions.y, center.z + rz),
        )


# ---------------------------------------------------------------------------
# Scene graph
# ---------------------------------------------------------------------------

class SceneGraph:
    """
    Manages all objects, their transforms, parent-child relationships,
    and connector topology in the scene.
    """

    def __init__(self) -> None:
        self._objects: Dict[str, SceneObject] = {}
        self._action_log: List[str] = []
        # Declared connections: (src_id, src_conn) -> (tgt_id, tgt_conn)
        self._connections: Dict[tuple, tuple] = {}

    # ------------------------------------------------------------------
    # Object management
    # ------------------------------------------------------------------

    def add_object(self, obj: SceneObject) -> SceneObject:
        if obj.id in self._objects:
            raise ValueError(f"Object '{obj.id}' already exists in scene graph.")
        self._objects[obj.id] = obj
        self._log(f"ADD    {obj.id!r:30s} role={obj.semantic_role} pos={obj.position}")
        return obj

    def remove_object(self, obj_id: str) -> None:
        if obj_id not in self._objects:
            raise KeyError(f"Object '{obj_id}' not found.")
        obj = self._objects[obj_id]
        if obj.parent_id and obj.parent_id in self._objects:
            self._objects[obj.parent_id].children_ids.remove(obj_id)
        for child_id in list(obj.children_ids):
            self.remove_object(child_id)
        del self._objects[obj_id]
        self._log(f"REMOVE {obj_id!r}")

    def get(self, obj_id: str) -> SceneObject:
        if obj_id not in self._objects:
            raise KeyError(f"Object '{obj_id}' not found. Available: {list(self._objects)}")
        return self._objects[obj_id]

    def all_objects(self) -> List[SceneObject]:
        return list(self._objects.values())

    # ------------------------------------------------------------------
    # Transforms
    # ------------------------------------------------------------------

    def move_object(self, obj_id: str, new_position: Vec3) -> None:
        """Move object to an absolute world position. Propagates to children."""
        obj = self.get(obj_id)
        delta = new_position - obj.position
        self._translate_recursive(obj_id, delta)
        self._log(f"MOVE   {obj_id!r:30s} -> {new_position}")

    def translate_object(self, obj_id: str, delta: Vec3) -> None:
        """Translate object by a relative offset. Propagates to children."""
        self._translate_recursive(obj_id, delta)
        self._log(f"XLATE  {obj_id!r:30s} delta={delta}")

    def rotate_object(self, obj_id: str, rotation_y_deg: float) -> None:
        """Set absolute Y-axis rotation. Propagates delta rotation to children."""
        obj = self.get(obj_id)
        delta_deg = rotation_y_deg - obj.rotation_y_deg
        self._rotate_recursive(obj_id, delta_deg)
        self._log(f"ROTATE {obj_id!r:30s} -> {rotation_y_deg:.1f}°")

    def _translate_recursive(self, obj_id: str, delta: Vec3) -> None:
        obj = self.get(obj_id)
        obj.position = obj.position + delta
        for child_id in obj.children_ids:
            self._translate_recursive(child_id, delta)

    def _rotate_recursive(self, obj_id: str, delta_deg: float) -> None:
        """
        Rotate object and all children around the ROOT object's center.
        This correctly treats grouped objects as a single unit.
        """
        root = self.get(obj_id)
        pivot = Vec3(
            root.position.x + root.dimensions.x / 2,
            root.position.y,
            root.position.z + root.dimensions.z / 2,
        )
        self._rotate_around_pivot_recursive(obj_id, pivot, delta_deg)

    def _rotate_around_pivot_recursive(
        self, obj_id: str, pivot: Vec3, delta_deg: float
    ) -> None:
        obj = self.get(obj_id)
        obj.rotation_y_deg = (obj.rotation_y_deg + delta_deg) % 360
        # Rotate position around pivot
        rad = math.radians(delta_deg)
        cos_r, sin_r = math.cos(rad), math.sin(rad)
        dx = obj.position.x - pivot.x
        dz = obj.position.z - pivot.z
        obj.position.x = pivot.x + dx * cos_r - dz * sin_r
        obj.position.z = pivot.z + dx * sin_r + dz * cos_r
        for child_id in obj.children_ids:
            self._rotate_around_pivot_recursive(child_id, pivot, delta_deg)

    # ------------------------------------------------------------------
    # Grouping
    # ------------------------------------------------------------------

    def group_objects(self, parent_id: str, child_ids: List[str]) -> None:
        """
        Set parent-child relationships. After grouping, move/rotate on
        the parent automatically propagates to all children.
        """
        parent = self.get(parent_id)
        for child_id in child_ids:
            child = self.get(child_id)
            if child.parent_id:
                old_parent = self.get(child.parent_id)
                old_parent.children_ids.remove(child_id)
            child.parent_id = parent_id
            if child_id not in parent.children_ids:
                parent.children_ids.append(child_id)
        self._log(f"GROUP  parent={parent_id!r} children={child_ids}")

    # ------------------------------------------------------------------
    # Connector alignment
    # ------------------------------------------------------------------

    def align_connectors(
        self,
        source_id: str,
        source_connector: str,
        target_id: str,
        target_connector: str,
        gap: float = 0.0,
    ) -> None:
        """
        Move source object so its connector snaps to the target object's connector.
        This is the key operation: alignment by constraint, not by coordinates.

        gap: optional small separation (meters) between connected surfaces.
        """
        src = self.get(source_id)
        tgt = self.get(target_id)

        if source_connector not in src.connectors:
            raise KeyError(f"Connector '{source_connector}' not found on '{source_id}'")
        if target_connector not in tgt.connectors:
            raise KeyError(f"Connector '{target_connector}' not found on '{target_id}'")

        # World position of target connector
        tgt_world = tgt.connectors[target_connector].world_position(tgt)
        # World position of source connector (before move)
        src_world = src.connectors[source_connector].world_position(src)

        # Also match rotation so connectors face each other
        tgt_dir = tgt.connectors[target_connector].world_direction(tgt)
        # The source input connector should face OPPOSITE to target output direction
        desired_angle_rad = math.atan2(-tgt_dir.x, -tgt_dir.z)
        src_local_dir = src.connectors[source_connector].direction
        src_local_angle_rad = math.atan2(src_local_dir.x, src_local_dir.z)
        new_rotation = math.degrees(desired_angle_rad - src_local_angle_rad)
        delta_rotation = new_rotation - src.rotation_y_deg
        if abs(delta_rotation) > 0.01:
            self._rotate_recursive(source_id, delta_rotation)

        # Re-compute source connector world pos after rotation
        src_world_after = src.connectors[source_connector].world_position(src)
        # Apply gap offset along the target connector's outward direction
        gap_offset = Vec3(
            tgt_dir.x * gap,
            tgt_dir.y * gap,
            tgt_dir.z * gap,
        )
        delta = (tgt_world + gap_offset) - src_world_after
        self._translate_recursive(source_id, delta)

        self._connections[(source_id, source_connector)] = (target_id, target_connector)
        self._connections[(target_id, target_connector)] = (source_id, source_connector)

        self._log(
            f"ALIGN  {source_id!r}.{source_connector} -> "
            f"{target_id!r}.{target_connector} (gap={gap:.3f}m)"
        )

    # ------------------------------------------------------------------
    # Snapshot / logging
    # ------------------------------------------------------------------

    def snapshot(self) -> Dict:
        """Return a JSON-serialisable snapshot of the full scene state."""
        return {
            obj_id: {
                "name": obj.name,
                "role": obj.semantic_role,
                "position": {"x": obj.position.x, "y": obj.position.y, "z": obj.position.z},
                "dimensions": {"x": obj.dimensions.x, "y": obj.dimensions.y, "z": obj.dimensions.z},
                "rotation_y_deg": obj.rotation_y_deg,
                "surface_y": obj.surface_y,
                "parent": obj.parent_id,
                "children": obj.children_ids,
                "connectors": {
                    name: {
                        "world_pos": c.world_position(obj).__dict__,
                        "world_dir": c.world_direction(obj).__dict__,
                    }
                    for name, c in obj.connectors.items()
                },
            }
            for obj_id, obj in self._objects.items()
        }

    def _log(self, message: str) -> None:
        self._action_log.append(message)

    def print_log(self) -> None:
        for line in self._action_log:
            print(line)


# ---------------------------------------------------------------------------
# Factory helpers
# ---------------------------------------------------------------------------

def make_conveyor(
    name: str,
    position: Vec3,
    length: float = 2.0,
    width: float = 0.6,
    height: float = 0.8,
    rotation_y_deg: float = 0.0,
) -> SceneObject:
    """
    Create a standard conveyor belt object.

    Connectors:
      input  — left end center (facing -X in local space)
      output — right end center (facing +X in local space)

    The conveyor belt surface is at position.y + height.
    """
    obj_id = name
    half_len = length / 2

    connectors = {
        "input": Connector(
            name="input",
            local_offset=Vec3(-half_len, height, 0.0),
            direction=Vec3(-1.0, 0.0, 0.0),  # faces left (inbound)
        ),
        "output": Connector(
            name="output",
            local_offset=Vec3(half_len, height, 0.0),
            direction=Vec3(1.0, 0.0, 0.0),  # faces right (outbound)
        ),
    }

    return SceneObject(
        id=obj_id,
        name=name,
        semantic_role="conveyor",
        position=position,
        dimensions=Vec3(length, height, width),
        rotation_y_deg=rotation_y_deg,
        connectors=connectors,
    )


def make_floor(
    width: float = 20.0,
    depth: float = 20.0,
    thickness: float = 0.05,
) -> SceneObject:
    return SceneObject(
        id="floor",
        name="factory_floor",
        semantic_role="floor",
        position=Vec3(-width / 2, -thickness, -depth / 2),
        dimensions=Vec3(width, thickness, depth),
        rotation_y_deg=0.0,
    )


def make_part(
    name: str,
    position: Vec3,
    size: float = 0.3,
) -> SceneObject:
    """A simple box/part that rides on conveyors."""
    return SceneObject(
        id=name,
        name=name,
        semantic_role="part",
        position=position,
        dimensions=Vec3(size, size, size),
        rotation_y_deg=0.0,
    )
