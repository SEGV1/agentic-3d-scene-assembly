"""
test_validation.py
------------------
Unit tests for every failure mode the ValidationEngine is designed to catch.

Run with:  python -m pytest tests/ -v
       or: python tests/test_validation.py
"""

import sys
import math
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from scene_graph import SceneGraph, SceneObject, Vec3, make_conveyor, make_floor, make_part
from validation_engine import ValidationEngine, ErrorType, Severity
from tools import SceneTools


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def fresh() -> tuple[SceneGraph, ValidationEngine, SceneTools]:
    g = SceneGraph()
    v = ValidationEngine(auto_repair=False)
    t = SceneTools(g, v)
    return g, v, t


def fresh_repaired() -> tuple[SceneGraph, ValidationEngine, SceneTools]:
    g = SceneGraph()
    v = ValidationEngine(auto_repair=True)
    t = SceneTools(g, v)
    return g, v, t


def issue_types(report):
    return {i.error_type for i in report.issues}

def error_types(report):
    return {i.error_type for i in report.issues if i.severity == Severity.ERROR}


# ---------------------------------------------------------------------------
# 1. Gap errors
# ---------------------------------------------------------------------------

class TestGapErrors(unittest.TestCase):

    def test_no_gap_when_connectors_aligned(self):
        g, v, t = fresh()
        t.create_floor()
        t.create_conveyor("c1", x=0, y=0, z=0, length=2.0, height=0.8)
        t.create_conveyor("c2", x=99, y=0, z=99, length=2.0, height=0.8)
        t.align_connectors("c2", "input", "c1", "output")
        r = v.validate(g, "aligned")
        self.assertNotIn(ErrorType.GAP, error_types(r))

    def test_gap_detected_when_connector_offset(self):
        g, v, t = fresh()
        t.create_floor()
        t.create_conveyor("c1", x=0,   y=0, z=0, length=2.0, height=0.8)
        t.create_conveyor("c2", x=2.3, y=0, z=0, length=2.0, height=0.8)
        # Register connection without snapping
        g._connections[("c1", "output")] = ("c2", "input")
        g._connections[("c2", "input")]  = ("c1", "output")
        r = v.validate(g, "gap_test")
        self.assertIn(ErrorType.GAP, error_types(r))

    def test_gap_below_warn_threshold_is_info_not_error(self):
        g, v, t = fresh_repaired()
        t.create_floor()
        t.create_conveyor("c1", x=0,    y=0, z=0, length=2.0, height=0.8)
        t.create_conveyor("c2", x=2.02, y=0, z=0, length=2.0, height=0.8)  # 2cm gap
        g._connections[("c1", "output")] = ("c2", "input")
        g._connections[("c2", "input")]  = ("c1", "output")
        r = v.validate(g, "small_gap")
        # Should be repaired (auto_repair=True) → no errors remain
        unrepaired_gap = [i for i in r.issues
                          if i.error_type == ErrorType.GAP and not i.repaired]
        self.assertEqual(len(unrepaired_gap), 0)

    def test_auto_repair_snaps_small_gap(self):
        g, v, t = fresh_repaired()
        t.create_floor()
        t.create_conveyor("c1", x=0,    y=0, z=0, length=2.0, height=0.8)
        t.create_conveyor("c2", x=2.03, y=0, z=0, length=2.0, height=0.8)  # 3cm gap
        g._connections[("c1", "output")] = ("c2", "input")
        g._connections[("c2", "input")]  = ("c1", "output")
        r = v.validate(g, "autorepair")
        self.assertEqual(r.repairs_applied, 1)
        # After repair, connectors should be within tolerance
        c1 = g.get("c1")
        c2 = g.get("c2")
        out = c1.connectors["output"].world_position(c1)
        inp = c2.connectors["input"].world_position(c2)
        self.assertLess(out.distance_to(inp), 0.001)


# ---------------------------------------------------------------------------
# 2. Height mismatch
# ---------------------------------------------------------------------------

class TestHeightMismatch(unittest.TestCase):

    def test_equal_height_passes(self):
        g, v, t = fresh()
        t.create_floor()
        t.create_conveyor("c1", x=0, y=0, z=0, length=2.0, height=0.8)
        t.create_conveyor("c2", x=2, y=0, z=0, length=2.0, height=0.8)
        r = v.validate(g, "equal_height")
        self.assertNotIn(ErrorType.HEIGHT_MISMATCH, error_types(r))

    def test_height_mismatch_detected(self):
        g, v, t = fresh()
        t.create_floor()
        t.create_conveyor("c1", x=0, y=0,    z=0, length=2.0, height=0.80)
        t.create_conveyor("c2", x=2, y=0,    z=0, length=2.0, height=0.75)  # 5cm low
        r = v.validate(g, "height_mismatch")
        self.assertIn(ErrorType.HEIGHT_MISMATCH, error_types(r))

    def test_height_mismatch_auto_repaired(self):
        g, v, t = fresh_repaired()
        t.create_floor()
        t.create_conveyor("c1", x=0, y=0, z=0, length=2.0, height=0.80)
        t.create_conveyor("c2", x=2, y=0, z=0, length=2.0, height=0.75)
        # Repair fires during the create_conveyor tool call, so check full history
        total_repairs = sum(r.repairs_applied for r in v._full_history)
        self.assertGreaterEqual(total_repairs, 1)
        # Surface heights must now match regardless of when repair happened
        c1 = g.get("c1")
        c2 = g.get("c2")
        self.assertAlmostEqual(c1.surface_y, c2.surface_y, places=3)

    def test_height_mismatch_below_tolerance_is_warn_not_error(self):
        g, v, t = fresh()  # auto_repair off
        t.create_floor()
        t.create_conveyor("c1", x=0, y=0,     z=0, length=2.0, height=0.800)
        t.create_conveyor("c2", x=2, y=0,     z=0, length=2.0, height=0.795)  # 5mm diff < 1cm tol
        r = v.validate(g, "small_height")
        height_errors = [i for i in r.issues
                         if i.error_type == ErrorType.HEIGHT_MISMATCH
                         and i.severity == Severity.ERROR]
        self.assertEqual(len(height_errors), 0)


# ---------------------------------------------------------------------------
# 3. Rotation / direction mismatch
# ---------------------------------------------------------------------------

class TestRotationMismatch(unittest.TestCase):

    def test_aligned_rotation_passes(self):
        g, v, t = fresh()
        t.create_floor()
        t.create_conveyor("c1", x=0,  y=0, z=0, length=2.0, height=0.8, rotation_y_deg=0)
        t.create_conveyor("c2", x=99, y=0, z=99, length=2.0, height=0.8, rotation_y_deg=0)
        t.align_connectors("c2", "input", "c1", "output")
        r = v.validate(g, "rotation_ok")
        rot_errors = [i for i in r.issues if i.error_type == ErrorType.ROTATION_MISMATCH]
        self.assertEqual(len(rot_errors), 0)

    def test_large_rotation_error_detected(self):
        g, v, t = fresh()
        t.create_floor()
        t.create_conveyor("c1", x=0,   y=0, z=0, length=2.0, height=0.8, rotation_y_deg=0)
        t.create_conveyor("c2", x=2.0, y=0, z=0, length=2.0, height=0.8, rotation_y_deg=45)
        g._connections[("c1", "output")] = ("c2", "input")
        g._connections[("c2", "input")]  = ("c1", "output")
        r = v.validate(g, "rotation_err")
        self.assertIn(ErrorType.ROTATION_MISMATCH, {i.error_type for i in r.issues})

    def test_align_connectors_corrects_rotation(self):
        g, v, t = fresh()
        t.create_floor()
        t.create_conveyor("c1", x=0,  y=0, z=0, length=2.0, height=0.8, rotation_y_deg=0)
        t.create_conveyor("c2", x=99, y=0, z=99, length=2.0, height=0.8, rotation_y_deg=45)
        t.align_connectors("c2", "input", "c1", "output")
        c2 = g.get("c2")
        # After alignment, rotation should be ~0° (facing same direction as c1)
        self.assertAlmostEqual(c2.rotation_y_deg % 360, 0.0, delta=1.0)


# ---------------------------------------------------------------------------
# 4. Compound object integrity
# ---------------------------------------------------------------------------

class TestCompoundObjects(unittest.TestCase):

    def test_group_move_propagates_to_children(self):
        g, v, t = fresh_repaired()
        t.create_floor()
        t.create_conveyor("c1", x=0, y=0, z=0, length=2.0, height=0.8)
        t.create_conveyor("c2", x=2, y=0, z=0, length=2.0, height=0.8)
        t.create_conveyor("c3", x=4, y=0, z=0, length=2.0, height=0.8)

        # Group c3 as child of c2
        t.group_objects("c2", ["c3"])
        c2_z_before = g.get("c2").position.z
        c3_z_before = g.get("c3").position.z

        # Move c2 (parent) — c3 (child) should follow
        t.move_object("c2", x=2.0, y=0.0, z=1.0)
        c2_z_after = g.get("c2").position.z
        c3_z_after = g.get("c3").position.z

        self.assertAlmostEqual(c2_z_after, 1.0, places=3)
        delta = c3_z_after - c3_z_before
        self.assertAlmostEqual(delta, c2_z_after - c2_z_before, places=3,
                               msg="Child did not move with parent (compound bug)")

    def test_rotate_group_moves_children_around_parent_pivot(self):
        g, v, t = fresh()
        t.create_floor()
        t.create_conveyor("c1", x=0, y=0, z=0, length=2.0, height=0.8)
        t.create_conveyor("c2", x=2, y=0, z=0, length=2.0, height=0.8)
        t.group_objects("c1", ["c2"])

        c2_before = Vec3(g.get("c2").position.x,
                         g.get("c2").position.y,
                         g.get("c2").position.z)
        t.rotate_object("c1", 90.0)
        c2_after = g.get("c2")

        # c2 should have moved (rotated around c1's pivot)
        moved = (abs(c2_after.position.x - c2_before.x) > 0.1 or
                 abs(c2_after.position.z - c2_before.z) > 0.1)
        self.assertTrue(moved, "Child did not rotate with parent")

    def test_naive_partial_transform_detected(self):
        """
        Simulate the classic compound bug: parent moved, child left behind.
        The validator should flag COMPOUND_PARTIAL.
        """
        g, v, t = fresh()
        t.create_floor()
        t.create_conveyor("parent", x=0, y=0, z=0, length=2.0, height=0.8)
        t.create_conveyor("child",  x=2, y=0, z=0, length=2.0, height=0.8)
        t.group_objects("parent", ["child"])

        # Manually move parent far away WITHOUT using our tools (simulates naive agent)
        g.get("parent").position = Vec3(50, 0, 50)  # bypass recursive translate

        r = v.validate(g, "compound_bug")
        self.assertIn(ErrorType.COMPOUND_PARTIAL, error_types(r))


# ---------------------------------------------------------------------------
# 5. Floor violations
# ---------------------------------------------------------------------------

class TestFloorViolations(unittest.TestCase):

    def test_object_on_floor_passes(self):
        g, v, t = fresh()
        t.create_floor()
        t.create_conveyor("c1", x=0, y=0, z=0, length=2.0, height=0.8)
        r = v.validate(g, "on_floor")
        self.assertNotIn(ErrorType.FLOOR_VIOLATION, error_types(r))

    def test_object_below_floor_detected(self):
        g, v, t = fresh()
        t.create_floor()
        g.add_object(make_conveyor("sinking", Vec3(0, -0.5, 0)))
        r = v.validate(g, "below_floor")
        self.assertIn(ErrorType.FLOOR_VIOLATION, error_types(r))

    def test_floor_violation_auto_snapped(self):
        g, v, t = fresh_repaired()
        t.create_floor()
        g.add_object(make_conveyor("sinking", Vec3(0, -0.5, 0)))
        r = v.validate(g, "floor_snap")
        self.assertEqual(r.repairs_applied, 1)
        self.assertGreaterEqual(g.get("sinking").position.y, 0.0)


# ---------------------------------------------------------------------------
# 6. Scene graph transforms
# ---------------------------------------------------------------------------

class TestSceneGraphTransforms(unittest.TestCase):

    def test_translate_moves_object_correctly(self):
        g = SceneGraph()
        obj = make_conveyor("c", Vec3(0, 0, 0))
        g.add_object(obj)
        g.translate_object("c", Vec3(3, 0, 1))
        c = g.get("c")
        self.assertAlmostEqual(c.position.x, 3.0, places=3)
        self.assertAlmostEqual(c.position.z, 1.0, places=3)

    def test_connector_world_position_updates_after_move(self):
        g = SceneGraph()
        c = make_conveyor("c", Vec3(0, 0, 0), length=2.0, height=0.8)
        g.add_object(c)
        out_before = c.connectors["output"].world_position(c)
        g.translate_object("c", Vec3(5, 0, 0))
        out_after = c.connectors["output"].world_position(c)
        self.assertAlmostEqual(out_after.x - out_before.x, 5.0, places=3)

    def test_surface_y_equals_position_y_plus_height(self):
        obj = make_conveyor("c", Vec3(0, 0.1, 0), height=0.8)
        self.assertAlmostEqual(obj.surface_y, 0.9, places=3)

    def test_align_connectors_sets_exact_world_position(self):
        g = SceneGraph()
        c1 = make_conveyor("c1", Vec3(0, 0, 0), length=2.0)
        c2 = make_conveyor("c2", Vec3(99, 0, 99), length=2.0)
        g.add_object(c1)
        g.add_object(c2)
        g.align_connectors("c2", "input", "c1", "output")
        wp_out = c1.connectors["output"].world_position(c1)
        wp_in  = c2.connectors["input"].world_position(c2)
        self.assertAlmostEqual(wp_out.distance_to(wp_in), 0.0, places=4)


# ---------------------------------------------------------------------------
# 7. Full integration: 3-conveyor scenario
# ---------------------------------------------------------------------------

class TestFullScenario(unittest.TestCase):

    def test_three_conveyor_line_passes_validation(self):
        g, v, t = fresh_repaired()
        t.create_floor()
        t.create_conveyor("c1", x=0,  y=0, z=0, length=2.0, height=0.8)
        t.create_conveyor("c2", x=99, y=0, z=99, length=2.0, height=0.8)
        t.create_conveyor("c3", x=99, y=0, z=99, length=2.0, height=0.8)
        t.align_connectors("c2", "input", "c1", "output")
        t.align_connectors("c3", "input", "c2", "output")
        t.create_part("box", x=0, y=0, z=0, size=0.3)
        t.place_part_on_conveyor("box", "c1")
        r = v.validate(g, "full_pass")
        self.assertTrue(r.passed)
        self.assertEqual(r.error_count, 0)

    def test_compound_group_move_preserves_relative_spacing(self):
        g, v, t = fresh_repaired()
        t.create_floor()
        t.create_conveyor("c1", x=0,  y=0, z=0, length=2.0, height=0.8)
        t.create_conveyor("c2", x=99, y=0, z=99, length=2.0, height=0.8)
        t.create_conveyor("c3", x=99, y=0, z=99, length=2.0, height=0.8)
        t.align_connectors("c2", "input", "c1", "output")
        t.align_connectors("c3", "input", "c2", "output")
        t.group_objects("c2", ["c3"])

        c2_x_before = g.get("c2").position.x
        c3_x_before = g.get("c3").position.x
        spacing_before = c3_x_before - c2_x_before

        t.move_object("c2", x=c2_x_before, y=0, z=0.5)

        spacing_after = g.get("c3").position.x - g.get("c2").position.x
        self.assertAlmostEqual(spacing_before, spacing_after, places=3,
                               msg="Relative spacing changed after group move")


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    loader  = unittest.TestLoader()
    suite   = loader.loadTestsFromModule(sys.modules[__name__])
    runner  = unittest.TextTestRunner(verbosity=2)
    result  = runner.run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)
