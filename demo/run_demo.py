"""
run_demo.py
-----------
Full demonstration of the 3D scene assembly system.

Modes:
  python run_demo.py              # mock runs (no API key needed) + renders
  python run_demo.py --agent      # real Claude agent runs (needs ANTHROPIC_API_KEY)
  python run_demo.py --no-render  # text output only

Outputs (written to outputs/):
  naive_scene.png         Rendered naive agent result (with visible errors)
  structured_scene.png    Rendered structured agent result (clean)
  comparison.png          Side-by-side comparison
  validation_report.txt   Full audit log
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

# ── Path setup ───────────────────────────────────────────────────────────────
REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR   = REPO_ROOT / "src"
OUT_DIR   = REPO_ROOT / "outputs"
sys.path.insert(0, str(SRC_DIR))
OUT_DIR.mkdir(exist_ok=True)

from scene_graph import SceneGraph, Vec3, make_conveyor, make_floor, make_part
from validation_engine import ValidationEngine, ValidationReport
from tools import SceneTools
from visualizer import render_scene, render_comparison


# ---------------------------------------------------------------------------
# Mock scene builders (no API key required)
# Simulate what each agent would produce, to demonstrate the comparison.
# ---------------------------------------------------------------------------

def build_naive_scene() -> tuple[SceneGraph, ValidationReport]:
    """
    Simulate a naive agent:
    - Places conv_2 at guessed coordinates (1cm gap left)
    - Gets conv_3 rotation wrong (5° off)
    - Moves compound object by translating children individually
      (classic partial-transform bug: conv_2 moved, conv_3 left behind)
    - Height mismatch on conv_3 (2cm too low, not caught)
    """
    graph     = SceneGraph()
    validator = ValidationEngine(auto_repair=False)   # no auto-repair: show raw errors
    tools     = SceneTools(graph, validator)

    tools.create_floor()
    tools.create_conveyor("conv_1", x=0.0,  y=0.0, z=0.0, length=2.0, height=0.8)

    # Naive: guesses conv_2 position manually — 8cm gap left, slightly off-axis
    tools.create_conveyor("conv_2", x=2.08, y=0.0, z=0.04, length=2.0, height=0.8)

    # Naive: guesses conv_3 — 5° rotation error, 2cm height mismatch
    tools.create_conveyor("conv_3", x=4.08, y=0.0, z=0.04, length=2.0,
                           height=0.78, rotation_y_deg=5.0)

    # Register connections so the validator knows which pairs to check
    # (the naive agent still calls align — it just uses wrong reference frames)
    graph._connections[("conv_1", "output")] = ("conv_2", "input")
    graph._connections[("conv_2", "input")]  = ("conv_1", "output")
    graph._connections[("conv_2", "output")] = ("conv_3", "input")
    graph._connections[("conv_3", "input")]  = ("conv_2", "output")

    tools.create_part("box_1", x=0.0, y=0.8, z=0.0, size=0.3)

    # Naive compound op: moves conv_2 only (WRONG — should move group)
    c2 = graph.get("conv_2")
    tools.move_object("conv_2", x=c2.position.x,
                                 y=c2.position.y,
                                 z=c2.position.z + 0.5)
    # conv_3 is NOT moved — left behind. This is the compound failure mode.

    final_report = validator.validate(graph, step_label="final")
    return graph, final_report


def build_structured_scene() -> tuple[SceneGraph, ValidationReport]:
    """
    Simulate the structured agent:
    - Uses align_connectors for all chaining
    - Validates after each section
    - Groups before compound move
    All errors auto-repaired; final scene passes.
    """
    graph     = SceneGraph()
    validator = ValidationEngine(auto_repair=True)
    tools     = SceneTools(graph, validator)

    tools.create_floor()
    tools.create_conveyor("conv_1", x=0.0, y=0.0, z=0.0, length=2.0, height=0.8)

    # Height mismatch introduced (the kind an LLM might produce) — auto-repaired
    tools.create_conveyor("conv_2", x=99.0, y=0.0, z=99.0, length=2.0, height=0.75)
    tools.align_connectors("conv_2", "input", "conv_1", "output")

    tools.create_conveyor("conv_3", x=99.0, y=0.0, z=99.0, length=2.0, height=0.8)
    tools.align_connectors("conv_3", "input", "conv_2", "output")

    tools.create_part("box_1", x=0, y=0, z=0, size=0.3)
    tools.place_part_on_conveyor("box_1", "conv_1")

    # Correct compound op: group first, then move parent
    tools.group_objects("conv_2", ["conv_3"])
    c2 = graph.get("conv_2")
    tools.move_object("conv_2", x=c2.position.x,
                                 y=c2.position.y,
                                 z=c2.position.z + 0.5)
    # Re-align after group move
    tools.align_connectors("conv_2", "input", "conv_1", "output")

    final_report = validator.validate(graph, step_label="final")
    return graph, final_report


# ---------------------------------------------------------------------------
# Comparison table
# ---------------------------------------------------------------------------

def print_comparison(
    naive_graph:      SceneGraph,
    naive_report:     ValidationReport,
    struct_graph:     SceneGraph,
    struct_report:    ValidationReport,
    naive_hist:       list,
    struct_hist:      list,
) -> str:
    def _totals(hist):
        return {
            "errors":   sum(r.error_count    for r in hist),
            "warnings": sum(r.warning_count  for r in hist),
            "repairs":  sum(r.repairs_applied for r in hist),
            "unrepaired": sum(
                1 for r in hist
                for i in r.issues
                if i.severity.name == "ERROR" and not i.repaired
            ),
        }

    nt = _totals(naive_hist)
    st = _totals(struct_hist)

    rows = [
        ("Errors detected",           nt["errors"],     st["errors"]),
        ("Unrepaired errors (final)",  nt["unrepaired"], st["unrepaired"]),
        ("Warnings",                   nt["warnings"],   st["warnings"]),
        ("Auto-repairs applied",       nt["repairs"],    st["repairs"]),
        ("Objects in scene",
         len(naive_graph.all_objects()),
         len(struct_graph.all_objects())),
        ("Final validation",
         "FAIL ✗" if not naive_report.passed else "PASS ✓",
         "FAIL ✗" if not struct_report.passed else "PASS ✓"),
    ]

    W = 58
    lines = [
        "=" * W,
        f"{'METRIC':<32} {'NAIVE':>10} {'STRUCTURED':>12}",
        "=" * W,
    ]
    for label, nv, sv in rows:
        lines.append(f"  {label:<30} {str(nv):>10} {str(sv):>12}")
    lines.append("=" * W)
    out = "\n".join(lines)
    print(out)
    return out


# ---------------------------------------------------------------------------
# Real agent run (requires ANTHROPIC_API_KEY)
# ---------------------------------------------------------------------------

def run_real_agents(task: str) -> tuple:
    from agent import NaiveAgent, StructuredAgent
    print("\n[INFO] Running NaiveAgent (baseline)...")
    naive_run = NaiveAgent().run(task)
    print("\n[INFO] Running StructuredAgent (proposed)...")
    struct_run = StructuredAgent().run(task)
    return naive_run, struct_run


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

TASK = (
    "Build a 3-conveyor industrial line: floor + 3 conveyors connected end-to-end "
    "so a part can move from conv_1 → conv_2 → conv_3. "
    "Place a box part on conv_1. "
    "Then group conv_2 and conv_3 and move the group 0.5m in the Z direction "
    "to demonstrate correct compound object handling."
)


def main() -> None:
    parser = argparse.ArgumentParser(description="3D Agent Scene Assembly Demo")
    parser.add_argument("--agent",     action="store_true",
                        help="Run real Claude agents (needs ANTHROPIC_API_KEY)")
    parser.add_argument("--no-render", action="store_true",
                        help="Skip rendering, text output only")
    args = parser.parse_args()

    print("\n" + "=" * 60)
    print("  ROBUST AGENTIC 3D SCENE ASSEMBLY — DEMO")
    print("=" * 60)

    if args.agent:
        if not os.environ.get("ANTHROPIC_API_KEY"):
            print("[ERROR] ANTHROPIC_API_KEY not set. Run without --agent for mock demo.")
            sys.exit(1)
        naive_run, struct_run = run_real_agents(TASK)
        naive_graph,   naive_hist   = naive_run.graph,  naive_run.full_history
        struct_graph,  struct_hist  = struct_run.graph, struct_run.full_history
        naive_report  = naive_hist[-1]  if naive_hist  else ValidationReport("none")
        struct_report = struct_hist[-1] if struct_hist else ValidationReport("none")
    else:
        print("\n[MODE] Mock demo — building scenes programmatically (no API key needed)")
        print("       Use --agent to run real Claude agents.\n")
        t0 = time.time()
        naive_graph,  naive_report  = build_naive_scene()
        struct_graph, struct_report = build_structured_scene()
        naive_hist  = [naive_report]
        struct_hist = [struct_report]
        print(f"[INFO] Scenes built in {time.time()-t0:.2f}s")

    # ── Print per-scene reports ───────────────────────────────────────────
    print("\n─── NAIVE AGENT VALIDATION ───")
    print(naive_report.summary())

    print("\n─── STRUCTURED AGENT VALIDATION ───")
    print(struct_report.summary())

    # ── Comparison table ─────────────────────────────────────────────────
    print("\n─── COMPARISON TABLE ───")
    table_str = print_comparison(
        naive_graph, naive_report,
        struct_graph, struct_report,
        naive_hist, struct_hist,
    )

    # ── Write text report ─────────────────────────────────────────────────
    report_path = OUT_DIR / "validation_report.txt"
    with open(report_path, "w") as f:
        f.write("NAIVE AGENT VALIDATION\n")
        f.write(naive_report.summary() + "\n\n")
        f.write("STRUCTURED AGENT VALIDATION\n")
        f.write(struct_report.summary() + "\n\n")
        f.write("COMPARISON TABLE\n")
        f.write(table_str + "\n")
    print(f"\n[OUT] Report saved to {report_path}")

    # ── Render scenes ─────────────────────────────────────────────────────
    if not args.no_render:
        print("\n[INFO] Rendering scenes...")

        p1 = render_scene(
            naive_graph,
            title="Naive Agent — 3-Conveyor Assembly",
            validation_report=naive_report,
            output_path=str(OUT_DIR / "naive_scene.png"),
        )
        print(f"[OUT] {p1}")

        p2 = render_scene(
            struct_graph,
            title="Structured Agent — 3-Conveyor Assembly",
            validation_report=struct_report,
            output_path=str(OUT_DIR / "structured_scene.png"),
        )
        print(f"[OUT] {p2}")

        p3 = render_comparison(
            naive_graph,   naive_report,
            struct_graph,  struct_report,
            output_path=str(OUT_DIR / "comparison.png"),
        )
        print(f"[OUT] {p3}")

    print("\n[DONE] Demo complete.")
    print(f"       Outputs in: {OUT_DIR}/\n")


if __name__ == "__main__":
    main()
