"""
agent.py
--------
Claude-powered agent loop for 3D scene assembly.

Two agent modes for baseline comparison:
  - NaiveAgent:      raw LLM tool calls, no structured scaffolding
  - StructuredAgent: 2D-first planning, connector constraints, validate-and-repair

The gap in their error rates is the core research result of this project.
"""

from __future__ import annotations

import json
import os
import time
from typing import Any, Dict, List, Optional

import anthropic

from scene_graph import SceneGraph
from tools import SceneTools, TOOL_SCHEMAS
from validation_engine import ValidationEngine


# ---------------------------------------------------------------------------
# Shared system prompt components
# ---------------------------------------------------------------------------

SCENARIO_DESCRIPTION = """
You are controlling a 3D industrial simulation scene.

SCENE GOAL:
  1. Create a factory floor (base plane)
  2. Place THREE conveyors in a straight line, spatially connected end-to-end
     so a product could plausibly move from conveyor_1 → conveyor_2 → conveyor_3
  3. Place ONE box/part on the first conveyor
  4. Group conveyor_2 and conveyor_3 together, then move the group 0.5m forward (+Z)
     to demonstrate correct compound object handling

CONVEYOR SPECS:
  - Length: 2.0m, Width: 0.6m, Height: 0.8m
  - All conveyors must be at the same surface height
  - Conveyors must be spatially connected (gap < 5cm between end connectors)
"""

NAIVE_SYSTEM_PROMPT = SCENARIO_DESCRIPTION + """
Use the available tools to build this scene. Place objects using x/y/z coordinates.
"""

STRUCTURED_SYSTEM_PROMPT = SCENARIO_DESCRIPTION + """
PLANNING RULES — follow these strictly:

1. 2D-FIRST PLANNING
   Plan the X/Z layout on paper before any tool calls.
   Y is always 0 (floor level) unless the object floats above another surface.
   Think: "conveyor_1 starts at x=0, conveyor_2 starts at x=2, conveyor_3 at x=4"

2. USE align_connectors FOR CHAINING — NEVER GUESS COORDINATES
   After placing conveyor_1, connect conveyor_2 by calling:
     align_connectors(source_id="conveyor_2", source_connector="input",
                      target_id="conveyor_1", target_connector="output")
   This handles both position AND rotation automatically.

3. CHECK VALIDATION AFTER EACH SECTION
   After every 2-3 tool calls, call validate_scene().
   If you see errors with repaired=false, fix them before continuing.
   If you see repaired=true, acknowledge the repair but continue.

4. COMPOUND OBJECTS: USE group_objects THEN MOVE THE PARENT
   Wrong:  move_object("conveyor_2", ...); move_object("conveyor_3", ...)
   Right:  group_objects("conveyor_2", ["conveyor_3"])
           move_object("conveyor_2", ...)   ← children move automatically

5. AFTER A GROUP MOVE — ALWAYS RE-ALIGN
   Moving a group breaks its connection to the previous conveyor.
   After any move_object call on a group parent, you MUST call:
     align_connectors(group_parent, "input", previous_conveyor, "output")
   to restore the connection. Then call validate_scene to confirm.

6. TOOL CALL ORDER
   create_floor → create conveyors (position first one only) →
   align_connectors for each subsequent conveyor →
   validate_scene (check mid-task) →
   create_part → place_part_on_conveyor →
   group_objects → move group → align_connectors (re-snap after move) → validate_scene
"""


# ---------------------------------------------------------------------------
# Agent base class
# ---------------------------------------------------------------------------

class AgentBase:

    def __init__(
        self,
        name: str,
        system_prompt: str,
        model: str = "claude-sonnet-4-6",
        max_tool_calls: int = 30,
    ) -> None:
        self.name           = name
        self.system_prompt  = system_prompt
        self.model          = model
        self.max_tool_calls = max_tool_calls
        self.client         = anthropic.Anthropic()

        # Fresh graph + tools for each agent run
        self.graph     = SceneGraph()
        self.validator = ValidationEngine(auto_repair=True)
        self.tools     = SceneTools(self.graph, self.validator)

        self._tool_call_count = 0
        self._conversation: List[Dict] = []

    def _dispatch_tool(self, tool_name: str, tool_input: Dict) -> str:
        """Route a tool call to the SceneTools instance and return JSON string."""
        method = getattr(self.tools, tool_name, None)
        if method is None:
            return json.dumps({"success": False, "error": f"Unknown tool: {tool_name}"})
        try:
            result = method(**tool_input)
        except TypeError as e:
            result = {"success": False, "error": f"Bad arguments for {tool_name}: {e}"}
        return json.dumps(result, default=str)

    def run(self, task: str) -> "AgentRun":
        """Execute the full agent loop and return a run summary."""
        start_time = time.time()
        self._conversation = [{"role": "user", "content": task}]

        print(f"\n{'='*60}")
        print(f"AGENT: {self.name}")
        print(f"{'='*60}")

        while self._tool_call_count < self.max_tool_calls:
            response = self.client.messages.create(
                model=self.model,
                max_tokens=4096,
                system=self.system_prompt,
                tools=TOOL_SCHEMAS,
                messages=self._conversation,
            )

            # Collect assistant turn
            self._conversation.append({"role": "assistant", "content": response.content})

            if response.stop_reason == "end_turn":
                # Agent decided it's done
                final_text = next(
                    (b.text for b in response.content if hasattr(b, "text")), ""
                )
                print(f"[DONE] Agent finished: {final_text[:200]}")
                break

            if response.stop_reason != "tool_use":
                print(f"[STOP] Unexpected stop reason: {response.stop_reason}")
                break

            # Process all tool calls in this turn
            tool_results = []
            for block in response.content:
                if block.type != "tool_use":
                    continue

                self._tool_call_count += 1
                print(
                    f"[TOOL {self._tool_call_count:02d}] {block.name}"
                    f"({json.dumps(block.input, default=str)[:120]})"
                )

                result_str = self._dispatch_tool(block.name, block.input)
                result_obj = json.loads(result_str)

                # Print validation outcome inline
                if "validation" in result_obj:
                    v = result_obj["validation"]
                    status = "✓" if v["passed"] else "✗"
                    print(
                        f"         {status} validation: "
                        f"errors={v['errors']} warnings={v['warnings']} repairs={v['repairs']}"
                    )

                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": result_str,
                })

            self._conversation.append({"role": "user", "content": tool_results})

        elapsed = time.time() - start_time
        final_report = self.validator.full_report()
        return AgentRun(
            agent_name     = self.name,
            graph          = self.graph,
            tool_calls     = self._tool_call_count,
            elapsed_s      = elapsed,
            validation_log = final_report,
            full_history   = self.validator._full_history,
        )


# ---------------------------------------------------------------------------
# Concrete agents
# ---------------------------------------------------------------------------

class NaiveAgent(AgentBase):
    """
    Baseline: standard LLM with tools but no spatial scaffolding.
    Represents the typical "just add tools" approach.
    """
    def __init__(self) -> None:
        super().__init__(
            name="NaiveAgent (baseline)",
            system_prompt=NAIVE_SYSTEM_PROMPT,
        )


class StructuredAgent(AgentBase):
    """
    Research contribution: 2D-first planning + connector constraints + validate-and-repair.
    """
    def __init__(self) -> None:
        super().__init__(
            name="StructuredAgent (proposed)",
            system_prompt=STRUCTURED_SYSTEM_PROMPT,
        )


# ---------------------------------------------------------------------------
# Run result
# ---------------------------------------------------------------------------

from dataclasses import dataclass


@dataclass
class AgentRun:
    agent_name:     str
    graph:          SceneGraph
    tool_calls:     int
    elapsed_s:      float
    validation_log: str
    full_history:   list

    def print_summary(self) -> None:
        total_errors   = sum(r.error_count   for r in self.full_history)
        total_warnings = sum(r.warning_count for r in self.full_history)
        total_repairs  = sum(r.repairs_applied for r in self.full_history)
        unrepaired     = sum(
            1 for r in self.full_history
            for i in r.issues
            if i.severity.name == "ERROR" and not i.repaired
        )

        print(f"\n{'─'*50}")
        print(f"RESULTS: {self.agent_name}")
        print(f"{'─'*50}")
        print(f"  Tool calls made    : {self.tool_calls}")
        print(f"  Elapsed time       : {self.elapsed_s:.1f}s")
        print(f"  Total errors found : {total_errors}")
        print(f"  Unrepaired errors  : {unrepaired}")
        print(f"  Warnings           : {total_warnings}")
        print(f"  Auto-repairs       : {total_repairs}")
        print(f"  Objects in scene   : {len(self.graph.all_objects())}")
        print()


def compare_agents(task: str) -> None:
    """
    Run both agents on the same task and print a comparison table.
    This is the core experiment for the baseline comparison deliverable.
    """
    naive_run      = NaiveAgent().run(task)
    structured_run = StructuredAgent().run(task)

    naive_run.print_summary()
    structured_run.print_summary()

    def _count(run, attr):
        return sum(getattr(r, attr) for r in run.full_history)

    print("\n" + "=" * 55)
    print(f"{'METRIC':<30} {'NAIVE':>10} {'STRUCTURED':>12}")
    print("=" * 55)
    rows = [
        ("Total errors found",    _count(naive_run, "error_count"),     _count(structured_run, "error_count")),
        ("Auto-repairs applied",  _count(naive_run, "repairs_applied"), _count(structured_run, "repairs_applied")),
        ("Tool calls used",       naive_run.tool_calls,                  structured_run.tool_calls),
        ("Final objects in scene",len(naive_run.graph.all_objects()),    len(structured_run.graph.all_objects())),
    ]
    for label, naive_val, struct_val in rows:
        print(f"  {label:<28} {str(naive_val):>10} {str(struct_val):>12}")
    print("=" * 55)
