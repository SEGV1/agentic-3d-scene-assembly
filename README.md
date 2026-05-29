# Robust Agentic 3D Scene Assembly

A research prototype demonstrating how structured scaffolding — scene graphs, connector
constraints, and a validate-and-repair loop — makes an LLM agent dramatically more
reliable at 3D spatial assembly tasks.

## Problem

AI agents fail at 3D manipulation because they:
1. Guess absolute coordinates instead of using constraints
2. Have no feedback loop — errors compound silently across tool calls
3. Treat compound (grouped) objects inconsistently
4. Cannot distinguish meaningful spatial errors from noise

## Approach

```
User prompt
    │
    ▼
Agent (Claude) ── System prompt with 2D-first planning rules
    │
    ▼ tool calls
SceneTools ── Mock MCP-style API (create, align, group, move, validate)
    │
    ▼ every call
ValidationEngine ── Gap · Height · Rotation · Collision · Compound checks
    │
    ├─ error < threshold → auto-repair + log
    └─ error > threshold → structured error JSON fed back to agent
```

Key design decisions:

**2D-first planning**: The agent reasons in X/Z first; Y is derived from object
heights and surface constraints. This avoids the classic Z-axis confusion.

**Connector-based alignment**: Conveyors have named `input`/`output` anchor points.
`align_connectors("conv_2", "input", "conv_1", "output")` resolves position AND
rotation by constraint — the agent never needs to guess coordinates.

**Validate-and-repair after every tool call**: Small errors (< 5 cm) are silently
corrected and logged. Large errors are returned as structured JSON so the agent
can re-plan.

**Correct compound object handling**: `group_objects(parent, [children])` + move
the parent propagates transforms recursively — children always move with the group.

## Project structure

```
agent3d/
├── src/
│   ├── scene_graph.py        Core data structures (SceneObject, SceneGraph, Connector)
│   ├── validation_engine.py  Spatial checks + auto-repair (ValidationEngine)
│   ├── tools.py              Mock MCP tool API (SceneTools + Claude tool schemas)
│   └── agent.py              Claude agent loop, NaiveAgent vs StructuredAgent
├── demo/
│   └── run_demo.py           Full demo: builds scenario + comparison + renders
├── requirements.txt
└── README.md
```

## Setup

```bash
pip install -r requirements.txt
export ANTHROPIC_API_KEY=your_key_here
```

## Running

```bash
# Full agent comparison demo
python demo/run_demo.py

# Scene engine unit test (no API key needed)
python demo/run_demo.py --no-agent
```

## Validation report format

After every tool call:
```
[step03_create_conveyor_conv_2] PASS ✓  errors=1  warnings=0  repairs=1
  ✓ [height_mismatch] 'conv_2' surface_y=0.750m vs reference 0.800m (Δ=5.0cm)
    → adjusted y: 0.000 → 0.050m
```

Final summary table (NaiveAgent vs StructuredAgent):
```
METRIC                          NAIVE   STRUCTURED
Total errors found                  8            2
Auto-repairs applied                0            3
Tool calls used                    18           14
```

## Extending to a real industrial tool (E3D / MCP)

1. Replace `SceneTools` methods with MCP server calls to the real simulation API
2. The `SceneGraph` acts as a client-side shadow of the server state — sync after
   each call with a `get_scene_state` round-trip
3. Connector definitions come from the object library schema (conveyors, stations,
   etc. each define their anchor points)
4. The `ValidationEngine` runs client-side before committing changes — acts as a
   pre-flight check to avoid polluting simulation state with bad placements
5. Add undo support: the scene graph snapshot can be diffed and reverted

## Research findings

**Why naive agents fail**: Without structured feedback, errors compound. An agent
that places conveyor_2 1 cm off-axis will place conveyor_3 2 cm off, and by
conveyor_5 the line has drifted visibly. The agent cannot self-correct because it
has no spatial ground truth between tool calls.

**What the structured approach adds**:
- Connector constraints eliminate coordinate guessing (largest error source)
- Per-step validation provides ground truth after every mutation
- Auto-repair handles sensor noise / floating point drift silently
- Compound object grouping prevents the "partial transform" class of bugs entirely
