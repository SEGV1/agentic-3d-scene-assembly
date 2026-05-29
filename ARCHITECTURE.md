# Architecture & Research Notes
## Robust Agentic 3D Scene Assembly

---

## 1. Problem Decomposition — Why Agents Fail at 3D Manipulation

### Root cause: no shared spatial ground truth

When a naive LLM agent places a 3D object via tool calls, it operates
entirely from its language model's probabilistic sense of space. There is
no ground truth feedback between tool calls — the agent cannot "see" the
scene. Three structural failure modes follow from this:

**Failure mode A — Coordinate guessing compounds.**
A naive agent places `conv_2` at `x=2.0` because it knows `conv_1` has
`length=2.0`. But `conv_1`'s position.x was `0.0`, so `conv_1.output` is
at `x=1.0` (half-length from center). The agent is off by 1m and doesn't
know it. By `conv_3`, the error is 2m. This is the *cumulative drift*
problem.

**Failure mode B — Z-axis ambiguity.**
LLMs have no strong prior for Y=0 meaning "floor level." In our real agent
run, the naive agent placed `conv_2` at `x=2, y=0` — which happened to be
correct — but could just as easily have placed it at `y=0.8` (the surface
height it saw in the prior tool response). The Z axis (height) is
underspecified in language descriptions of 3D scenes.

**Failure mode C — Compound objects treated as independent.**
When the naive agent was asked to "move conv_2 and conv_3 as a group," it
first tried to create a non-existent group object (`group_conv_2_3`), then
fell back to grouping via `group_objects`. Even with correct grouping, the
agent did not know to re-align the group to `conv_1` after moving it —
because no rule in the naive prompt said moving breaks connections.

**Failure mode D — Silent error accumulation.**
Without per-step validation, a naive agent accumulates errors. Our
experiment showed: the naive agent completed all 14 tool calls without
noticing the 0.5m gap left by its compound move. The structured agent
detected the gap at step 12 and re-aligned at step 13 before finishing.

---

## 2. Architecture

```
┌─────────────────────────────────────────────────────────────┐
│  User / task specification                                   │
└───────────────────────────┬─────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────┐
│  Agent (Claude)                                             │
│  System prompt:                                             │
│    • 2D-first planning rule                                 │
│    • align_connectors-over-coordinates rule                 │
│    • validate_scene after every 2-3 calls rule              │
│    • re-align after group-move rule                         │
└─────────┬────────────────────────────────────┬──────────────┘
          │ tool calls                          │ tool results (JSON)
          ▼                                     │
┌──────────────────────────┐                   │
│  SceneTools (mock MCP)   │                   │
│  ─────────────────────── │                   │
│  create_floor            │                   │
│  create_conveyor         │                   │
│  create_part             │                   │
│  align_connectors  ◄─────┼── primary tool    │
│  move_object             │                   │
│  rotate_object           │                   │
│  group_objects           │                   │
│  place_part_on_conveyor  │                   │
│  validate_scene    ◄─────┼── explicit check  │
│  get_scene_state         │                   │
│  get_object_info         │                   │
└──────────┬───────────────┘                   │
           │ every call triggers                │
           ▼                                    │
┌──────────────────────────┐                   │
│  ValidationEngine        │                   │
│  ─────────────────────── │                   │
│  gap check               │  structured JSON  │
│  height check            │  result + issues ─┘
│  rotation check          │
│  collision check         │
│  compound check          │
│  floor violation check   │
│  ─────────────────────── │
│  auto-repair (< 5cm)     │
│  full audit log          │
└──────────┬───────────────┘
           │ reads/writes
           ▼
┌──────────────────────────┐
│  SceneGraph              │
│  ─────────────────────── │
│  objects: dict[id→obj]   │
│  connections: dict       │
│  ─────────────────────── │
│  align_connectors()      │  ← constraint solver
│  group_objects()         │  ← parent-child registry
│  _translate_recursive()  │  ← propagates to children
│  _rotate_recursive()     │  ← rotates around group pivot
└──────────────────────────┘
```

### Key design decisions

**2D-first planning.** The system prompt instructs the agent to plan the
`X/Z` footprint before setting any `Y` coordinates. `Y=0` is always floor
level; `Y = surface_y` is derived from object heights, never guessed. This
eliminates the Z-axis ambiguity failure mode entirely.

**Connector-based alignment.** Each conveyor has named `input` and
`output` anchor points in object-local space. `align_connectors` resolves
both position and rotation by constraint — it moves the source object so
its connector coincides exactly with the target connector, regardless of
where the source currently is. The agent never needs to know object
dimensions or compute offset math.

**Validate-and-repair loop.** `ValidationEngine.validate()` runs after
every tool call. Errors below 5 cm are silently repaired and logged. Errors
above threshold are returned in the tool result JSON so the agent can
see them in its context window and self-correct on the next turn.

**Compound object integrity.** `group_objects(parent, [children])` records
parent-child relationships in `SceneGraph`. All subsequent `move_object`
and `rotate_object` calls recurse into children automatically. The agent
only needs to think about the parent — children follow implicitly.

---

## 3. Results

### Real agent run (Claude Sonnet 4.6)

| Metric                    | Naive Agent | Structured Agent |
|---------------------------|-------------|-----------------|
| Errors detected           | 2           | 1               |
| Unrepaired errors (final) | 2           | 0               |
| Warnings                  | 0           | 2               |
| Auto-repairs applied      | 0           | 0               |
| Tool calls used           | 14          | 15              |
| Final validation          | **FAIL ✗**  | **PASS ✓**      |

### Key observations

The structured agent **re-aligned after the compound move** (step 13),
which is the direct result of the rule in the system prompt. The naive
agent never re-aligned — it saw the validation error at step 13 but had no
rule telling it what to do, so it ended with a broken connection.

The structured agent used **one extra tool call** (15 vs 14). This is
expected: the re-align call costs one turn but produces a passing scene.
Tool call efficiency is not the metric that matters here — spatial
correctness is.

The naive agent made **a failed group-object call** (step 9: tried to
create `group_conv_2_3` which doesn't exist) before recovering. This
pattern — trying an invalid operation then recovering — is characteristic
of unscaffolded LLM tool use.

### What still fails

Both agents independently called `get_object_info` before the compound
move to check coordinates. This is fine but indicates that even structured
agents benefit from explicit state-inspection tools.

Neither agent handled the case where `move_object` would create a gap
without being explicitly told the rule. The rule had to be hardcoded in
the system prompt. A more robust system would encode this as a constraint
in the tool itself (i.e., `move_object` on a grouped parent automatically
re-aligns declared connections after the move).

---

## 4. Validation Logic and Failure Analysis

### Per-step validation report structure

```
[step03_create_conveyor_conv_2] PASS ✓  errors=1  warnings=0  repairs=1
  ✓ [height_mismatch] 'conv_2' surface_y=0.750m vs reference 0.800m (Δ=5.0cm)
    → adjusted y: 0.000 → 0.050m
```

Each step record captures:
- Step label (action that triggered validation)
- Pass/fail status
- All issues with type, severity, measured value, tolerance
- Whether each issue was auto-repaired and the repair action taken

### Error taxonomy

| Error type         | Detection method                                         | Auto-repair?     |
|--------------------|----------------------------------------------------------|------------------|
| `gap_error`        | Distance between declared connector pair world positions | Yes, if < 5 cm   |
| `height_mismatch`  | `abs(obj.surface_y - reference_surface_y)`              | Yes, if < 10 cm  |
| `rotation_mismatch`| Dot product of world-space connector direction vectors   | No               |
| `collision`        | AABB intersection test (non-parent/child pairs)          | No               |
| `floor_violation`  | `obj.position.y < floor_y`                              | Yes (snap to 0)  |
| `compound_partial` | Child distance from parent > 3× parent bounding diagonal| No               |

### Test coverage

23 unit tests across 7 test classes cover every failure mode. Run:

```bash
python3 tests/test_validation.py
# Ran 23 tests in 0.008s — OK
```

---

## 5. Future Direction — Extending to E3D / Real MCP

### Immediate extensions (1-2 weeks)

**Replace mock tools with real MCP calls.** `SceneTools` methods currently
mutate a local `SceneGraph`. In a real integration, each method would:
1. Call the MCP server endpoint
2. Update the local shadow graph from the server response
3. Run `ValidationEngine.validate()` on the shadow

The shadow graph acts as a client-side cache and ground truth — it is
cheaper to validate locally than to round-trip every spatial query to the
server.

**Object library schema.** Industrial conveyors, stations, and test
fixtures each have fixed connector definitions. These should be loaded from
a schema file (JSON or YAML) and used to auto-generate `make_conveyor`-
style factory functions per object type. The agent never needs to know
object geometry — it just picks from the library and calls `align_connectors`.

### Medium-term (1-2 months)

**Constraint propagation in move.** Currently, moving a group breaks its
connection and requires a manual re-align. The better behavior: `move_object`
on a group parent should automatically re-satisfy all declared connections
involving that group. This turns the spatial system into a lightweight
constraint solver (similar to how CAD tools handle mates/constraints).

**Continuous validation loop.** In a real simulation, the scene evolves
at runtime (objects move on conveyors, collisions occur). The validation
engine should run as a background service checking spatial invariants
continuously, not just after agent tool calls.

**Multi-agent collaboration.** One agent handles layout (floor planning,
conveyor chaining); a second handles configuration (speeds, sensors,
triggers). The scene graph acts as the shared state layer between them.
The validation engine enforces that no agent can leave the scene in an
invalid state.

### Long-term

**Learned connector heuristics.** Fine-tune a small model on historical
scene assemblies to suggest likely `align_connectors` calls given the
current scene state. This replaces the explicit rule-based system prompt
with a learned spatial prior.

**Simulation-in-the-loop validation.** After assembly, run a short physics
simulation to verify that parts actually traverse the full conveyor line
without falling off or jamming. Use simulation pass/fail as an additional
validation signal fed back to the agent.
