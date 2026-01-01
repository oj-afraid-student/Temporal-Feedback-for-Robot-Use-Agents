# IEEF | Anonymous review repository

Implementation and replay data for *IEEF: Temporal Feedback for Robot-Use Agents Through Execution Reports and Gripper Events*.

## Reproduce the reported statistics

Use Python 3.9 or later from the repository root. These commands use only the standard library. No network, simulator, GPU or credentials are needed.

    python analysis.py
    python coverage.py

The first script reports, in order, transition count, openings, capped motions, their intersection, midpoint matches, matches within one decision, and openings at 0.20. Expected totals are 784, 73, 124, 7, 12, 39 and 71. The 100-phase sweep gives a mean of 12.37 and a range of 7 to 17. The second script reports full-execution openings and total openings, with 66/73 at 0.15 and 64/71 at 0.20.

* audit.csv contains task-level totals for both harnesses. Divide each score sum by eight for the mean. The event columns count offline threshold crossings. The log_lines column counts actual recorded reminders.
* pairs.csv contains the 784 adjacent observation pairs in the IEEF trials. Each row aligns planned and applied controls with the largest signed change in opening across the two hands. Terminal decisions have no following observation.
* The optional --extract mode needs the original simulator logs in a sibling trajectories directory. The provided CSV files suffice for offline replay. They do not allow regeneration of raw trajectories.

## Implementation

The TemporalEEF directory is the implementation package for IEEF. Its runtime import path is retained for compatibility. See [setup and external requirements](TemporalEEF/README.md). The adapter depends on the upstream Direct EEF harness, RoboDojo, Isaac, Depth Pro and model access. These dependencies, raw transcripts, model weights and account details are excluded.

The decision loop lives in TemporalEEF/control. Execution reports are produced in execution.py and opening reminders in feedback.py. The vision, telemetry and simulation modules supply aligned observations. Full simulation requires a separate installation. The source snapshot documents the implementation and does not establish a byte-identical historical runtime.

## Scope

The two harnesses each ran once on eight paired tasks. The timing comparison replays fixed IEEF observations. Neither the reported score differences nor the timing comparison isolates the causal effect of individual components. Upstream licensing notices are retained in the implementation directory.
