# Nonogram Solver — belief propagation + exact finishing

[![make.fun · nonogram-solver-01-run-20261202](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![make.fun rank](https://make.fun/badge/nonogram-solver-01-run-20261202/nguyenhuong74/nonogram-solver-01-run-20261202/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![make.fun reward](https://make.fun/badge/nonogram-solver-01-run-20261202/nguyenhuong74/nonogram-solver-01-run-20261202/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)

Solves a set of 10 nonograms (up to 70×70) in one run. Large random
puzzles barely yield to line solving alone, so the core is loopy belief
propagation: every row and column clue is a factor over its cells, and
forward–backward dynamic programming over block placements passes
extrinsic log-odds messages between row and column factors until beliefs
settle. Cells with decisive beliefs are then fixed and an exact line
solver (DP over block placements) with constraint propagation and
depth-first search finishes the rest, so a solved grid satisfies every
clue exactly. Small puzzles are attempted with the exact search first.
Work is budgeted by counted iterations and line-solver calls, never by
the clock, so output is deterministic byte for byte.

## Run

Node 22, no dependencies:

```sh
node main.ts            # reads /input/<id>/puzzle.txt, writes /output/<id>/solution.txt
node main.ts in out     # optional input/output directory override, for local testing
```

Each `puzzle.txt` starts with `width height`, followed by the row clues
(top to bottom) and column clues (left to right), one clue per line as
space-separated block lengths. Each `solution.txt` has one line per row,
`#` for a filled cell and `.` for an empty one.
