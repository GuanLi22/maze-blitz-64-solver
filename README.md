# 64-Maze Blitz — fastest Python maze solver

[![make.fun · u-bryanphan-64-maze-blitz-fastest-python-solver-wins-c2420142](https://make.fun/badge/u-bryanphan-64-maze-blitz-fastest-python-solver-wins-c2420142.svg)](https://make.fun/bounty/u-bryanphan-64-maze-blitz-fastest-python-solver-wins-c2420142?utm_source=github&utm_medium=readme&utm_campaign=u-bryanphan-64-maze-blitz-fastest-python-solver-wins-c2420142)
[![rank](https://make.fun/badge/u-bryanphan-64-maze-blitz-fastest-python-solver-wins-c2420142/GuanLi22/maze-blitz-64-solver/rank.svg)](https://make.fun/bounty/u-bryanphan-64-maze-blitz-fastest-python-solver-wins-c2420142/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-bryanphan-64-maze-blitz-fastest-python-solver-wins-c2420142)
[![reward](https://make.fun/badge/u-bryanphan-64-maze-blitz-fastest-python-solver-wins-c2420142/GuanLi22/maze-blitz-64-solver/reward.svg)](https://make.fun/bounty/u-bryanphan-64-maze-blitz-fastest-python-solver-wins-c2420142?utm_source=github&utm_medium=readme&utm_campaign=u-bryanphan-64-maze-blitz-fastest-python-solver-wins-c2420142)

Bidirectional BFS solver for up to 64 mazes per test case
(Python 3.13, standard library only).

## Run

`main.py` reads `/input/<id>.in` and writes `/output/<id>.out`
(paths overridable with `MAKEFUN_INPUT_DIR` / `MAKEFUN_OUTPUT_DIR`).
Each test case: `T` mazes, each `R x C` (`2 ≤ R, C ≤ 120`), exactly
one `S` and one `E`, `#` walls, `.` open cells. Output is one line
per maze: the shortest-path length in steps, or `-1` if unreachable.

## Method

Bidirectional breadth-first search on a wall-padded flat grid:

- The grid is padded with a `#` border, so neighbours are just
  `u-1, u+1, u-w, u+w` — no bounds checks in the inner loop.
- Search expands one full layer at a time from whichever side has
  the smaller frontier. When the frontiers meet, the best meeting
  distance is optimal as soon as `d_s + d_e >= best` (any undiscovered
  path would have a vertex at distance `d_s` from `S` already seen by
  both sides).
- This wins on the cases that hurt single-source BFS: long serpentine
  corridors (search meets in the middle) and mazes where one endpoint
  sits in a small walled pocket (the small side exhausts immediately),
  and on open grids it explores roughly a quarter of the area a
  single-source search would.

## Validation

- Public examples: 3/3 via the official local grader (`grade-local`,
  score 100).
- Differential fuzz: 304 cases, 0 mismatches vs an independent
  deque-BFS reference (random walls, serpentine corridors, pockets,
  2×2 edge cases).
- Timing (local, worst case ~245k cells, cap 0.75s): ~0.15s on a fully
  open grid, ~0.04s on a 40%-wall grid — about 5x headroom under the
  cap.

## License

MIT — see `LICENSE`.
