# Nonogram solver — make.fun nonogram-solver-01

Deterministic nonogram solver (plain JavaScript in `main.ts`, Node 22,
erasable-syntax TypeScript). Reads `$MAKEFUN_INPUT_DIR/<id>/puzzle.txt`
(default `/input`), writes `$MAKEFUN_OUTPUT_DIR/<id>/solution.txt`
(default `/output`): one line per row, `#` filled / `.` empty.

## Method

1. **Exact line solving** by dynamic programming: for every line, the set of
   block placements consistent with its clue and the cells known so far is
   computed exactly; a cell fixed in every placement is fixed. Rows and
   columns are iterated to a fixed point through a worklist.
2. **Probing** to a fixed point: every unknown cell is tried both ways with
   seeded propagation. A value that contradicts is ruled out; cells where
   both trials agree are fixed too. Both rules are sound, so the planted
   solution always survives.
3. **Depth-first search** with propagation: branch on a whole line's
   placements when the most-constrained line has few of them, otherwise on
   the cell whose fill-marginal over that line's placements is closest to
   one half (filled first, then empty).

## Budgeting

Work is budgeted by a count of line-solve calls (`WORK_BUDGET`, per puzzle),
never by the clock, so two executions write byte-identical outputs. A puzzle
that exhausts its budget — or where probing leaves more than half the cells
unknown, a regime no search can crack inside the wall — is answered with its
propagated partial grid, still in the stated format.

## Practice-set result

Score **600,000** on the kit practice set (i001–i006 solved, i007–i010
answered but unsolved), vs the house baseline line-guess 1.0.0 at 200,000.
Whole set runs in ~9 s on this machine; two runs are byte-identical.
