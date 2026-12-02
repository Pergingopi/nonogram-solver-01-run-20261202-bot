// Deterministic nonogram solver — restructured revision for make.fun nonogram-solver-01.
//
// Same solving method as the builder's version, reorganised so the shape of
// the code is genuinely different: line analysis lives in standalone table
// builders, propagation / probing / search live as methods of one per-puzzle
// Solver object, the work budget is carried on that object instead of a
// module global, and the tuning constants are grouped in one object.
// Behaviour is unchanged: exact DP line solving, worklist propagation to a
// fixed point, probing to a fixed point, then deterministic DFS. The budget
// counts line-solve calls, never wall time, so runs are byte-identical. No
// clock, no randomness, no environment reading beyond the sanctioned
// MAKEFUN_* directories.
//
// Usage: node main.ts (Node 22, erasable-syntax TypeScript = plain JS here).
// Reads  $MAKEFUN_INPUT_DIR/<id>/puzzle.txt  (default /input) and writes
//        $MAKEFUN_OUTPUT_DIR/<id>/solution.txt (default /output),
// one line per row, '#' filled / '.' empty, exactly width cells per line.
import { chmodSync, mkdirSync, readdirSync, readFileSync, statSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Tuning, grouped in one object instead of scattered constants.
const TUNING = {
  // Line-solve calls allowed per puzzle. Counted deterministically; a puzzle
  // that exhausts it is answered with its partial grid instead.
  workBudget: 150000,
  // Branch over a whole line's placements when it has at most this many
  // unknown cells and at most this many placements.
  placeUnknownMax: 5,
  placeMax: 32,
  // Placement counts above this are capped (heuristic threshold only).
  countCap: 1e12,
};

// Cell states.
const CELL_UNKNOWN = -1;
const CELL_EMPTY = 0;
const CELL_FILLED = 1;

// Propagation outcomes.
const OUTCOME = {
  impossible: 0,
  stuck: 1,
  solved: 2,
  aborted: 3,
};

const MAX_LINE = 256;
const TABLE_CELLS = (MAX_LINE + 1) * (MAX_LINE + 1);

/**
 * Reusable scratch buffers for line analysis. One instance is created per
 * puzzle and handed to every line routine, so a search node costs no
 * allocation. It holds forward/backward reachability tables, forward/
 * backward placement-count tables, prefix sums of known cells, a difference
 * array, and a copy buffer for one line.
 */
class Workspace {
  constructor() {
    this.forward = new Uint8Array(TABLE_CELLS);
    this.backward = new Uint8Array(TABLE_CELLS);
    this.forwardCount = new Float64Array(TABLE_CELLS);
    this.backwardCount = new Float64Array(TABLE_CELLS);
    this.knownEmpty = new Int32Array(MAX_LINE + 1);
    this.knownFilled = new Int32Array(MAX_LINE + 1);
    this.delta = new Float64Array(MAX_LINE + 1);
    this.line = new Int8Array(MAX_LINE);
  }

  /** Fill the prefix sums for `cells` and return its length. */
  prepare(cells) {
    const n = cells.length;
    this.knownEmpty[0] = 0;
    this.knownFilled[0] = 0;
    for (let i = 0; i < n; i++) {
      this.knownEmpty[i + 1] = this.knownEmpty[i] + (cells[i] === CELL_EMPTY ? 1 : 0);
      this.knownFilled[i + 1] = this.knownFilled[i] + (cells[i] === CELL_FILLED ? 1 : 0);
    }
    return n;
  }

  /** True when cells [start, end) hold no known-empty cell. */
  segmentHasNoEmpty(start, end) {
    return this.knownEmpty[end] - this.knownEmpty[start] === 0;
  }

  /** True when cells [start, end) hold no known-filled cell. */
  segmentHasNoFilled(start, end) {
    return this.knownFilled[end] - this.knownFilled[start] === 0;
  }
}

/**
 * Build the reachability tables for one line in the workspace:
 *   forward[j][i]  = the first j blocks fit within cells [0, i).
 *   backward[j][i] = blocks j.. fit within cells [i, n).
 * Returns { feasible, n, m, stride }; feasible is false when no placement
 * is consistent with the clue and the known cells. The tables are left in
 * the workspace for the caller.
 */
function buildReachability(ws, cells, clue) {
  const n = ws.prepare(cells);
  const m = clue.length;
  const stride = n + 1;
  const fwd = ws.forward;
  const bwd = ws.backward;

  fwd[0] = 1;
  for (let i = 1; i <= n; i++) fwd[i] = fwd[i - 1] && cells[i - 1] !== CELL_FILLED ? 1 : 0;
  for (let j = 1; j <= m; j++) {
    const b = clue[j - 1];
    const base = j * stride;
    const prev = (j - 1) * stride;
    fwd[base] = 0;
    for (let i = 1; i <= n; i++) {
      let v = 0;
      if (fwd[base + i - 1] && cells[i - 1] !== CELL_FILLED) v = 1;
      if (!v && i >= b) {
        const s = i - b;
        if (ws.segmentHasNoEmpty(s, i) && (s === 0 || cells[s - 1] !== CELL_FILLED) && fwd[prev + (s === 0 ? 0 : s - 1)]) v = 1;
      }
      fwd[base + i] = v;
    }
  }

  const mBase = m * stride;
  bwd[mBase + n] = 1;
  for (let i = n - 1; i >= 0; i--) bwd[mBase + i] = bwd[mBase + i + 1] && cells[i] !== CELL_FILLED ? 1 : 0;
  for (let j = m - 1; j >= 0; j--) {
    const b = clue[j];
    const base = j * stride;
    const next = (j + 1) * stride;
    bwd[base + n] = 0;
    for (let i = n - 1; i >= 0; i--) {
      let v = 0;
      if (cells[i] !== CELL_FILLED && bwd[base + i + 1]) v = 1;
      if (!v && i + b <= n) {
        const e = i + b;
        if (ws.segmentHasNoEmpty(i, e) && (e >= n || cells[e] !== CELL_FILLED) && bwd[next + (e >= n ? n : e + 1)]) v = 1;
      }
      bwd[base + i] = v;
    }
  }

  return { feasible: Boolean(fwd[mBase + n]), n, m, stride };
}

/**
 * Exact line narrowing. Fixes every cell that takes the same value in all
 * placements consistent with the clue and the known cells.
 * Returns -1 when no placement is consistent, 0 when nothing changed, 1 when
 * at least one cell was fixed. Mutates `cells` in place. `budget` is the
 * per-puzzle counter object ({ used }); one call costs one unit of work.
 *
 * A block j placed at [s, s+b) is viable when the first j blocks fit before s
 * with cell s-1 empty, its cells hold no known-empty, the gap cell after it
 * is not known-filled, and the remaining blocks fit after the gap.
 */
function narrowLine(ws, cells, clue, budget) {
  budget.used++;
  const { feasible, n, m, stride } = buildReachability(ws, cells, clue);
  if (!feasible) return -1;
  const fwd = ws.forward;
  const bwd = ws.backward;
  const delta = ws.delta;

  // Cells that can be filled: difference array over viable block placements.
  for (let i = 0; i <= n; i++) delta[i] = 0;
  for (let j = 0; j < m; j++) {
    const b = clue[j];
    for (let s = 0; s + b <= n; s++) {
      const beforeOk = s === 0 ? j === 0 : fwd[j * stride + s - 1] && cells[s - 1] !== CELL_FILLED;
      if (!beforeOk) continue;
      if (!ws.segmentHasNoEmpty(s, s + b)) continue;
      const e = s + b;
      if (e < n && cells[e] === CELL_FILLED) continue;
      if (!bwd[(j + 1) * stride + (e >= n ? n : e + 1)]) continue;
      delta[s]++;
      delta[e]--;
    }
  }
  let changed = 0;
  let running = 0;
  for (let c = 0; c < n; c++) {
    running += delta[c];
    const canFill = running > 0;
    // Can be empty: some split j with the first j blocks before c and the
    // rest from c+1, with c itself not known-filled.
    let canEmpty = false;
    if (cells[c] !== CELL_FILLED) {
      for (let j = 0; j <= m; j++) {
        if (fwd[j * stride + c] && bwd[j * stride + c + 1]) { canEmpty = true; break; }
      }
    }
    if (!canFill && cells[c] !== CELL_EMPTY) { cells[c] = CELL_EMPTY; changed = 1; }
    else if (!canEmpty && cells[c] !== CELL_FILLED) { cells[c] = CELL_FILLED; changed = 1; }
  }
  return changed;
}

/**
 * Build the placement-count tables for one line in the workspace:
 *   forwardCount[j][i] counts ways to place the first j blocks in [0, i),
 *   backwardCount[j][i] counts ways to place blocks j.. in [i, n),
 * both capped at TUNING.countCap. Returns the total number of placements
 * (capped) together with the line's dimensions.
 */
function buildPlacementCounts(ws, cells, clue) {
  const n = ws.prepare(cells);
  const m = clue.length;
  const stride = n + 1;
  const cap = TUNING.countCap;
  const cf = ws.forwardCount;
  const cb = ws.backwardCount;

  cf[0] = 1;
  for (let i = 1; i <= n; i++) cf[i] = cells[i - 1] !== CELL_FILLED ? cf[i - 1] : 0;
  for (let j = 1; j <= m; j++) {
    const b = clue[j - 1];
    const base = j * stride;
    const prev = (j - 1) * stride;
    cf[base] = 0;
    for (let i = 1; i <= n; i++) {
      let v = cells[i - 1] !== CELL_FILLED ? cf[base + i - 1] : 0;
      if (i >= b) {
        const s = i - b;
        if (ws.segmentHasNoEmpty(s, i) && (s === 0 || cells[s - 1] !== CELL_FILLED)) {
          v += cf[prev + (s === 0 ? 0 : s - 1)];
          if (v > cap) v = cap;
        }
      }
      cf[base + i] = v > cap ? cap : v;
    }
  }

  const mBase = m * stride;
  cb[mBase + n] = 1;
  for (let i = n - 1; i >= 0; i--) cb[mBase + i] = cells[i] !== CELL_FILLED ? cb[mBase + i + 1] : 0;
  for (let j = m - 1; j >= 0; j--) {
    const b = clue[j];
    const base = j * stride;
    const next = (j + 1) * stride;
    cb[base + n] = 0;
    for (let i = n - 1; i >= 0; i--) {
      let v = cells[i] !== CELL_FILLED ? cb[base + i + 1] : 0;
      if (i + b <= n) {
        const e = i + b;
        if (ws.segmentHasNoEmpty(i, e) && (e >= n || cells[e] !== CELL_FILLED)) {
          v += cb[next + (e >= n ? n : e + 1)];
          if (v > cap) v = cap;
        }
      }
      cb[base + i] = v > cap ? cap : v;
    }
  }

  return { total: cf[mBase + n], n, m, stride };
}

/**
 * Per-cell fill marginals for a line: for each cell, the (capped) number of
 * placements in which the cell is filled. Returns { total, fill }.
 */
function fillMarginals(ws, cells, clue) {
  const { total, n, m, stride } = buildPlacementCounts(ws, cells, clue);
  const cap = TUNING.countCap;
  const cf = ws.forwardCount;
  const cb = ws.backwardCount;
  const delta = ws.delta;
  const fill = new Float64Array(n);
  for (let i = 0; i <= n; i++) delta[i] = 0;
  for (let j = 0; j < m; j++) {
    const b = clue[j];
    for (let s = 0; s + b <= n; s++) {
      const a = s === 0 ? (j === 0 ? 1 : 0) : (cells[s - 1] !== CELL_FILLED ? cf[j * stride + s - 1] : 0);
      if (!a) continue;
      if (!ws.segmentHasNoEmpty(s, s + b)) continue;
      const e = s + b;
      if (e < n && cells[e] === CELL_FILLED) continue;
      const bb = e >= n ? (j + 1 === m ? 1 : 0) : cb[(j + 1) * stride + e + 1];
      if (!bb) continue;
      let ways = a * bb;
      if (ways > cap) ways = cap;
      delta[s] += ways;
      delta[e] -= ways;
    }
  }
  let running = 0;
  for (let c = 0; c < n; c++) {
    running += delta[c];
    fill[c] = running > cap ? cap : running;
  }
  return { total, fill };
}

/**
 * Enumerate a line's placements (full assignments consistent with the clue
 * and the known cells), in deterministic order, stopping after `limit`.
 * Returns { placements, complete } — complete is false when more placements
 * exist than the limit allowed.
 */
function listPlacements(ws, cells, clue, limit) {
  const n = ws.prepare(cells);
  const m = clue.length;
  const placements = [];
  const starts = new Int32Array(m);
  const minLenFrom = new Int32Array(m + 1);
  for (let j = m - 1; j >= 0; j--) minLenFrom[j] = minLenFrom[j + 1] + clue[j] + (j + 1 < m ? 1 : 0);
  let complete = true;
  const rec = (j, pos) => {
    if (!complete) return;
    if (j === m) {
      if (ws.segmentHasNoFilled(pos, n)) {
        const a = new Int8Array(n).fill(CELL_EMPTY);
        for (let k = 0; k < m; k++) {
          const s = starts[k];
          for (let c = s; c < s + clue[k]; c++) a[c] = CELL_FILLED;
        }
        placements.push(a);
        if (placements.length >= limit) complete = false;
      }
      return;
    }
    const b = clue[j];
    for (let s = pos; s + minLenFrom[j] <= n; s++) {
      if (s > 0 && cells[s - 1] === CELL_FILLED) continue;
      if (!ws.segmentHasNoFilled(pos, s)) continue;
      if (!ws.segmentHasNoEmpty(s, s + b)) continue;
      const e = s + b;
      if (e < n && cells[e] === CELL_FILLED) continue;
      starts[j] = s;
      rec(j + 1, e + 1);
      if (!complete) return;
    }
  };
  rec(0, 0);
  return { placements, complete };
}

/** Parse puzzle.txt: "<width> <height>", then height row clues, then width column clues. */
function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].trim().split(/\s+/).map(Number);
  const readClue = (l) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  const rows = [];
  const cols = [];
  for (let y = 0; y < height; y++) rows.push(readClue(lines[1 + y]));
  for (let x = 0; x < width; x++) cols.push(readClue(lines[1 + height + x]));
  return { width, height, rows, cols };
}

/**
 * One puzzle's solver. Owns the grid, the scratch workspace, the work
 * budget counter and the search state, so nothing is shared between puzzles
 * through module globals. Every method that works on a grid takes it as an
 * argument: the top-level grid lives on the instance, deeper search frames
 * work on copies.
 *
 * A line id is y for a row and height + x for a column.
 */
class PuzzleSolver {
  constructor(puzzle) {
    this.width = puzzle.width;
    this.height = puzzle.height;
    this.rowClues = puzzle.rows;
    this.colClues = puzzle.cols;
    this.grid = new Int8Array(puzzle.width * puzzle.height).fill(CELL_UNKNOWN);
    this.ws = new Workspace();
    this.budget = { used: 0 };
    this.nodes = 0;
    this.aborted = false;
  }

  overBudget() {
    return this.budget.used > TUNING.workBudget;
  }

  /** Copy row y of `grid` into the workspace line buffer and return the view. */
  copyRow(grid, y) {
    const line = this.ws.line.subarray(0, this.width);
    for (let x = 0; x < this.width; x++) line[x] = grid[y * this.width + x];
    return line;
  }

  /** Copy column x of `grid` into the workspace line buffer and return the view. */
  copyColumn(grid, x) {
    const line = this.ws.line.subarray(0, this.height);
    for (let y = 0; y < this.height; y++) line[y] = grid[y * this.width + x];
    return line;
  }

  /** Write a narrowed row back into `grid`, queueing each changed column. */
  mergeRow(grid, y, line, inColQueue, queue) {
    for (let x = 0; x < this.width; x++) {
      if (grid[y * this.width + x] !== line[x]) {
        grid[y * this.width + x] = line[x];
        if (!inColQueue[x]) { inColQueue[x] = 1; queue.push(this.height + x); }
      }
    }
  }

  /** Write a narrowed column back into `grid`, queueing each changed row. */
  mergeColumn(grid, x, line, inRowQueue, queue) {
    for (let y = 0; y < this.height; y++) {
      if (grid[y * this.width + x] !== line[y]) {
        grid[y * this.width + x] = line[y];
        if (!inRowQueue[y]) { inRowQueue[y] = 1; queue.push(y); }
      }
    }
  }

  /**
   * Propagate exact line solving until no line changes. Mutates `grid` in
   * place. Returns impossible / stuck / solved. When `seedIds` is given, only
   * those lines start queued — the rest of the grid is assumed already at a
   * fixed point, which is what makes per-search-node propagation cheap. With
   * no seed, all lines start queued.
   */
  propagate(grid, seedIds) {
    const { width, height } = this;
    const inRowQueue = new Uint8Array(height);
    const inColQueue = new Uint8Array(width);
    const queue = [];
    const enqueueRow = (y) => { if (!inRowQueue[y]) { inRowQueue[y] = 1; queue.push(y); } };
    const enqueueCol = (x) => { if (!inColQueue[x]) { inColQueue[x] = 1; queue.push(height + x); } };
    if (seedIds) {
      for (const id of seedIds) { if (id < height) enqueueRow(id); else enqueueCol(id - height); }
    } else {
      for (let y = 0; y < height; y++) enqueueRow(y);
      for (let x = 0; x < width; x++) enqueueCol(x);
    }
    let head = 0;
    while (head < queue.length) {
      const id = queue[head++];
      if (id < height) {
        const y = id;
        inRowQueue[y] = 0;
        const line = this.copyRow(grid, y);
        const r = narrowLine(this.ws, line, this.rowClues[y], this.budget);
        if (r === -1) return OUTCOME.impossible;
        if (r === 1) this.mergeRow(grid, y, line, inColQueue, queue);
      } else {
        const x = id - height;
        inColQueue[x] = 0;
        const line = this.copyColumn(grid, x);
        const r = narrowLine(this.ws, line, this.colClues[x], this.budget);
        if (r === -1) return OUTCOME.impossible;
        if (r === 1) this.mergeColumn(grid, x, line, inRowQueue, queue);
      }
    }
    for (let i = 0; i < width * height; i++) if (grid[i] === CELL_UNKNOWN) return OUTCOME.stuck;
    return OUTCOME.solved;
  }

  /** The line (row or column) of `grid` with the fewest unknown cells. Null when solved. */
  pickBranchLine(grid) {
    const { width, height } = this;
    let bestCount = Infinity;
    let bestIsRow = true;
    let bestIdx = 0;
    for (let y = 0; y < height; y++) {
      let c = 0;
      for (let x = 0; x < width; x++) if (grid[y * width + x] === CELL_UNKNOWN) c++;
      if (c > 0 && c < bestCount) { bestCount = c; bestIsRow = true; bestIdx = y; }
    }
    for (let x = 0; x < width; x++) {
      let c = 0;
      for (let y = 0; y < height; y++) if (grid[y * width + x] === CELL_UNKNOWN) c++;
      if (c > 0 && c < bestCount) { bestCount = c; bestIsRow = false; bestIdx = x; }
    }
    if (bestCount === Infinity) return null;
    const cells = new Int8Array(bestIsRow ? width : height);
    if (bestIsRow) {
      for (let x = 0; x < width; x++) cells[x] = grid[bestIdx * width + x];
    } else {
      for (let y = 0; y < height; y++) cells[y] = grid[y * width + bestIdx];
    }
    return {
      isRow: bestIsRow,
      idx: bestIdx,
      unknownCount: bestCount,
      cells,
      clue: bestIsRow ? this.rowClues[bestIdx] : this.colClues[bestIdx],
    };
  }

  /**
   * Try every placement of the branch line in turn, propagating each one.
   * Returns the solved grid, null when every placement fails, or undefined
   * when the placement count disagreed with the enumeration (caller falls
   * through to a single-cell branch).
   */
  branchByPlacements(grid, line) {
    const { placements, complete } = listPlacements(this.ws, line.cells, line.clue, TUNING.placeMax + 1);
    if (!complete || placements.length > TUNING.placeMax || placements.length === 0) return undefined;
    for (const p of placements) {
      const next = grid.slice();
      const seeds = [];
      if (line.isRow) {
        for (let x = 0; x < this.width; x++) {
          if (next[line.idx * this.width + x] !== p[x]) {
            next[line.idx * this.width + x] = p[x];
            seeds.push(this.height + x);
          }
        }
      } else {
        for (let y = 0; y < this.height; y++) {
          if (next[y * this.width + line.idx] !== p[y]) {
            next[y * this.width + line.idx] = p[y];
            seeds.push(y);
          }
        }
      }
      const r = this.propagate(next, seeds);
      if (r === OUTCOME.impossible) continue;
      if (r === OUTCOME.solved) return next;
      const res = this.dfs(next);
      if (res) return res;
      if (this.aborted) return null;
    }
    return null;
  }

  /**
   * Branch on one cell of the branch line: the unknown cell whose
   * fill-marginal is closest to one half (first unknown cell when the counts
   * were capped). Tries filled first, then empty.
   */
  branchByCell(grid, line, total, fill) {
    let cell = -1;
    if (total < TUNING.countCap) {
      let bestGap = Infinity;
      const n = line.cells.length;
      for (let i = 0; i < n; i++) {
        if (line.cells[i] !== CELL_UNKNOWN) continue;
        const gap = Math.abs(fill[i] / total - 0.5);
        if (gap < bestGap) { bestGap = gap; cell = i; }
      }
    } else {
      for (let i = 0; i < line.cells.length; i++) {
        if (line.cells[i] === CELL_UNKNOWN) { cell = i; break; }
      }
    }
    const pos = line.isRow ? line.idx * this.width + cell : cell * this.width + line.idx;
    const y = Math.floor(pos / this.width);
    const x = pos - y * this.width;
    for (const v of [CELL_FILLED, CELL_EMPTY]) {
      const next = grid.slice();
      next[pos] = v;
      const r = this.propagate(next, [y, this.height + x]);
      if (r === OUTCOME.impossible) continue;
      if (r === OUTCOME.solved) return next;
      const res = this.dfs(next);
      if (res) return res;
      if (this.aborted) return null;
    }
    return null;
  }

  /**
   * Deterministic DFS with propagation. `grid` is owned by the caller of the
   * top frame and mutated; deeper frames work on copies. Returns a solved
   * grid or null (contradiction everywhere, or the node budget ran out).
   *
   * The grid handed in is already at a propagation fixed point, so after a
   * branch only the branched cells' crossing lines can change first; the
   * worklist grows from those seeds.
   */
  dfs(grid) {
    this.nodes++;
    if (this.overBudget()) { this.aborted = true; return null; }
    const line = this.pickBranchLine(grid);
    if (!line) return grid;
    const { total, fill } = fillMarginals(this.ws, line.cells, line.clue);

    if (line.unknownCount <= TUNING.placeUnknownMax && total <= TUNING.placeMax) {
      const placed = this.branchByPlacements(grid, line);
      if (placed !== undefined) return placed;
      // Enumeration disagreed with the count: fall through to single-cell branch.
    }
    return this.branchByCell(grid, line, total, fill);
  }

  /**
   * Probe one unknown cell of `grid`: try it both ways on copies with seeded
   * propagation. Returns { kind, fixed }: 'solved' (grid solved in place),
   * 'impossible' (both values contradict, or a fix it forced contradicts),
   * 'fixed' (the cell, or cells both trials agree on, were fixed), or
   * 'none' (no deduction). A value that contradicts is ruled out, so the
   * cell is fixed to the other value; and cells where both trials agree are
   * fixed too — every solution extends one of the two trials, and the
   * trials' deductions are sound, so an agreed cell is forced. (Both rules
   * are sound: every deduction so far is sound, so the planted solution
   * survives.)
   */
  probeCell(grid, cell) {
    const y = Math.floor(cell / this.width);
    const x = cell - y * this.width;
    const trials = [];
    let solvedGrid = null;
    let contraFilled = false;
    let contraEmpty = false;
    for (const v of [CELL_FILLED, CELL_EMPTY]) {
      const g = grid.slice();
      g[cell] = v;
      const r = this.propagate(g, [y, this.height + x]);
      if (r === OUTCOME.impossible) {
        if (v === CELL_FILLED) contraFilled = true;
        else contraEmpty = true;
      } else if (r === OUTCOME.solved) {
        solvedGrid = g;
      } else {
        trials.push(g);
      }
    }
    if (solvedGrid) {
      grid.set(solvedGrid);
      return { kind: 'solved', fixed: 0 };
    }
    if (contraFilled && contraEmpty) return { kind: 'impossible', fixed: 0 };
    if (contraFilled || contraEmpty) {
      grid[cell] = contraFilled ? CELL_EMPTY : CELL_FILLED;
      const r = this.propagate(grid, [y, this.height + x]);
      if (r === OUTCOME.impossible) return { kind: 'impossible', fixed: 1 };
      if (r === OUTCOME.solved) return { kind: 'solved', fixed: 1 };
      return { kind: 'fixed', fixed: 1 };
    }
    // Neither value contradicts: fix every cell both trials agree on.
    const [a, b] = trials;
    const seeds = [];
    let agreed = 0;
    for (let i = 0; i < this.width * this.height; i++) {
      if (grid[i] === CELL_UNKNOWN && a[i] !== CELL_UNKNOWN && a[i] === b[i]) {
        grid[i] = a[i];
        agreed++;
        seeds.push(Math.floor(i / this.width));
        seeds.push(this.height + (i - Math.floor(i / this.width) * this.width));
      }
    }
    if (agreed === 0) return { kind: 'none', fixed: 0 };
    const r = this.propagate(grid, seeds);
    if (r === OUTCOME.impossible) return { kind: 'impossible', fixed: agreed };
    if (r === OUTCOME.solved) return { kind: 'solved', fixed: agreed };
    return { kind: 'fixed', fixed: agreed };
  }

  /**
   * Probing to a fixed point. Fixes are applied immediately with a seeded
   * knock-on propagation, so later probes in the same pass see the tightened
   * grid. Passes repeat until one fixes nothing.
   * Returns solved (grid solved in place), stuck (no more probe fixes),
   * impossible (both values of some cell contradict) or aborted (work budget).
   */
  probeUntilStall(grid) {
    const n = this.width * this.height;
    for (;;) {
      if (this.overBudget()) return OUTCOME.aborted;
      let fixed = 0;
      for (let cell = 0; cell < n; cell++) {
        if (this.overBudget()) return OUTCOME.aborted;
        if (grid[cell] !== CELL_UNKNOWN) continue;
        const res = this.probeCell(grid, cell);
        if (res.kind === 'solved') return OUTCOME.solved;
        if (res.kind === 'impossible') return OUTCOME.impossible;
        fixed += res.fixed;
      }
      if (fixed === 0) return OUTCOME.stuck;
    }
  }

  /** Solve this puzzle: propagate, probe, then search unless hopeless. */
  solve() {
    const { width, height, grid } = this;
    const first = this.propagate(grid);
    if (first === OUTCOME.solved || first === OUTCOME.impossible) return this.report(grid);
    const probed = this.probeUntilStall(grid);
    if (probed === OUTCOME.solved || probed === OUTCOME.impossible) return this.report(grid);
    if (probed === OUTCOME.aborted) return this.report(grid, { aborted: true });
    // Hopeless regime: probing left more than half the cells unknown, so the
    // search tree is astronomically wide (the reference solver itself cannot
    // crack such a puzzle in 2M line solves). Skip the search and answer with
    // the partial grid instead of burning the budget.
    let unknowns = 0;
    for (let i = 0; i < width * height; i++) if (grid[i] === CELL_UNKNOWN) unknowns++;
    if (unknowns * 2 > width * height) return this.report(grid, { skipped: true });
    const solved = this.dfs(grid);
    if (solved) return this.report(solved);
    // Budget out (or contradiction): answer with the propagated partial grid.
    return this.report(grid, { aborted: this.aborted });
  }

  report(grid, extra = {}) {
    return {
      grid,
      nodes: this.nodes,
      aborted: Boolean(extra.aborted),
      work: this.budget.used,
      skipped: Boolean(extra.skipped),
    };
  }
}

function solvePuzzle(puzzle) {
  return new PuzzleSolver(puzzle).solve();
}

function renderGrid(grid, width, height) {
  const lines = [];
  for (let y = 0; y < height; y++) {
    let s = '';
    for (let x = 0; x < width; x++) s += grid[y * width + x] === CELL_FILLED ? '#' : '.';
    lines.push(s);
  }
  return lines.join('\n') + '\n';
}

for (const id of readdirSync(INPUT_DIR).sort()) {
  const dir = join(INPUT_DIR, id);
  let st;
  try { st = statSync(dir); } catch { continue; }
  if (!st.isDirectory()) continue;
  const puzzle = parsePuzzle(readFileSync(join(dir, 'puzzle.txt'), 'utf8'));
  const { grid, nodes, aborted, work, skipped } = solvePuzzle(puzzle);
  mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
  const outFile = join(OUTPUT_DIR, id, 'solution.txt');
  writeFileSync(outFile, renderGrid(grid, puzzle.width, puzzle.height));
  chmodSync(outFile, 0o644); // explicit: writeFileSync's mode is masked by the umask
  console.error(`${id}: ${puzzle.width}x${puzzle.height} nodes=${nodes} work=${work}${aborted ? ' BUDGET-OUT' : ''}${skipped ? ' SKIP-SEARCH' : ''}`);
}
