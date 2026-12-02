// Nonogram solver. Large random puzzles barely yield to line solving
// alone, so the core is loopy belief propagation: every row and column
// clue is a factor over its cells, and forward-backward dynamic
// programming over block placements passes extrinsic log-odds messages
// between row and column factors until beliefs settle. Cells whose
// belief is decisive are then fixed and an exact line-solver +
// propagation + depth-first search finishes (or refutes) the rest, so
// any grid returned as solved satisfies every clue exactly. Work is
// budgeted by counted iterations and line-solver calls, never by the
// clock, so two runs on the same input produce byte-identical output.
import { readdirSync, readFileSync, mkdirSync, writeFileSync, existsSync } from "node:fs";
import { join } from "node:path";

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = -1;

interface Puzzle {
  w: number;
  h: number;
  rowClues: number[][];
  colClues: number[][];
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.split(/\r?\n/);
  const head = (lines[0] || "").trim().split(/\s+/).map(Number);
  const w = head[0] | 0;
  const h = head[1] | 0;
  const clue = (line: string | undefined): number[] => {
    if (line === undefined) return [];
    const nums = line.trim().split(/\s+/).filter((s) => s.length > 0).map(Number);
    return nums.filter((n) => n > 0);
  };
  const rowClues: number[][] = [];
  for (let r = 0; r < h; r++) rowClues.push(clue(lines[1 + r]));
  const colClues: number[][] = [];
  for (let c = 0; c < w; c++) colClues.push(clue(lines[1 + h + c]));
  return { w, h, rowClues, colClues };
}

// Scratch buffers reused by every line solve (lines are at most a few
// hundred cells in this contest; grow on demand for safety).
let scratchCap = 256;
let fwd = new Uint8Array(scratchCap * 64);
let bwd = new Uint8Array(scratchCap * 64);
let canFillDiff = new Int32Array(scratchCap + 2);
let canEmpty = new Uint8Array(scratchCap);

function ensureScratch(n: number, k: number): void {
  if (n + 2 <= scratchCap && (n + 1) * (k + 1) <= fwd.length) return;
  scratchCap = Math.max(scratchCap * 2, n + 2);
  const cells = Math.max(fwd.length * 2, (n + 1) * (k + 1) + 16);
  fwd = new Uint8Array(cells);
  bwd = new Uint8Array(cells);
  canFillDiff = new Int32Array(scratchCap + 2);
  canEmpty = new Uint8Array(scratchCap);
}

// Exact line solver. `cells` holds UNKNOWN/FILLED/EMPTY for one line of
// length n with the given block lengths. On success it writes, into
// `forced`, the value every solution of this line agrees on (UNKNOWN when
// solutions disagree) and returns true. Returns false when the line has
// no solution consistent with its known cells.
//
// Method: states (p, j) = "cells before p are settled, block j is next,
// and any mandatory separator after block j-1 is already consumed".
// Forward reachability and backward completability over these states
// mark exactly the transitions that lie on some complete placement.
function solveLine(cells: Int8Array, n: number, blocks: number[], forced: Int8Array): boolean {
  const k = blocks.length;
  ensureScratch(n, k);
  const stride = n + 1;
  const total = (k + 1) * stride;
  fwd.fill(0, 0, total);
  bwd.fill(0, 0, total);
  canFillDiff.fill(0, 0, n + 2);
  canEmpty.fill(0, 0, n);

  // Prefix counts of EMPTY cells, to test block fits in O(1).
  // Stored in canFillDiff's tail? No: use a dedicated small array via
  // a module-level buffer grown alongside.
  const emptyPref = emptyPrefix(n);
  for (let p = 0; p < n; p++) emptyPref[p + 1] = emptyPref[p] + (cells[p] === EMPTY ? 1 : 0);

  const blockFits = (p: number, len: number): boolean => {
    if (p + len > n) return false;
    if (emptyPref[p + len] - emptyPref[p] > 0) return false;
    if (p + len < n && cells[p + len] === FILLED) return false;
    return true;
  };
  const afterBlock = (p: number, len: number): number => (p + len < n ? p + len + 1 : n);

  // Forward reachability.
  fwd[0] = 1;
  for (let j = 0; j <= k; j++) {
    for (let p = 0; p <= n; p++) {
      if (!fwd[j * stride + p]) continue;
      if (p < n && cells[p] !== FILLED) fwd[j * stride + p + 1] = 1;
      if (j < k && blockFits(p, blocks[j])) {
        fwd[(j + 1) * stride + afterBlock(p, blocks[j])] = 1;
      }
    }
  }
  if (!fwd[k * stride + n]) return false;

  // Backward completability.
  bwd[k * stride + n] = 1;
  for (let j = k; j >= 0; j--) {
    for (let p = n; p >= 0; p--) {
      if (j === k && p === n) continue;
      let ok = 0;
      if (p < n && cells[p] !== FILLED && bwd[j * stride + p + 1]) ok = 1;
      if (!ok && j < k && blockFits(p, blocks[j]) && bwd[(j + 1) * stride + afterBlock(p, blocks[j])]) ok = 1;
      bwd[j * stride + p] = ok;
    }
  }
  if (!bwd[0]) return false;

  // Mark cells that can be empty / filled on some complete placement.
  for (let j = 0; j <= k; j++) {
    for (let p = 0; p <= n; p++) {
      if (!fwd[j * stride + p] || !bwd[j * stride + p]) continue;
      if (p < n && cells[p] !== FILLED && bwd[j * stride + p + 1]) canEmpty[p] = 1;
      if (j < k && blockFits(p, blocks[j])) {
        const q = afterBlock(p, blocks[j]);
        if (bwd[(j + 1) * stride + q]) {
          canFillDiff[p] += 1;
          canFillDiff[p + blocks[j]] -= 1;
          if (p + blocks[j] < n) canEmpty[p + blocks[j]] = 1;
        }
      }
    }
  }
  let cover = 0;
  for (let p = 0; p < n; p++) {
    cover += canFillDiff[p];
    const f = cover > 0;
    const e = canEmpty[p] === 1;
    if (!f && !e) return false;
    forced[p] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
  }
  return true;
}

let emptyPrefBuf = new Int32Array(512);
function emptyPrefix(n: number): Int32Array {
  if (emptyPrefBuf.length < n + 1) emptyPrefBuf = new Int32Array((n + 1) * 2);
  emptyPrefBuf[0] = 0;
  return emptyPrefBuf;
}

class Solver {
  puzzle: Puzzle;
  work = 0;
  workLimit: number;
  nodes = 0;
  exhausted = false;
  best: Int8Array | null = null;
  bestUnknown = Infinity;
  rowSlack: number[];
  colSlack: number[];
  beliefs: Float64Array | null = null;
  private lineCells: Int8Array;
  private lineForced: Int8Array;

  constructor(puzzle: Puzzle, workLimit: number) {
    this.puzzle = puzzle;
    this.workLimit = workLimit;
    const slack = (n: number, blocks: number[]): number =>
      n - blocks.reduce((a, b) => a + b, 0) - Math.max(0, blocks.length - 1);
    this.rowSlack = puzzle.rowClues.map((b) => slack(puzzle.w, b));
    this.colSlack = puzzle.colClues.map((b) => slack(puzzle.h, b));
    const m = Math.max(puzzle.w, puzzle.h);
    this.lineCells = new Int8Array(m);
    this.lineForced = new Int8Array(m);
  }

  // Propagate line constraints to a fixpoint. `seed` lists lines to check
  // first (row r encoded as r, column c as h + c); null means every line.
  // Mutates `grid`. Returns false on contradiction.
  propagate(grid: Int8Array, seed: number[] | null): boolean {
    const { w, h, rowClues, colClues } = this.puzzle;
    const queue: number[] = [];
    const inQueue = new Uint8Array(h + w);
    const push = (line: number): void => {
      if (!inQueue[line]) {
        inQueue[line] = 1;
        queue.push(line);
      }
    };
    if (seed === null) {
      for (let r = 0; r < h; r++) push(r);
      for (let c = 0; c < w; c++) push(h + c);
    } else {
      for (const line of seed) push(line);
    }
    let head = 0;
    while (head < queue.length) {
      if (this.work > this.workLimit) {
        this.exhausted = true;
        return false;
      }
      const line = queue[head++];
      inQueue[line] = 0;
      this.work++;
      if (line < h) {
        const r = line;
        for (let c = 0; c < w; c++) this.lineCells[c] = grid[r * w + c];
        if (!solveLine(this.lineCells, w, rowClues[r], this.lineForced)) return false;
        for (let c = 0; c < w; c++) {
          const f = this.lineForced[c];
          if (f !== UNKNOWN && grid[r * w + c] === UNKNOWN) {
            grid[r * w + c] = f;
            push(h + c);
          }
        }
      } else {
        const c = line - h;
        for (let r = 0; r < h; r++) this.lineCells[r] = grid[r * w + c];
        if (!solveLine(this.lineCells, h, colClues[c], this.lineForced)) return false;
        for (let r = 0; r < h; r++) {
          const f = this.lineForced[r];
          if (f !== UNKNOWN && grid[r * w + c] === UNKNOWN) {
            grid[r * w + c] = f;
            push(r);
          }
        }
      }
    }
    return true;
  }

  unknownCount(grid: Int8Array): number {
    let n = 0;
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) n++;
    return n;
  }

  // Pick the branching cell: prefer cells whose row and column both have
  // few unknowns left and little slack, since those lines react most.
  chooseCell(grid: Int8Array): number {
    const { w, h } = this.puzzle;
    const rowU = new Int32Array(h);
    const colU = new Int32Array(w);
    for (let r = 0; r < h; r++) {
      for (let c = 0; c < w; c++) {
        if (grid[r * w + c] === UNKNOWN) {
          rowU[r]++;
          colU[c]++;
        }
      }
    }
    let bestIdx = -1;
    let bestScore = Infinity;
    for (let r = 0; r < h; r++) {
      if (rowU[r] === 0) continue;
      for (let c = 0; c < w; c++) {
        if (grid[r * w + c] !== UNKNOWN) continue;
        const score =
          rowU[r] * colU[c] + 4 * (rowU[r] + colU[c]) + this.rowSlack[r] + this.colSlack[c];
        if (score < bestScore) {
          bestScore = score;
          bestIdx = r * w + c;
        }
      }
    }
    return bestIdx;
  }

  // Which value to try first for a cell: compare the fill density still
  // needed in its row and column against their unknown counts.
  preferredValue(grid: Int8Array, idx: number): number {
    if (this.beliefs && Math.abs(this.beliefs[idx]) > 0.5) {
      return this.beliefs[idx] > 0 ? FILLED : EMPTY;
    }
    const { w, h, rowClues, colClues } = this.puzzle;
    const r = Math.floor(idx / w);
    const c = idx % w;
    let rowNeed = rowClues[r].reduce((a, b) => a + b, 0);
    let rowU = 0;
    for (let cc = 0; cc < w; cc++) {
      const v = grid[r * w + cc];
      if (v === FILLED) rowNeed--;
      else if (v === UNKNOWN) rowU++;
    }
    let colNeed = colClues[c].reduce((a, b) => a + b, 0);
    let colU = 0;
    for (let rr = 0; rr < h; rr++) {
      const v = grid[rr * w + c];
      if (v === FILLED) colNeed--;
      else if (v === UNKNOWN) colU++;
    }
    const density = (rowU > 0 ? rowNeed / rowU : 0.5) + (colU > 0 ? colNeed / colU : 0.5);
    return density >= 1 ? FILLED : EMPTY;
  }

  search(grid: Int8Array, seed: number[] | null): Int8Array | null {
    if (this.exhausted) return null;
    this.nodes++;
    if (!this.propagate(grid, seed)) return null;
    const unknowns = this.unknownCount(grid);
    if (unknowns < this.bestUnknown) {
      this.bestUnknown = unknowns;
      this.best = grid.slice();
    }
    if (unknowns === 0) return grid;
    const idx = this.chooseCell(grid);
    if (idx < 0) return grid;
    const { w, h } = this.puzzle;
    const r = Math.floor(idx / w);
    const c = idx % w;
    const first = this.preferredValue(grid, idx);
    for (const value of [first, -first]) {
      const child = grid.slice();
      child[idx] = value;
      const solved = this.search(child, [r, h + c]);
      if (solved) return solved;
      if (this.exhausted) return null;
    }
    return null;
  }
}

// ---- Belief propagation over row/column clue factors ----

const NEG_LOG = -1e100;
const MSG_CLAMP = 25;

function logAdd(a: number, b: number): number {
  if (a === NEG_LOG) return b;
  if (b === NEG_LOG) return a;
  const m = a > b ? a : b;
  return m + Math.log1p(Math.exp(-Math.abs(a - b)));
}

// Deterministic PRNG (mulberry32) for restart perturbations.
function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function puzzleSeed(puzzle: Puzzle): number {
  let hash = 2166136261;
  const mix = (n: number): void => {
    hash ^= n + 0x9e3779b9;
    hash = Math.imul(hash, 16777619);
  };
  mix(puzzle.w);
  mix(puzzle.h);
  for (const clue of puzzle.rowClues) for (const b of clue) mix(b);
  for (const clue of puzzle.colClues) for (const b of clue) mix(b * 31 + 7);
  return hash >>> 0;
}

class BeliefPropagator {
  puzzle: Puzzle;
  rowMsg: Float64Array;
  colMsg: Float64Array;
  lineUpdates = 0;
  private alpha: Float64Array;
  private beta: Float64Array;
  private fillLog: Float64Array;
  private emptyLog: Float64Array;
  private pref: Float64Array;
  private u: Float64Array;
  private out: Float64Array;

  constructor(puzzle: Puzzle, noiseSeed: number, noiseAmp: number) {
    this.puzzle = puzzle;
    const area = puzzle.w * puzzle.h;
    this.rowMsg = new Float64Array(area);
    this.colMsg = new Float64Array(area);
    if (noiseAmp > 0) {
      const rand = mulberry32(noiseSeed);
      for (let i = 0; i < area; i++) {
        this.rowMsg[i] = (rand() * 2 - 1) * noiseAmp;
        this.colMsg[i] = (rand() * 2 - 1) * noiseAmp;
      }
    }
    const maxN = Math.max(puzzle.w, puzzle.h);
    const maxK = Math.max(
      ...puzzle.rowClues.map((c) => c.length),
      ...puzzle.colClues.map((c) => c.length),
      1,
    );
    this.alpha = new Float64Array((maxK + 1) * (maxN + 1));
    this.beta = new Float64Array((maxK + 1) * (maxN + 1));
    this.fillLog = new Float64Array(maxN);
    this.emptyLog = new Float64Array(maxN);
    this.pref = new Float64Array(maxN + 1);
    this.u = new Float64Array(maxN);
    this.out = new Float64Array(maxN);
  }

  // One line factor update: input log-odds u[] come from the perpendicular
  // factors; writes extrinsic log-odds (marginal minus input) into out[].
  // Forward-backward DP over states (position, next block), in log space.
  private lineUpdate(n: number, blocks: number[]): void {
    const { alpha, beta, fillLog, emptyLog, pref, u, out } = this;
    const k = blocks.length;
    const stride = n + 1;
    const total = (k + 1) * stride;
    alpha.fill(NEG_LOG, 0, total);
    beta.fill(NEG_LOG, 0, total);
    fillLog.fill(NEG_LOG, 0, n);
    emptyLog.fill(NEG_LOG, 0, n);
    pref[0] = 0;
    for (let p = 0; p < n; p++) pref[p + 1] = pref[p] + u[p];
    const blockWeight = (p: number, len: number): number => {
      let s = 0.5 * (pref[p + len] - pref[p]);
      if (p + len < n) s -= 0.5 * u[p + len];
      return s;
    };
    alpha[0] = 0;
    for (let p = 0; p <= n; p++) {
      for (let j = 0; j <= k; j++) {
        const a = alpha[j * stride + p];
        if (a === NEG_LOG) continue;
        if (p < n) {
          alpha[j * stride + p + 1] = logAdd(alpha[j * stride + p + 1], a - 0.5 * u[p]);
        }
        if (j < k && p + blocks[j] <= n) {
          const q = p + blocks[j] < n ? p + blocks[j] + 1 : n;
          alpha[(j + 1) * stride + q] = logAdd(
            alpha[(j + 1) * stride + q],
            a + blockWeight(p, blocks[j]),
          );
        }
      }
    }
    beta[k * stride + n] = 0;
    for (let p = n; p >= 0; p--) {
      for (let j = k; j >= 0; j--) {
        if (j === k && p === n) continue;
        let s = NEG_LOG;
        if (p < n) s = logAdd(s, -0.5 * u[p] + beta[j * stride + p + 1]);
        if (j < k && p + blocks[j] <= n) {
          const q = p + blocks[j] < n ? p + blocks[j] + 1 : n;
          s = logAdd(s, blockWeight(p, blocks[j]) + beta[(j + 1) * stride + q]);
        }
        beta[j * stride + p] = s;
      }
    }
    for (let p = 0; p <= n; p++) {
      for (let j = 0; j <= k; j++) {
        const a = alpha[j * stride + p];
        if (a === NEG_LOG) continue;
        if (p < n && beta[j * stride + p + 1] !== NEG_LOG) {
          emptyLog[p] = logAdd(emptyLog[p], a - 0.5 * u[p] + beta[j * stride + p + 1]);
        }
        if (j < k && p + blocks[j] <= n) {
          const q = p + blocks[j] < n ? p + blocks[j] + 1 : n;
          if (beta[(j + 1) * stride + q] === NEG_LOG) continue;
          const term = a + blockWeight(p, blocks[j]) + beta[(j + 1) * stride + q];
          for (let t = p; t < p + blocks[j]; t++) fillLog[t] = logAdd(fillLog[t], term);
          if (p + blocks[j] < n) {
            emptyLog[p + blocks[j]] = logAdd(emptyLog[p + blocks[j]], term);
          }
        }
      }
    }
    for (let p = 0; p < n; p++) {
      let v = fillLog[p] - emptyLog[p] - u[p];
      if (!(v > -MSG_CLAMP)) v = -MSG_CLAMP;
      else if (v > MSG_CLAMP) v = MSG_CLAMP;
      out[p] = v;
    }
    this.lineUpdates++;
  }

  // One full sweep: all row factors, then all column factors.
  // Returns the largest message change, for convergence detection.
  iterate(damping: number): number {
    const { w, h, rowClues, colClues } = this.puzzle;
    let maxChange = 0;
    for (let r = 0; r < h; r++) {
      for (let c = 0; c < w; c++) this.u[c] = this.colMsg[r * w + c];
      this.lineUpdate(w, rowClues[r]);
      for (let c = 0; c < w; c++) {
        const idx = r * w + c;
        const next = damping * this.rowMsg[idx] + (1 - damping) * this.out[c];
        const change = Math.abs(next - this.rowMsg[idx]);
        if (change > maxChange) maxChange = change;
        this.rowMsg[idx] = next;
      }
    }
    for (let c = 0; c < w; c++) {
      for (let r = 0; r < h; r++) this.u[r] = this.rowMsg[r * w + c];
      this.lineUpdate(h, colClues[c]);
      for (let r = 0; r < h; r++) {
        const idx = r * w + c;
        const next = damping * this.colMsg[idx] + (1 - damping) * this.out[r];
        const change = Math.abs(next - this.colMsg[idx]);
        if (change > maxChange) maxChange = change;
        this.colMsg[idx] = next;
      }
    }
    return maxChange;
  }

  beliefs(): Float64Array {
    const area = this.puzzle.w * this.puzzle.h;
    const b = new Float64Array(area);
    for (let i = 0; i < area; i++) b[i] = this.rowMsg[i] + this.colMsg[i];
    return b;
  }
}

function gridSatisfies(grid: Int8Array, puzzle: Puzzle): boolean {
  const { w, h, rowClues, colClues } = puzzle;
  const runsMatch = (get: (i: number) => number, n: number, clue: number[]): boolean => {
    let ci = 0;
    let run = 0;
    for (let i = 0; i <= n; i++) {
      if (i < n && get(i) === FILLED) {
        run++;
      } else if (run > 0) {
        if (ci >= clue.length || clue[ci] !== run) return false;
        ci++;
        run = 0;
      }
    }
    return ci === clue.length;
  };
  for (let r = 0; r < h; r++) {
    if (!runsMatch((c) => grid[r * w + c], w, rowClues[r])) return false;
  }
  for (let c = 0; c < w; c++) {
    if (!runsMatch((r) => grid[r * w + c], h, colClues[c])) return false;
  }
  return true;
}

function roundedGrid(beliefs: Float64Array): Int8Array {
  const grid = new Int8Array(beliefs.length);
  for (let i = 0; i < beliefs.length; i++) grid[i] = beliefs[i] > 0 ? FILLED : EMPTY;
  return grid;
}

interface SolveOutcome {
  grid: Int8Array;
  solved: boolean;
  work: number;
}

// Solve one puzzle. `workBudget` is in line-DP units shared with the rest
// of the set; BP line updates and exact line solves both draw from it.
function solvePuzzle(puzzle: Puzzle, workBudget: number): SolveOutcome {
  const area = puzzle.w * puzzle.h;
  let work = 0;

  // Cheap exact attempt first when propagation already determines most
  // cells (typical for the smaller, denser puzzles).
  {
    const probe = new Solver(puzzle, 100000);
    const grid = new Int8Array(area);
    if (probe.propagate(grid, null)) {
      const unknowns = probe.unknownCount(grid);
      work += probe.work;
      if (unknowns === 0 && gridSatisfies(grid, puzzle)) {
        return { grid, solved: true, work };
      }
      if (unknowns <= 500) {
        const solver = new Solver(puzzle, Math.min(60000, workBudget));
        const solved = solver.search(grid, null);
        work += solver.work;
        if (solved && gridSatisfies(solved, puzzle)) {
          return { grid: solved, solved: true, work };
        }
      }
    } else {
      work += probe.work;
    }
  }

  // Belief propagation attempts, then exact finishing at descending
  // confidence thresholds. Later attempts perturb the initial messages
  // deterministically in case the first fixed point is a poor one.
  const seed = puzzleSeed(puzzle);
  const attempts = [
    { damping: 0.5, noiseAmp: 0, noiseSeed: seed },
    { damping: 0.3, noiseAmp: 0.6, noiseSeed: seed ^ 0x85ebca6b },
    { damping: 0.65, noiseAmp: 1.2, noiseSeed: seed ^ 0xc2b2ae35 },
  ];
  const iterCap = area <= 1200 ? 90 : area <= 2600 ? 100 : 110;
  let fallback: Int8Array | null = null;
  for (const attempt of attempts) {
    if (work > workBudget) break;
    const bp = new BeliefPropagator(puzzle, attempt.noiseSeed, attempt.noiseAmp);
    let beliefs: Float64Array | null = null;
    for (let iter = 1; iter <= iterCap; iter++) {
      const change = bp.iterate(attempt.damping);
      if (iter >= 30 && iter % 10 === 0) {
        beliefs = bp.beliefs();
        const rounded = roundedGrid(beliefs);
        if (gridSatisfies(rounded, puzzle)) {
          return { grid: rounded, solved: true, work: work + bp.lineUpdates * 4 };
        }
        if (change < 0.002) break;
      }
    }
    work += bp.lineUpdates * 4;
    beliefs = bp.beliefs();
    fallback = roundedGrid(beliefs);
    for (const threshold of [32, 26, 20, 15, 11, 8, 5, 3, 1.5, 0]) {
      if (work > workBudget) break;
      const grid = new Int8Array(area);
      for (let i = 0; i < area; i++) {
        if (Math.abs(beliefs[i]) > threshold) {
          grid[i] = beliefs[i] > 0 ? FILLED : EMPTY;
        }
      }
      const solver = new Solver(puzzle, 40000);
      solver.beliefs = beliefs;
      const solved = solver.search(grid, null);
      work += solver.work;
      if (solved && gridSatisfies(solved, puzzle)) {
        return { grid: solved, solved: true, work };
      }
      // A refutation at a high threshold means some confident belief was
      // wrong; lower thresholds fix fewer cells. Exhaustion (work limit)
      // at a low threshold means the remaining problem is still hard, so
      // do not keep lowering into even harder searches.
      if (solver.exhausted && threshold <= 8) break;
    }
  }
  return { grid: fallback ?? new Int8Array(area), solved: false, work };
}

function render(grid: Int8Array, puzzle: Puzzle): string {
  const rows: string[] = [];
  for (let r = 0; r < puzzle.h; r++) {
    let row = "";
    for (let c = 0; c < puzzle.w; c++) {
      row += grid[r * puzzle.w + c] === FILLED ? "#" : ".";
    }
    rows.push(row);
  }
  return rows.join("\n") + "\n";
}

function main(): void {
  const inputDir = process.argv[2] ?? process.env.MAKEFUN_INPUT_DIR ?? "/input";
  const outputDir = process.argv[3] ?? process.env.MAKEFUN_OUTPUT_DIR ?? "/output";
  let ids: string[] = [];
  try {
    ids = readdirSync(inputDir).sort();
  } catch {
    ids = [];
  }
  interface Job {
    id: string;
    puzzle: Puzzle;
  }
  const jobs: Job[] = [];
  for (const id of ids) {
    const path = join(inputDir, id, "puzzle.txt");
    if (!existsSync(path)) continue;
    try {
      jobs.push({ id, puzzle: parsePuzzle(readFileSync(path, "utf8")) });
    } catch {
      // Skip unreadable instances; the rest still get answers.
    }
  }
  // Small puzzles first: they are cheap, and if a large one ever exhausts
  // its share of the work budget the others are already answered.
  const order = [...jobs].sort(
    (a, b) => a.puzzle.w * a.puzzle.h - b.puzzle.w * b.puzzle.h,
  );
  // One shared work budget for the whole set, split between the puzzles
  // that remain in proportion to their area; unused work carries over.
  let budgetLeft = 650000;
  let areaLeft = order.reduce((a, j) => a + j.puzzle.w * j.puzzle.h, 0);
  for (const job of order) {
    const area = job.puzzle.w * job.puzzle.h;
    const share = areaLeft > 0 ? Math.floor((budgetLeft * area) / areaLeft) : budgetLeft;
    let grid: Int8Array;
    let used = 0;
    try {
      const outcome = solvePuzzle(job.puzzle, Math.max(share, 30000));
      grid = outcome.grid;
      used = outcome.work;
    } catch {
      grid = new Int8Array(area);
    }
    budgetLeft = Math.max(0, budgetLeft - used);
    areaLeft -= area;
    const outDir = join(outputDir, job.id);
    mkdirSync(outDir, { recursive: true });
    writeFileSync(join(outDir, "solution.txt"), render(grid, job.puzzle));
  }
}

main();
