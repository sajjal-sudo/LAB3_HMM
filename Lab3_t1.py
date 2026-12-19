"""
HMM / Markov Localization on the 4x16 textbook grid  (v8)
=========================================================
Hidden state x_t : robot cell (row, col).
Sensor reading e_t : 4 bits [E, W, N, S], 1 = neighbour free, 0 = blocked/outside.
                     Every bit is flipped independently (i.i.d.) with probability eps.

  Prior P(x_0)      : UNIFORM over ALL free cells (textbook, Fig. 15.8: robot starts anywhere).
                      Set START_CELLS to a list of cells to restrict it (old v7 behaviour).
  Sensor model      P(e_t | x_t) = eps^d * (1-eps)^(4-d),  d = Hamming distance(e_t, true bits of x_t)
  Transition model  P(x_{t+1} | x_t) = 1/k for the k free N/S/E/W neighbours, 0 otherwise

  Localization error : Manhattan distance between argmax-of-belief estimate and true cell.
  Viterbi path       : after every scan t, the most likely state SEQUENCE x_1..x_t given e_1..e_t
                       (CP = computed path). AP = actual path.
  Path accuracy      : sum_{i=1..t} (AP[i] == CP[i]) / t      (shown in %)

  Averages : N_TRIALS = 400 independent runs of N_OBS = 42 observations are averaged step by step.
             PRESET_EPS = 0.00, 0.02, 0.05, 0.10, 0.20 are computed at start-up and always shown.
             When you move the slider to another eps and release it, the 400 runs are done for that
             eps and its curve is added to the plots.

Window 1: map (true path red, Viterbi path green dashed) + path table
          + transition-model table + sensor-model table + controls
Window 2: top    = localization error   (average of 400 runs, one curve per eps)
          bottom = Viterbi path accuracy (average of 400 runs, one curve per eps)

Requirements: numpy, matplotlib      Run: python hmm_localization.py
"""

from collections import deque

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from matplotlib.widgets import Button, Slider

# ----------------------------------------------------------------------------
# 1. MAP & SETTINGS
# ----------------------------------------------------------------------------
MAP_ASCII = [
    "....#.....#...#.",
    "##..#.##.#.#.###",
    "#...#.##.....##.",
    "..#...#....#....",
]

# Start cells. None = prior and random true start are UNIFORM over ALL free cells (as in the book).
# A list such as [(0, 0), (0, 11), (3, 0), (3, 7)] restricts both to those cells (P = 1/len each).
START_CELLS = None

PRESET_EPS = [0.00, 0.02, 0.05, 0.10, 0.20]   # curves shown from the start (textbook values)
N_OBS = 42                    # observations per run
N_TRIALS = 400                # runs averaged for each curve
EPS_INIT = 0.05               # initial slider value
PATH_W = 10                   # number of recent steps shown in the path table
RUN_INTERVAL_MS = 500
SEED = None

rng = np.random.default_rng(SEED)

# ----------------------------------------------------------------------------
# 2. PARSE MAP
# ----------------------------------------------------------------------------
ROWS, COLS = len(MAP_ASCII), len(MAP_ASCII[0])
assert all(len(r) == COLS for r in MAP_ASCII), "All map rows must have equal length"

free = np.array([[ch != '#' for ch in row] for row in MAP_ASCII])
cells = [(r, c) for r in range(ROWS) for c in range(COLS) if free[r, c]]
idx_of = {cell: i for i, cell in enumerate(cells)}
N = len(cells)
cell_rc = np.array(cells, dtype=float)

SHOW_START_MARKS = START_CELLS is not None
start_cells = list(START_CELLS) if START_CELLS is not None else list(cells)
assert len(set(start_cells)) == len(start_cells), "START_CELLS must not contain duplicates"
assert all(s in idx_of for s in start_cells), "Every START_CELLS entry must be a free cell"

DIRS = [(0, 1), (0, -1), (-1, 0), (1, 0)]            # order = E, W, N, S
DIR_NAMES = ["East", "West", "North", "South"]


def is_free(r, c):
    return 0 <= r < ROWS and 0 <= c < COLS and free[r, c]


# ----------------------------------------------------------------------------
# 3. HMM MODEL
# ----------------------------------------------------------------------------
obs_table = np.array([[1 if is_free(r + dr, c + dc) else 0 for dr, dc in DIRS]
                      for r, c in cells], dtype=int)

ALL_E = np.array([[(i >> 3) & 1, (i >> 2) & 1, (i >> 1) & 1, i & 1] for i in range(16)])
BIT_WEIGHTS = np.array([8, 4, 2, 1])

T = np.zeros((N, N))
for i, (r, c) in enumerate(cells):
    nbrs = [idx_of[(r + dr, c + dc)] for dr, dc in DIRS if is_free(r + dr, c + dc)]
    if nbrs:
        T[i, nbrs] = 1.0 / len(nbrs)
    else:
        T[i, i] = 1.0
assert np.allclose(T.sum(1), 1.0)
T_cum = np.cumsum(T, axis=1)


def report_connectivity():
    seen, q = {cells[0]}, deque([cells[0]])
    while q:
        r, c = q.popleft()
        for dr, dc in DIRS:
            n = (r + dr, c + dc)
            if is_free(*n) and n not in seen:
                seen.add(n)
                q.append(n)
    isolated = [c for c in cells if c not in seen]
    if isolated:
        print(f"Note: free cells not connected to the main region: {isolated}")


report_connectivity()

# Uniform prior over the start cells (all free cells by default)
start_idx = np.array([idx_of[s] for s in start_cells])
prior = np.zeros(N)
prior[start_idx] = 1.0 / len(start_idx)
assert np.isclose(prior.sum(), 1.0)
P_START = 1.0 / len(start_idx)

with np.errstate(divide='ignore'):
    logT = np.log(T)                  # -inf where a move is impossible
    logprior = np.log(prior)


def sensor_table(x_idx, eps):
    """P(e | x) for all 16 e.  Returns Hamming distances (16,) and probabilities (16,)."""
    d = (ALL_E != obs_table[x_idx][None, :]).sum(1)
    return d, (eps ** d) * ((1 - eps) ** (4 - d))


def sample_noisy_obs(true_obs, eps):
    flips = rng.random(true_obs.shape) < eps
    return np.bitwise_xor(true_obs, flips.astype(int))


def likelihood(z, eps):
    d = (z[:, None, :] != obs_table[None, :, :]).sum(-1)
    return (eps ** d) * ((1 - eps) ** (4 - d))


def bayes_update(pred, lik):
    post = pred * lik
    s = post.sum(1, keepdims=True)
    return np.where(s > 0, post / np.maximum(s, 1e-300), pred)


def argmax_estimate(B):
    ties = B >= B.max(axis=1, keepdims=True) * (1 - 1e-9)
    return (ties * rng.random(B.shape)).argmax(axis=1)


# ----------------------------------------------------------------------------
# 4. SIMULATION  (K independent runs in parallel: Bayes filter + Viterbi)
# ----------------------------------------------------------------------------
class Sim:
    def __init__(self, K, eps):
        self.K = K
        self.reset(eps)

    def reset(self, eps):
        self.t = 0                                    # observation number = t + 1
        self.true = rng.choice(start_idx, size=self.K)    # uniform over the start cells
        self.true_hist = [self.true.copy()]           # AP : actual path
        self.errs, self.accs = [], []
        self.B = np.tile(prior, (self.K, 1))
        self.delta, self.psi = None, []               # Viterbi tables
        self.observe(eps)

    # ---- Viterbi -----------------------------------------------------------
    def viterbi_update(self, ll):
        """delta_t(j) = max_i [delta_{t-1}(i) + log T(i,j)] + log P(e_t | j)."""
        if self.delta is None:
            d = logprior[None, :] + ll
        else:
            cand = self.delta[:, :, None] + logT[None, :, :]      # (K, N, N)
            self.psi.append(cand.argmax(axis=1))                  # best predecessor of each state
            d = cand.max(axis=1) + ll
        mx = d.max(axis=1, keepdims=True)
        mx = np.where(np.isfinite(mx), mx, 0.0)
        self.delta = d - mx                                        # rescale (no underflow)

    def viterbi_path(self):
        """CP : most likely path x_1..x_t given e_1..e_t, shape (t+1, K)."""
        ar = np.arange(self.K)
        cur = self.delta.argmax(axis=1)
        path = [cur]
        for psi in reversed(self.psi):
            cur = psi[ar, cur]
            path.append(cur)
        return np.array(path[::-1])

    # ---- filtering + scoring -----------------------------------------------
    def observe(self, eps):
        self.z = sample_noisy_obs(obs_table[self.true], eps)
        lik = likelihood(self.z, eps)
        self.B = bayes_update(self.B, lik)
        self.est = argmax_estimate(self.B)
        self.errs.append(np.abs(cell_rc[self.est] - cell_rc[self.true]).sum(axis=1))
        with np.errstate(divide='ignore'):
            self.viterbi_update(np.log(lik))
        self.cp = self.viterbi_path()                               # (t+1, K)
        ap = np.array(self.true_hist)                               # (t+1, K)
        self.accs.append((self.cp == ap).mean(axis=0))              # sum(AP==CP) / t

    def step(self, eps):
        self.t += 1
        u = rng.random(self.K)
        nxt = (u[:, None] > T_cum[self.true]).sum(axis=1)
        self.true = np.minimum(nxt, N - 1)
        self.true_hist.append(self.true.copy())
        self.B = self.B @ T
        self.observe(eps)


def run_mc(eps):
    """N_TRIALS runs of N_OBS observations -> averaged error curve and path-accuracy curve (%)."""
    mc = Sim(N_TRIALS, eps)
    for _ in range(N_OBS - 1):
        mc.step(eps)
    return np.array(mc.errs).mean(axis=1), np.array(mc.accs).mean(axis=1) * 100


# ----------------------------------------------------------------------------
# 5. WINDOW 1 : map + tables + controls
# ----------------------------------------------------------------------------
fig1 = plt.figure(figsize=(16, 10))
if SHOW_START_MARKS:
    fig1.suptitle(f"HMM / Markov Localization - start: {len(start_cells)} marked cells, "
                  f"P(x_0) = 1/{len(start_cells)} = {P_START:.2f} each | {N_OBS} observations per run")
else:
    fig1.suptitle(f"HMM / Markov Localization - start: uniform over all {N} free cells, "
                  f"P(x_0) = 1/{N} = {P_START:.3f} each | {N_OBS} observations per run")
ax_map = fig1.add_axes([0.03, 0.62, 0.55, 0.27])
ax_path = fig1.add_axes([0.03, 0.43, 0.55, 0.13])
ax_trans = fig1.add_axes([0.03, 0.19, 0.55, 0.19])
ax_sens = fig1.add_axes([0.63, 0.05, 0.35, 0.84])
ax_slider = fig1.add_axes([0.10, 0.125, 0.40, 0.025])
ax_step = fig1.add_axes([0.06, 0.02, 0.12, 0.06])
ax_run = fig1.add_axes([0.21, 0.02, 0.12, 0.06])
ax_reset = fig1.add_axes([0.36, 0.02, 0.12, 0.06])

eps_slider = Slider(ax_slider, "Noise ε", 0.0, 0.5, valinit=EPS_INIT, valstep=0.01)
sim = Sim(1, eps_slider.val)                    # the single interactive run

ax_map.imshow(np.where(free, 1.0, 0.55), cmap='gray', vmin=0, vmax=1, interpolation='nearest')
heat = ax_map.imshow(np.ma.masked_array(np.zeros((ROWS, COLS)), mask=~free),
                     cmap='Blues', vmin=0, vmax=1, alpha=0.85, interpolation='nearest')
ax_map.set_xticks(np.arange(-.5, COLS, 1), minor=True)
ax_map.set_yticks(np.arange(-.5, ROWS, 1), minor=True)
ax_map.grid(which='minor', color='k', linewidth=0.8)
ax_map.set_xticks(range(COLS))
ax_map.set_yticks(range(ROWS))
ax_map.tick_params(which='both', length=0)

# mark the start cells with their prior probability (only when a restricted list is used)
if SHOW_START_MARKS:
    for n, (r, c) in enumerate(start_cells, 1):
        ax_map.add_patch(Circle((c, r), 0.42, fill=False, ec='k', lw=1.8, ls='--', zorder=3))
        ax_map.text(c, r - 0.28, f"S{n}  P={P_START:.2f}", fontsize=6.5, fontweight='bold',
                    ha='center', va='center', zorder=7)
start_mark, = ax_map.plot([], [], '*', ms=16, mfc='gold', mec='k', zorder=4)   # where THIS run began

labels = {cell: ax_map.text(cell[1], cell[0] + 0.30, "", ha='center', va='center', fontsize=6.5)
          for cell in cells}
trail, = ax_map.plot([], [], '-', color='red', lw=1.6, alpha=0.7, zorder=4)
vtrail, = ax_map.plot([], [], '--', color='green', lw=1.6, marker='.', ms=5, zorder=4)
robot_dot, = ax_map.plot([], [], 'o', ms=14, mfc='red', mec='k', zorder=5)
est_mark, = ax_map.plot([], [], 'X', ms=11, mfc='lime', mec='k', zorder=6)
title_txt = ax_map.set_title("", fontsize=9)

btn_step = Button(ax_step, "Step")
btn_run = Button(ax_run, "Run")
btn_reset = Button(ax_reset, "Reset")
running = {"on": False}
timer = fig1.canvas.new_timer(interval=RUN_INTERVAL_MS)


def belief_grid():
    g = np.zeros((ROWS, COLS))
    for i, (r, c) in enumerate(cells):
        g[r, c] = sim.B[0, i]
    return g


def draw_sensor_table():
    ax_sens.clear()
    ax_sens.axis('off')
    x = int(sim.true[0])
    eps = eps_slider.val
    d, p = sensor_table(x, eps)
    got = int(sim.z[0] @ BIT_WEIGHTS)
    rows = [[" ".join(map(str, ALL_E[i])), int(d[i]), f"{p[i]:.5f}"] for i in range(16)]
    rows.append(["sum", "", f"{p.sum():.5f}"])
    colors = [["white"] * 3 for _ in rows]
    for i in range(16):
        if d[i] == 0:
            colors[i] = ["#c8f7c5"] * 3
    colors[got] = ["#fff3a0"] * 3
    tbl = ax_sens.table(cellText=rows, colLabels=["e_t  (E W N S)", "Hamming d", "P(e_t | x_t)"],
                        cellColours=colors, cellLoc='center', bbox=[0, 0, 1, 0.90])
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9)
    r, c = cells[x]
    xb = obs_table[x]
    ax_sens.set_title(f"SENSOR MODEL  P(e_t | x_t)\n"
                      f"x_t=({r},{c}),  true bits E W N S = {xb[0]} {xb[1]} {xb[2]} {xb[3]},  ε={eps:.2f}\n"
                      f"green = noise-free e_t, yellow = e_t received now", fontsize=9)


def draw_transition_table():
    ax_trans.clear()
    ax_trans.axis('off')
    x = int(sim.true[0])
    r, c = cells[x]
    nb = [(DIR_NAMES[k], (r + dr, c + dc)) for k, (dr, dc) in enumerate(DIRS) if is_free(r + dr, c + dc)]
    k = len(nb)
    if k:
        rows = [[f"({a},{b})", name, f"1/{k} = {1 / k:.4f}"] for name, (a, b) in nb]
    else:
        rows = [[f"({r},{c})", "stay (no free neighbour)", "1.0000"]]
    rows.append(["every other cell", "-", "0"])
    tbl = ax_trans.table(cellText=rows,
                         colLabels=["x_{t+1}  (row,col)", "direction", "P(x_{t+1} | x_t)"],
                         cellLoc='center', bbox=[0, 0, 1, 0.78])
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9)
    ax_trans.set_title(f"TRANSITION MODEL  P(x_(t+1) | x_t)  for x_t=({r},{c}):  "
                       f"{k} free neighbour(s) -> each gets 1/{k if k else 1}", fontsize=9)


def draw_path_table():
    """Actual path vs Viterbi (computed) path for the most recent PATH_W steps, plus match bits."""
    ax_path.clear()
    ax_path.axis('off')
    n = sim.t + 1
    ap = [int(h[0]) for h in sim.true_hist]
    cp = [int(v) for v in sim.cp[:, 0]]
    lo = max(0, n - PATH_W)
    fmt = lambda i: f"({cells[i][0]},{cells[i][1]})"
    hdr = ["step i"] + [str(i + 1) for i in range(lo, n)]
    act = ["Actual path"] + [fmt(ap[i]) for i in range(lo, n)]
    est = ["Viterbi path"] + [fmt(cp[i]) for i in range(lo, n)]
    mat = ["AP == CP"] + ["1" if ap[i] == cp[i] else "0" for i in range(lo, n)]
    cols = [["white"] * len(hdr), ["white"] * len(hdr),
            ["white"] + ["#c8f7c5" if m == "1" else "#f7c5c5" for m in mat[1:]]]
    tbl = ax_path.table(cellText=[act, est, mat], colLabels=hdr, cellColours=cols,
                        cellLoc='center', bbox=[0, 0, 1, 0.72])
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8)
    correct = sum(a == c for a, c in zip(ap, cp))
    ax_path.set_title(f"VITERBI PATH vs ACTUAL PATH (last {min(PATH_W, n)} of {n} steps)   "
                      f"path accuracy = {correct}/{n} = {100 * correct / n:.0f}%", fontsize=9)


def redraw_main():
    g = belief_grid()
    heat.set_data(np.ma.masked_array(g, mask=~free))
    heat.set_clim(0, max(g.max(), 1e-6))
    for (r, c), txt in labels.items():
        txt.set_text(f"{g[r, c]:.2f}" if g[r, c] >= 0.01 else "")
    tr, tc = cell_rc[sim.true[0]]
    er, ec = cell_rc[sim.est[0]]
    robot_dot.set_data([tc], [tr])
    sr, sc = cell_rc[int(sim.true_hist[0][0])]            # start cell of this run
    start_mark.set_data([sc], [sr])
    est_mark.set_data([ec], [er])
    pr = cell_rc[[int(h[0]) for h in sim.true_hist]]
    trail.set_data(pr[:, 1], pr[:, 0])
    vp = cell_rc[sim.cp[:, 0]]                                # Viterbi path, re-computed every scan
    vtrail.set_data(vp[:, 1] + 0.12, vp[:, 0] + 0.12)         # tiny offset so both lines stay visible
    title_txt.set_text(f"observation {sim.t + 1}/{N_OBS}   true=({int(tr)},{int(tc)})   "
                       f"argmax est=({int(er)},{int(ec)})   Manhattan err={sim.errs[-1][0]:.0f}\n"
                       f"red = actual path, green dashed = Viterbi path "
                       f"(path accuracy {100 * sim.accs[-1][0]:.0f}%),  gold star = this run's start")
    draw_sensor_table()
    draw_transition_table()
    draw_path_table()
    fig1.canvas.draw_idle()


# ----------------------------------------------------------------------------
# 6. WINDOW 2 : error (top) and Viterbi path accuracy (bottom); 400-run averages
# ----------------------------------------------------------------------------
fig2 = plt.figure(figsize=(14, 9))
fig2.suptitle("HMM filtering - localization problem")
ax_mc = fig2.add_axes([0.08, 0.57, 0.86, 0.32])
ax_pa_mc = fig2.add_axes([0.08, 0.13, 0.86, 0.32])
ax_btn_rerun = fig2.add_axes([0.30, 0.02, 0.22, 0.05])
ax_btn_clear = fig2.add_axes([0.56, 0.02, 0.22, 0.05])
btn_rerun = Button(ax_btn_rerun, f"Re-run current ε ({N_TRIALS} runs)")
btn_clear = Button(ax_btn_clear, "Remove extra ε curves")

LINE_STYLES = ['-', '--', (0, (1, 1)), '-.', (0, (4, 1, 1, 1))]
MC_COLORS = list(plt.cm.tab10.colors)
mc_store = {}          # eps -> (mean error curve, mean path-accuracy curve)
mc_style = {}          # eps -> style index (preset eps get 0..4, extra eps get the next ones)
for k, e in enumerate(PRESET_EPS):
    mc_style[round(e, 2)] = k


def draw_mc():
    ts = np.arange(1, N_OBS + 1)
    cur = round(eps_slider.val, 2)
    ax_mc.clear()
    ax_pa_mc.clear()
    for e in sorted(mc_store, reverse=True):
        err, acc = mc_store[e]
        k = mc_style[e]
        kw = dict(color=MC_COLORS[k % len(MC_COLORS)], ls=LINE_STYLES[k % len(LINE_STYLES)],
                  lw=2.8 if e == cur else 1.3, label=f"ε = {e:.2f}")
        ax_mc.plot(ts, err, **kw)
        ax_pa_mc.plot(ts, acc, **kw)
    ax_mc.set_xlim(0, N_OBS)
    ax_mc.set_ylim(bottom=0)
    ax_mc.set_xlabel("Number of observations")
    ax_mc.set_ylabel("Localization error")
    ax_mc.set_title(f"Localization error - average of {N_TRIALS} runs (thick = current ε)")
    ax_mc.legend(loc='upper right', frameon=False, fontsize=8)
    ax_mc.grid(alpha=0.3)
    ax_pa_mc.set_xlim(0, N_OBS)
    ax_pa_mc.set_ylim(0, 105)
    ax_pa_mc.set_xlabel("Number of observations (t)")
    ax_pa_mc.set_ylabel("Path accuracy (%)")
    ax_pa_mc.set_title(f"Viterbi path accuracy - average of {N_TRIALS} runs")
    ax_pa_mc.legend(loc='lower right', frameon=False, fontsize=8)
    ax_pa_mc.grid(alpha=0.3)
    fig2.canvas.draw_idle()


def compute_eps(e, force=False):
    """Run N_TRIALS runs for this eps (if not already stored) and store its averaged curves."""
    e = round(e, 2)
    if force or e not in mc_store:
        print(f"running {N_TRIALS} runs for eps={e:.2f} ...")
        mc_store[e] = run_mc(e)
        if e not in mc_style:
            mc_style[e] = len(mc_style)


def compute_current(force=False):
    compute_eps(eps_slider.val, force)
    draw_mc()


# ----------------------------------------------------------------------------
# 7. CALLBACKS
# ----------------------------------------------------------------------------
pending = {"eps": False}


def stop_run():
    running["on"] = False
    btn_run.label.set_text("Run")
    timer.stop()


def do_step(_=None):
    if sim.t >= N_OBS - 1:
        stop_run()
        return
    sim.step(eps_slider.val)
    redraw_main()
    if sim.t >= N_OBS - 1:
        stop_run()
        fig1.canvas.draw_idle()


def do_run(_=None):
    if running["on"]:
        stop_run()
    elif sim.t < N_OBS - 1:
        running["on"] = True
        btn_run.label.set_text("Pause")
        timer.start()
    fig1.canvas.draw_idle()


def do_reset(_=None):
    stop_run()
    sim.reset(eps_slider.val)
    redraw_main()


def on_eps_change(v):
    """Slider moved: restart the single run with the new eps; the 400 runs start on release."""
    stop_run()
    sim.reset(v)
    redraw_main()
    draw_mc()                         # re-highlight (thick line) while dragging
    pending["eps"] = True


def on_release(event):
    if pending["eps"]:
        pending["eps"] = False
        compute_current()             # 400 runs for the new eps (skipped if already computed)


def do_rerun(_=None):
    compute_current(force=True)


def do_clear(_=None):
    """Keep only the preset eps curves; remove curves added by moving the slider."""
    keep = {round(e, 2) for e in PRESET_EPS}
    for e in list(mc_store):
        if e not in keep:
            del mc_store[e]
            del mc_style[e]
    draw_mc()


timer.add_callback(do_step)
btn_step.on_clicked(do_step)
btn_run.on_clicked(do_run)
btn_reset.on_clicked(do_reset)
btn_rerun.on_clicked(do_rerun)
btn_clear.on_clicked(do_clear)
eps_slider.on_changed(on_eps_change)
fig1.canvas.mpl_connect('button_release_event', on_release)

# ---- start-up: compute the preset curves (400 runs each), then show everything
print(f"Computing preset curves for eps = {PRESET_EPS} ({N_TRIALS} runs each) ...")
for e in PRESET_EPS:
    compute_eps(e)
compute_eps(eps_slider.val)           # in case EPS_INIT is not one of the presets

redraw_main()
draw_mc()
plt.show()