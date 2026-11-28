# 🎯 CartPole · Double DQN

<img src="https://dornhub.eu.org/resources/images/TonhTzeAI/TonhTzeAI-logo-v1-light.svg" alt="TonhTzeAI-logo-v1-light" width="400"><img src="https://dornhub.eu.org/resources/images/TonhTzeAI/TonhTzeAI-logo-v1-dark.svg" alt="TonhTzeAI-logo-v1-dark" width="400">

**Repository**: <https://github.com/cgy22/cart-pole>  
**Live demo**: <https://cgy22.github.io/cart-pole/>  
**Report**: [`report/report.docx`](report/report.docx) · **Code**: [`src/`](src/)

---

## ℹ️ About the Project

A Double DQN agent that balances a pole on a cart, written in PyTorch against Gymnasium's `CartPole-v1`. The interesting part is not "it reaches 500" — the benchmark truncates at 500 steps, so a policy that merely survives to the cut-off scores just as well as one that would balance forever.

So the task was split: train under the standard 500-step cap, then **re-evaluate the same weights with the time limit lifted** — 2 000, 5 000, and 20 000 steps (400 seconds). All five seeds run to every cap without a single fall, and a 20 000-step rollout shows the pole angle settling at |θ| ≈ 0.15° with a flat moving-average envelope. That is the actual answer to "keep it up as long as possible".

The project ships a self-contained browser visualiser: the trained weights (17 410 parameters) and Gymnasium's rigid-body equations are re-implemented in JavaScript, so you can watch the agent balance, fight it manually, or watch a random policy fail in ~20 steps.

**Headline results**

| Metric | Result |
| :--- | :--- |
| Standard benchmark (500-step cap) | **5 / 5 seeds** reach 500/500, 100 episodes each, 100 % cap rate |
| 2 000-step cap | **5 / 5 seeds**, 30 episodes, 100 % cap rate |
| 5 000-step cap | **5 / 5 seeds**, 30 episodes, 100 % cap rate |
| 20 000-step cap (400 s) | **3 / 3 seeds**, 5 episodes, 100 % cap rate |
| Steady-state pole angle | **0.15°** during the long rollout, no growing oscillation |
| Training budget | 5 seeds × 300 k steps, **66 minutes** total on CPU |

---

## ✨ Features

| Category | Detail |
| :--- | :--- |
| **Algorithm** | Double DQN: replay buffer, target network (Polyak τ = 0.005), Huber loss, gradient clipping, ε-greedy with linear decay, cosine LR annealing |
| **Environment** | Gymnasium `CartPole-v1`, plus two extra ids with the *same physics* but a 2 000-step and unlimited time limit |
| **Reproducibility** | 5 seeds, JSONL logs per run, `config.json` / `summary.json` / checkpoints for every run, hyper-parameters dumped next to the weights |
| **Evaluation** | Greedy policy over 100 / 30 / 5 episodes at four different time limits; cap rate is reported alongside the mean |
| **Visualiser** | One 2.8 MB HTML file: live canvas playfield (AI / random / manual), Q-value bars, episode history, all figures inlined |
| **Portability of the policy** | Weights exported to JSON and re-implemented in JS; verified against PyTorch on 24 states (argmax 24/24, relative error 3.2 × 10⁻⁶) |

---

## 📦 Project Layout

```
cart-pole/
├─ src/
│  ├─ envs.py             CartPole factories + the MDP description (MDP_SPEC)
│  ├─ networks.py         Q network 4-128-128-2, orthogonal init
│  ├─ replay.py           uniform replay buffer (100 k)
│  ├─ dqn.py              Double DQN agent (target net, Huber, clipping, stats gating)
│  ├─ train.py            training entry point (JSONL logs, checkpoints, cosine LR, optional XPU)
│  ├─ evaluate.py         greedy evaluation over any time limit, trajectory export
│  ├─ render.py           rollout → GIF (Gymnasium's own renderer)
│  ├─ plot.py             reward / loss / trajectory figures
│  └─ train_common.py     device selection, autocast, synchronised timing, thread caps
├─ tools/
│  ├─ smoke_test.py       end-to-end self-check
│  ├─ bench_device.py     CPU/XPU × batch × hidden step-time grid
│  ├─ diag_latency.py     per-step breakdown: update / act / env
│  ├─ diag_sync.py        what the .item() syncs and clip_grad_norm cost
│  ├─ eval_all.py         batch evaluation + cross-seed aggregation
│  ├─ make_report_data.py every number in the report → results/report_data.json
│  ├─ make_figures.py     report figures
│  ├─ export_policy.py    checkpoint → viz/policy.json (weights + test vectors)
│  ├─ build_visualizer.py assemble the self-contained index.html
│  ├─ verify_visualizer.js Node check that the JS forward matches PyTorch
│  └─ md_to_docx.py       report.md → report.docx
├─ viz/                   policy.json + HTML template
├─ results/               per-run logs, checkpoints, evaluations, tuning runs
├─ figs/                  report figures + demo.gif
├─ report/                report.md / report.docx
├─ index.html             self-contained GitHub Pages page
├─ .nojekyll              tells GitHub Pages to skip Jekyll
└─ requirements.txt
```

---

## 🚀 Quick Start

```powershell
python -m pip install "gymnasium[classic-control]" pillow   # torch is already installed
python -m tools.smoke_test --device cpu                     # 10-second sanity check
python -m src.train --seed 0 --steps 300000 --horizon 500 --tag phaseA
python -m src.evaluate --ckpt results/phaseA_seed0/ckpt_best.pt --episodes 100 --horizon 500
```

Open `index.html` in any browser, or visit <https://cgy22.github.io/cart-pole/> — no server, no dependencies.

---

## 🎯 The MDP — Five Elements

CartPole is a discrete-action, continuous-state, deterministic episodic task.

### State space **S**

```
s = (x, ẋ, θ, θ̇) ∈ ℝ⁴
```

| Component | Meaning | Range |
| :--- | :--- | :--- |
| `x` | cart position (m) | observation bound [-4.8, 4.8]; episode ends outside ±2.4 |
| `ẋ` | cart velocity (m/s) | unbounded in theory, ±3 in practice |
| `θ` | pole angle from vertical (rad) | observation bound [-0.418, 0.418] (±24°); episode ends outside ±12° |
| `θ̇` | pole angular velocity (rad/s) | unbounded in theory, ±3 in practice |

Initial state s₀ ~ U(-0.05, 0.05)⁴, independent per component. The state is four real numbers, so the Q network is a 4 → 128 → 128 → 2 MLP.

### Action space **A**

```
A = {0, 1}
```

0 pushes the cart left with a constant force, 1 pushes right. Two discrete actions — exactly the setting DQN handles directly (continuous control would need DDPG/SAC). Control period 0.02 s, i.e. 50 Hz.

### Transition probability **P**

```
P(s′ | s, a) = 1[ s′ = f(s, a) ]
```

The environment is **deterministic**: given (s, a) the next state follows from the cart-pole rigid-body dynamics, integrated with semi-implicit Euler, τ = 0.02 s, two sub-steps per control step. Randomness enters only through the initial-state sampling and the ε-greedy policy.

### Reward **R**

```
R(s, a, s′) = 1    (per surviving step)
```

The Gymnasium default: +1 for every step the pole stays up, nothing after termination. This makes the episode return *identical* to the balancing time. A classic Sutton & Barto variant (0 on survival, −1 on failure) is implemented behind `--sutton-barto-reward` as a control.

### Discount factor **γ**

```
γ = 0.99
```

Effective horizon 1/(1−γ) ≈ 100 steps (2 s), long enough to "see" a falling pole. γ = 0.999 pushes Q magnitudes past 1000 and amplifies TD error — in early tuning that made divergence *more* likely, not less.

### Termination and truncation

| Condition | Threshold | Kind |
| :--- | :--- | :--- |
| pole falls | θ outside ±12° (0.2095 rad) | true terminal (failure) |
| cart leaves track | x outside ±2.4 | true terminal (failure) |
| time limit | 500 (standard) / 2 000 / unlimited | truncation, not a failure |

---

## 🧠 Algorithm

**DQN** approximates the action-value function with a network and regresses towards a bootstrapped target:

```
y = r + γ (1 − d) · max_a′ Q_θ⁻(s′, a′)
L(θ) = E[ Huber( Q_θ(s, a) − y ) ]
```

**Double DQN** decouples action selection from evaluation, removing the max-operator's overestimation bias:

```
y = r + γ (1 − d) · Q_θ⁻( s′, argmax_a′ Q_θ(s′, a′) )
```

The online network picks the action, the target network scores it. This is on by default (`--no-double` disables it for comparison).

**Target network** follows by Polyak averaging with τ = 0.005 (time constant ≈ 200 steps):

```
θ⁻ ← (1 − τ)·θ⁻ + τ·θ
```

Hard copies every 500 steps were measurably worse (configs A vs B below).

### Engineering choices that mattered

| Measure | Setting | Why |
| :--- | :--- | :--- |
| Orthogonal init | hidden gain √2, head 0.01 | keeps initial Q small; DQN's target is built from its own output |
| Huber loss | SmoothL1, β = 1 | linearises outliers in the TD error |
| Gradient clipping | global norm ≤ 10 | stops one bad batch from moving the weights far |
| ε schedule | 1.0 → 0.05 over 15 k steps | explore early, keep 5 % exploration later |
| Cosine LR annealing | 5e-4 → 5e-5 over the whole run | **the single most effective anti-collapse measure** |
| `stats=False` | loss read every 100 steps | avoids three `.item()` syncs per step (see the XPU section) |
| Truncation handling | `done = terminated or truncated` | no bootstrap at the time limit; keeps the target consistent with the evaluation protocol |

---

## ⚙️ Hyper-parameters

| Hyper-parameter | Value |
| :--- | :--- |
| Network | 4 → 128 → 128 → 2, ReLU, 17 410 parameters |
| Optimiser | AdamW, lr 5e-4 → 5e-5 (cosine), weight decay 0, `foreach=False` |
| Batch / buffer | 256 / 100 000 |
| Discount γ | 0.99 |
| Target network | Polyak, τ = 0.005 every step |
| Loss / clipping | SmoothL1 / grad-norm 10 |
| ε schedule | 1.0 → 0.05, linear over 15 000 steps |
| Learning starts | 1 000 steps |
| Training length | 300 000 environment steps (one gradient update per step) |
| Seeds | 0, 1, 2, 3, 4 |
| Evaluation | every 10 000 steps, ε = 0, 20 episodes; best mean → `ckpt_best.pt` |
| Device | CPU, single thread |

---

## 🖥️ Training Environment

### 🧾 Hardware

| Part | Specification |
| :--- | :--- |
| CPU | Intel Core Ultra 7 258V — 8 cores / 8 threads (4 P-cores + 4 LP E-cores), 2.2 GHz base, 12 MB L3 |
| GPU | Intel Arc 140V — 16 GB shared, 64 EUs, 8 subslices, no XMX units, driver 32.0.101.8860, Level Zero 1.15.38308 |
| OS | Windows 11 Pro for Workstations, build 26340 |

### 🧰 Software Stack

| Component | Version |
| :--- | :--- |
| Python | 3.15.0 (x64) |
| PyTorch | 2.15.0+xpu |
| Gymnasium | 1.4.0 (`pygame-ce` 2.5.8 backend) |
| numpy | 2.5.4 |
| Matplotlib | 3.11.2 |
| Pillow | 13.0.0 |

---

## 🧪 Experiments

### 🔍 Tuning: six configurations, one seed, 120–150 k steps

| Config | lr | batch | Target net | Clip | Best eval | Final eval |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| A | 5e-4 | 128 | hard / 500 | 10 | 500 | 228 |
| B | 5e-4 | 128 | Polyak 0.005 | 10 | 500 | 345 |
| C | 3e-4 | 128 | hard / 1000 | 10 | 500 | 81 |
| D | 1e-3 → 1e-4 | 128 | Polyak 0.005 | 1.0 | 220 | 151 |
| **E** | **5e-4 → 5e-5** | **256** | **Polyak 0.005** | **10** | **500** | **500** |
| F | 1e-3 → 1e-4 | 256 | Polyak 0.005 | 1.0 | 500 | 152 |

Three conclusions: Polyak beats hard copies; batch 256 beats 128; cosine annealing is what stops the late collapse. E was adopted as the final configuration (extended from 120 k to 300 k steps).

### ① Main run — 5 seeds, 500-step cap, 300 k steps

| Run | Seed | Wall clock | Throughput | Best eval (steps @ step) | Final eval |
| :--- | :--- | :--- | :--- | :--- | :--- |
| phaseA_seed0 | 0 | 815 s | 368 step/s | 500 @ 100 k | 188 |
| phaseA_seed1 | 1 | 805 s | 373 step/s | 500 @ 140 k | 500 |
| phaseA_seed2 | 2 | 805 s | 373 step/s | 500 @ 120 k | 419 |
| phaseA_seed3 | 3 | 809 s | 371 step/s | 500 @ 150 k | 129 |
| phaseA_seed4 | 4 | 731 s | 410 step/s | 500 @ 190 k | 500 |
| **mean ± std** | — | 793 s | 379 step/s | **500.0 ± 0.0** | — |

All five seeds reach the 500-step maximum between 100 k and 190 k steps. Total training time 66 minutes.

The "final eval" column spans 129–500: DQN keeps collapsing late in training. Checkpoints are chosen by evaluation mean, and statistics are reported over five seeds precisely because a single run's last checkpoint is not a reliable estimate.

### ② Long horizon — does it actually keep balancing?

| Evaluation cap | Episodes | Mean balancing time | Cap rate |
| :--- | :--- | :--- | :--- |
| 500 | 100 | 500.0 ± 0.0 | **100 %** |
| 2 000 | 30 | 2 000.0 ± 0.0 | **100 %** |
| 5 000 | 30 | 5 000.0 ± 0.0 | **100 %** |
| 20 000 | 5 | 20 000.0 ± 0.0 | **100 %** |

**No episode ever ended by falling** — every single one was cut off by the time limit.

![Long horizon](figs/long_horizon.png)

A 20 000-step (400 s) rollout: the pole makes one large recovery in the first 10 s (peaking at 11.59°, just inside the 12° bound), then holds |θ| ≈ 0.15° with a flat 20-second moving-average envelope. The cart parks at x ≈ 1.79 m and stays there.

### ③ Phase B — continue at a 2 000-step cap

Three seeds, warm-started from phase A, 100 k steps, lr 1e-4, ε 0.2 → 0.02: best evaluation reaches the 2 000-step cap, but the same late collapse appears (final evaluation 105 / 100 / 268). The bottleneck is DQN's value-estimation stability, not the time limit, so the main conclusions rest on phase A plus long-horizon evaluation.

---

## 📊 Results

![Reward curve](figs/reward_curve.png)

Thin lines: raw episode returns per seed. Thick lines: 20-episode rolling mean. Right panel: greedy evaluation curve, mean ± 1 std across seeds.

![Loss curve](figs/loss_curve.png)

The TD loss falls quickly and then oscillates at a low level without diverging — clipping and annealing doing their job.

![Short rollout](figs/trajectory.png)

A 500-step rollout: the pole oscillates within ±1°, the cart shuttles back and forth to feed the pole counter-acceleration — the textbook inverted-pendulum motion.

![Demo](figs/demo.gif)

---

## ⚡ CPU vs XPU — why the main run is on the CPU

Intuition says the Arc 140V should win. Measured, it loses — and the reason is specific.

Same code, same hyper-parameters, 60 000 steps:

| Device | Wall clock | Throughput |
| :--- | :--- | :--- |
| CPU (1 thread) | **85.6 s** | 701 step/s |
| Arc 140V (XPU) | 230.4 s | 260 step/s |

Per-step breakdown (batch 256, hidden 128, real env interaction):

| Stage | CPU | XPU |
| :--- | :--- | :--- |
| forward + backward | 0.56 ms | 1.0–1.5 ms |
| + `optimizer.step` | 1.25 ms | 1.8–3.1 ms |
| + `clip_grad_norm` (internal sync) | 1.77 ms | 2.8–4.8 ms |
| + three `.item()` calls | 2.14 ms | 2.8–4.9 ms |
| action selection (with `.item()`) | 0.026 ms | 0.264 ms |

Scaling batch from 128 to 1024 and hidden from 128 to 256 leaves the XPU time almost unchanged (3.7–4.5 ms/step). If this were a compute limit, time would grow with the work; it does not. The bottleneck is **≈ 150 µs of submission/synchronisation cost per kernel**, and a DQN step is ~30 small kernels. A 4-dimensional input layer is fractions of a MFLOP — the arithmetic never gets a chance.

Two useful side results:

* Reading the loss only every 100 steps (`stats=False`) removes three device→host syncs per step: **1.3–1.8 ms on XPU**, 0.37 ms on CPU. On by default.
* `torch.compile` is unavailable on this machine: no MSVC `cl.exe`, so Inductor fails on both CPU and XPU with `Failed to find C compiler`. With a toolchain, the 30 kernels could be fused and the device choice would need re-measuring.

The XPU path is kept and obeys all five hardware constraints: `foreach=False` for AdamW and `clip_grad_norm_`, no `channels_last`, bf16 autocast opt-in without GradScaler, `torch.xpu.synchronize()` before any timing plus warmup, and no parallel CPU training while an XPU run is alive (Level Zero errors 39/40/20 are caused by CPU saturation, not by the driver).

---

## 🔍 Discussion

**DQN collapses periodically.** The training curves show repeated "hit 500, fall back to 100" cycles — the deadly triad (function approximation + bootstrapping + off-policy data) amplifying TD error. Double DQN, the target network, Huber loss, clipping and annealing postpone and shorten the collapse but do not cure it: 3 of 5 seeds had fallen by the 300 k-step mark. This is handled as engineering, not as a bug — best checkpoint by evaluation mean, statistics over five seeds, and both "best" and "final" columns reported.

**The policy parks the cart at the edge.** In the long rollout the cart settles at x ≈ 1.79 m, only 0.6 m from the 2.4 m failure boundary. That solution is valid under CartPole's evaluation protocol (tiny initial perturbation, no external force) but it is not robust: add a random push or widen the initial-state distribution and this "lean on the edge" policy would break first. A position penalty in the reward, or domain randomisation over the initial state, is the obvious next step.

**The 500-step cap cuts both ways.** It makes episodes shorter and samples more reusable, but it also allows "surviving to the cut-off" to be an optimal-looking strategy. The 20 000-step evaluation shows this did not happen here — but that guarantee comes from the evaluation, not from the training objective.

---

## 🖼️ Interactive Visualiser

`index.html` is a single self-contained file (2.8 MB, no server, no CDN) and doubles as the GitHub Pages entry point:

* **Live playfield** — canvas drawing of the track, ±2.4 m bounds, ±12° angle guides, cart and pole.
* **Three modes** — the trained policy, a random policy, and manual control with ← →.
* **Honest physics** — the same equations and constants as `gymnasium.envs.classic_control.cartpole`, including the two half-steps of semi-implicit Euler.
* **Instrumentation** — step counter, simulated time, |θ|, cart position, live Q(left)/Q(right) bars, and a strip of recent episode lengths.
* **Time-limit selector** — 500 / 2 000 / 20 000 / unlimited, so the cap argument can be seen rather than read.

The policy runs as plain JavaScript matrix products. `tools/verify_visualizer.js` loads the page in Node with a DOM stub and compares the JS forward pass against Q values exported from PyTorch: **24/24 argmax agreement, relative error 3.2 × 10⁻⁶** (the residual is fp32 vs fp64 accumulation).

Rebuild it with:

```powershell
python -m tools.export_policy --ckpt results/phaseA_seed0/ckpt_best.pt
python -m tools.build_visualizer
node tools/verify_visualizer.js index.html
```

### 🌐 GitHub Pages

The page is served straight from the repository root — no build step, no workflow:

1. Push `index.html`, `.nojekyll` and `figs/` to `main`.
2. **Settings → Pages → Build and deployment** → *Deploy from a branch*.
3. Branch `main`, folder `/ (root)` → Save.
4. The site goes live at <https://cgy22.github.io/cart-pole/>.

`.nojekyll` disables Jekyll so the file is served byte-for-byte. Everything the page needs —
weights, figures, favicon — is inlined, so there are no external requests at all.

---

## 🛠️ Reproducing from Source

```powershell
# 0) environment + self-check
python -m pip install "gymnasium[classic-control]" pillow
python -m tools.smoke_test --device cpu

# 1) phase A: five seeds, 300 k steps each (run them in parallel, one thread each)
python -m src.train --seed 0 --steps 300000 --horizon 500 --tag phaseA `
    --lr 5e-4 --lr-min 5e-5 --lr-decay-steps 300000 `
    --target-tau 0.005 --target-update 0 --batch-size 256 `
    --eval-every 10000 --eval-episodes 20

# 2) batch evaluation at 500 / 2000 / 5000
python -m tools.eval_all --pattern "results/phaseA_seed*/ckpt_best.pt" --label phaseA

# 3) the 20 000-step probe
python -m src.evaluate --ckpt results/phaseA_seed0/ckpt_best.pt --episodes 5 --horizon 20000

# 4) figures, demo, report data
python -m tools.make_figures
python -m src.render --ckpt results/phaseA_seed0/ckpt_best.pt --horizon 2000 --out figs/demo.gif
python -m tools.make_report_data

# 5) report + visualiser
python tools/md_to_docx.py report/report.md report/report.docx
python -m tools.export_policy && python -m tools.build_visualizer
```

Training takes about 13 minutes per seed on one CPU thread; five in parallel finish in ~14 minutes wall clock.

---

## ⚠️ Known Limitations

* DQN collapses periodically; the reported scores come from the best checkpoint per seed over five seeds, and the final-checkpoint numbers are listed alongside.
* The learned policy parks the cart near the track edge (x ≈ 1.79 m) and would be fragile under external perturbations.
* `torch.compile` cannot run here — no MSVC toolchain, so Inductor's CPU and XPU backends both abort.
* The Demo GIF and the visualiser checkpoints come from seed 0; other seeds produce equivalent policies but not byte-identical behaviour.
* `results/` keeps logs and checkpoints for all runs (a few hundred MB); delete the older ones freely.

---

## 📄 License

[MIT](LICENSE) — Copyright © 2026 TonhTze AI, Copyright © 2021-2026 Dorn Hub.

Gymnasium, PyTorch and the third-party libraries keep their own licenses.

---

## 🙏 Credits

* **CartPole** — Rich Sutton, Andrew Barto and Charles Anderson; the environment as shipped by Gymnasium (Farama Foundation)
* **DQN / Double DQN** — Mnih et al. (2015), van Hasselt, Guez & Silver (2016)
* PyTorch, NumPy, Matplotlib, Pillow, pygame-ce — their respective authors

---

## ©️ Copyright

Copyright © 2026 TonhTze AI. All rights reserved.  
Copyright © 2021-2026 Dorn Hub. All rights reserved.

A toast with Prickly Pear juice!

Dorn Hub

---
---

# 🎯 CartPole · Double DQN

<img src="https://dornhub.eu.org/resources/images/TonhTzeAI/TonhTzeAI-logo-v1-light.svg" alt="TonhTzeAI-logo-v1-light" width="400"><img src="https://dornhub.eu.org/resources/images/TonhTzeAI/TonhTzeAI-logo-v1-dark.svg" alt="TonhTzeAI-logo-v1-dark" width="400">

**仓库**：<https://github.com/cgy22/cart-pole>  
**在线演示**：<https://cgy22.github.io/cart-pole/>  
**报告**：[`report/report.docx`](report/report.docx) · **代码**：[`src/`](src/)

---

## ℹ️ 关于本项目

用 PyTorch 实现 Double DQN，在 Gymnasium 的 `CartPole-v1` 上训练小车倒立摆。真正有意思的地方不是"能跑到 500"——这个基准在第 500 步强制截断，所以一个只学会"撑到截断"的策略，和一个真的能永远平衡的策略，得分完全一样。

于是把任务拆成两段：先在标准 500 步上限下训练，再把**同一份权重**放到放宽了时限的环境里重测——2 000 步、5 000 步、20 000 步（400 秒）。5 个种子在每一个上限下都跑满，没有一个回合是因为倒杆结束的；20 000 步的 rollout 里杆角稳定在 |θ| ≈ 0.15°，滑动平均包络完全平坦。这才是"尽可能长时间平衡"的实际答案。

项目还附带一个自包含的浏览器可视化页面：训练好的权重（17 410 个参数）与 Gymnasium 的刚体方程被重新用 JavaScript 实现，可以直接看它稳住、手动跟它对抗、或者看随机策略平均 20 步就倒。

**核心结果**

| 指标 | 结果 |
| :--- | :--- |
| 标准基准（500 步上限） | **5 / 5 个种子**达到 500/500，每个 100 回合，cap rate 100% |
| 2 000 步上限 | **5 / 5 个种子**，30 回合，cap rate 100% |
| 5 000 步上限 | **5 / 5 个种子**，30 回合，cap rate 100% |
| 20 000 步上限（400 秒） | **3 / 3 个种子**，5 回合，cap rate 100% |
| 稳态杆角 | 长时 rollout 中 **0.15°**，振荡不增长 |
| 训练开销 | 5 个种子 × 30 万步，CPU 上共 **66 分钟** |

---

## ✨ 功能

| 类别 | 说明 |
| :--- | :--- |
| **算法** | Double DQN：经验回放、目标网络（Polyak τ = 0.005）、Huber 损失、梯度裁剪、ε 线性衰减、余弦退火 |
| **环境** | Gymnasium `CartPole-v1`，另外注册了两个**物理完全相同**、但时限为 2 000 步与无上限的环境 |
| **可复现** | 5 个种子，每个 run 都有 JSONL 日志、`config.json`、`summary.json`、checkpoint |
| **评估** | 贪心策略在四种时限下分别跑 100 / 30 / 5 回合，同时报告均值与 cap rate |
| **可视化** | 单个 2.8 MB 的 HTML：canvas 实时演示（AI / 随机 / 手动）、Q 值条、历史回合条、所有图内联 |
| **策略可移植** | 权重导出为 JSON 并在 JS 中复刻前向，用 24 个状态与 PyTorch 对拍（argmax 24/24，相对误差 3.2 × 10⁻⁶） |

---

## 📦 目录结构

```
cart-pole/
├─ src/
│  ├─ envs.py             环境工厂 + MDP 五要素定义（MDP_SPEC）
│  ├─ networks.py         Q 网络 4-128-128-2，正交初始化
│  ├─ replay.py           均匀经验回放（10 万）
│  ├─ dqn.py              Double DQN 智能体（目标网络、Huber、裁剪、统计门控）
│  ├─ train.py            训练入口（JSONL 日志、checkpoint、余弦退火、可选 XPU）
│  ├─ evaluate.py         任意时限的贪心评估、轨迹导出
│  ├─ render.py           rollout → GIF（用 Gymnasium 官方渲染器）
│  ├─ plot.py             reward / loss / 轨迹图
│  └─ train_common.py     设备选择、autocast、同步计时、线程上限
├─ tools/                 自检、基准、归因、评估、出图、导出与打包脚本
├─ viz/                   策略权重与 HTML 模板
├─ results/               各 run 的日志、权重、评估、调参记录
├─ figs/                  报告用图与演示 GIF
├─ report/                报告（md / docx）
├─ index.html             自包含的 GitHub Pages 页面
├─ .nojekyll              让 GitHub Pages 跳过 Jekyll
└─ requirements.txt
```

---

## 🚀 快速开始

```powershell
python -m pip install "gymnasium[classic-control]" pillow   # torch 已装好
python -m tools.smoke_test --device cpu                     # 10 秒自检
python -m src.train --seed 0 --steps 300000 --horizon 500 --tag phaseA
python -m src.evaluate --ckpt results/phaseA_seed0/ckpt_best.pt --episodes 100 --horizon 500
```

浏览器直接打开 `index.html`，或访问 <https://cgy22.github.io/cart-pole/>，不需要服务器，也不依赖任何外部资源。

---

## 🎯 MDP 五要素

CartPole 是离散动作、连续状态、确定性的回合制任务。

### 状态空间 **S**

```
s = (x, ẋ, θ, θ̇) ∈ ℝ⁴
```

| 分量 | 含义 | 范围 |
| :--- | :--- | :--- |
| `x` | 小车位置 (m) | 观测界 [-4.8, 4.8]；超出 ±2.4 即回合终止 |
| `ẋ` | 小车速度 (m/s) | 理论上无界，实测约 ±3 |
| `θ` | 杆与竖直方向夹角 (rad) | 观测界 [-0.418, 0.418]（±24°）；超出 ±12° 即终止 |
| `θ̇` | 杆角速度 (rad/s) | 理论上无界，实测约 ±3 |

初始状态 s₀ ~ U(-0.05, 0.05)⁴，各分量独立。状态是四维实向量，所以 Q 网络是 4 → 128 → 128 → 2 的全连接网络。

### 动作空间 **A**

```
A = {0, 1}
```

0 表示向左推、1 表示向右推，力的大小恒定。只有两个离散动作，正是 DQN 能直接使用的场景（连续控制需要 DDPG/SAC）。控制周期 0.02 s，即 50 Hz。

### 状态转移概率 **P**

```
P(s′ | s, a) = 1[ s′ = f(s, a) ]
```

环境本身是**确定性**的：给定 (s, a)，下一状态完全由小车-杆刚体动力学决定，用半隐式 Euler 积分，τ = 0.02 s，每个控制步两个子步。随机性只来自初始状态采样与 ε 探索。

### 奖励 **R**

```
R(s, a, s′) = 1    （每存活一步）
```

Gymnasium 默认定义：杆每立住一步 +1，终止之后不再给奖励。因此**回合回报等于平衡时长**。经典的 Sutton & Barto 版本（存活 0、失败 −1）实现在 `--sutton-barto-reward` 开关后面，作为对照。

### 折扣因子 **γ**

```
γ = 0.99
```

有效视界 1/(1−γ) ≈ 100 步（2 秒），足够"看到"倒杆的后果。γ = 0.999 会把 Q 值量级推到 1000 以上、放大 TD 误差——早期调参中它让发散变得更严重，而不是更轻。

### 终止与截断

| 条件 | 阈值 | 性质 |
| :--- | :--- | :--- |
| 杆倒 | θ 超出 ±12°（0.2095 rad） | 真终止（失败） |
| 出界 | x 超出 ±2.4 | 真终止（失败） |
| 时限 | 500（标准）/ 2 000 / 无上限 | 截断，不算失败 |

---

## 🧠 算法

**DQN** 用网络近似动作价值函数，向自举目标回归：

```
y = r + γ (1 − d) · maxₐ′ Q_θ⁻(s′, a′)
L(θ) = 𝔼[ Huber( Q_θ(s, a) − y ) ]
```

**Double DQN** 把动作选择与价值评估拆开，消除 max 算子的系统性高估：

```
y = r + γ (1 − d) · Q_θ⁻( s′, argmaxₐ′ Q_θ(s′, a′) )
```

在线网络选动作、目标网络打分。默认开启（`--no-double` 可关）。

**目标网络**用 Polyak 平均跟随，τ = 0.005（时间常数约 200 步）：

```
θ⁻ ← (1 − τ)·θ⁻ + τ·θ
```

每 500 步硬拷贝的版本实测更差（见下面配置 A 与 B 的对比）。

### 真正影响成败的工程细节

| 措施 | 设置 | 作用 |
| :--- | :--- | :--- |
| 正交初始化 | 隐层 gain √2，输出层 0.01 | 初始 Q 量级小；DQN 的目标本身就由它自己产生 |
| Huber 损失 | SmoothL1，β = 1 | 把 TD 误差里的离群点线性化 |
| 梯度裁剪 | 全局范数 ≤ 10 | 一个坏批次不会把参数推太远 |
| ε 调度 | 1.0 → 0.05，15k 步 | 前期探索、后期保留 5% 探索 |
| 余弦退火 | 5e-4 → 5e-5，覆盖全程 | **最有效的抗坍塌手段** |
| `stats=False` | 每 100 步才读一次 loss | 避免每步 3 次 `.item()` 同步（见 XPU 一节） |
| 截断处理 | `done = terminated or truncated` | 时限处不 bootstrap，目标口径与评估一致 |

---

## ⚙️ 超参数

| 超参数 | 取值 |
| :--- | :--- |
| 网络 | 4 → 128 → 128 → 2，ReLU，17 410 个参数 |
| 优化器 | AdamW，lr 5e-4 → 5e-5（余弦），weight decay 0，`foreach=False` |
| 批大小 / 回放池 | 256 / 100 000 |
| 折扣 γ | 0.99 |
| 目标网络 | Polyak，每步 τ = 0.005 |
| 损失 / 裁剪 | SmoothL1 / grad-norm 10 |
| ε 调度 | 1.0 → 0.05，前 15 000 步线性 |
| 预热 | 1 000 步 |
| 训练步数 | 300 000（每步环境交互对应一次梯度更新） |
| 随机种子 | 0、1、2、3、4 |
| 评估 | 每 10 000 步，ε = 0，20 回合；均值最高者存为 `ckpt_best.pt` |
| 设备 | CPU，单线程 |

---

## 🖥️ 训练环境

### 🧾 硬件

| 部件 | 规格 |
| :--- | :--- |
| CPU | Intel Core Ultra 7 258V —— 8 核 / 8 线程（4 个 P-core + 4 个 LP E-core），2.2 GHz 基频，12 MB L3 |
| 显卡 | Intel Arc 140V —— 16 GB 共享内存，64 EU，8 subslice，无 XMX 单元，驱动 32.0.101.8860，Level Zero 1.15.38308 |
| 系统 | Windows 11 Pro for Workstations，Build 26340 |

### 🧰 软件栈

| 组件 | 版本 |
| :--- | :--- |
| Python | 3.15.0（x64） |
| PyTorch | 2.15.0+xpu |
| Gymnasium | 1.4.0（`pygame-ce` 2.5.8 渲染后端） |
| numpy | 2.5.4 |
| Matplotlib | 3.11.2 |
| Pillow | 13.0.0 |

---

## 🧪 实验

### 🔍 调参：6 组配置，单种子，12–15 万步

| 配置 | lr | batch | 目标网络 | 裁剪 | 最优评估 | 末次评估 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| A | 5e-4 | 128 | 硬更新 / 500 | 10 | 500 | 228 |
| B | 5e-4 | 128 | Polyak 0.005 | 10 | 500 | 345 |
| C | 3e-4 | 128 | 硬更新 / 1000 | 10 | 500 | 81 |
| D | 1e-3 → 1e-4 | 128 | Polyak 0.005 | 1.0 | 220 | 151 |
| **E** | **5e-4 → 5e-5** | **256** | **Polyak 0.005** | **10** | **500** | **500** |
| F | 1e-3 → 1e-4 | 256 | Polyak 0.005 | 1.0 | 500 | 152 |

三条结论：Polyak 软更新优于硬拷贝；batch 256 优于 128；余弦退火是后期不崩的关键。E 被采纳为最终配置（并从 12 万步延长到 30 万步）。

### ① 主实验：5 个种子，500 步上限，30 万步

| 运行 | 种子 | 训练时长 | 吞吐 | 最优评估（步 @ step） | 末次评估 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| phaseA_seed0 | 0 | 815 s | 368 步/s | 500 @ 100k | 188 |
| phaseA_seed1 | 1 | 805 s | 373 步/s | 500 @ 140k | 500 |
| phaseA_seed2 | 2 | 805 s | 373 步/s | 500 @ 120k | 419 |
| phaseA_seed3 | 3 | 809 s | 371 步/s | 500 @ 150k | 129 |
| phaseA_seed4 | 4 | 731 s | 410 步/s | 500 @ 190k | 500 |
| **均值 ± 标准差** | — | 793 s | 379 步/s | **500.0 ± 0.0** | — |

5 个种子全部在 10 万~19 万步之间达到 500 步满分，总训练时间 66 分钟。

"末次评估"一列分布在 129~500 之间：DQN 在训练末段仍会坍塌。因此 checkpoint 按评估均值挑选，统计量按 5 个种子报告——单个 run 的最后一个 checkpoint 不是可靠的估计。

### ② 长时评估：它到底能不能一直平衡

| 评估上限 | 回合数 | 平均平衡步数 | cap rate |
| :--- | :--- | :--- | :--- |
| 500 | 100 | 500.0 ± 0.0 | **100%** |
| 2 000 | 30 | 2 000.0 ± 0.0 | **100%** |
| 5 000 | 30 | 5 000.0 ± 0.0 | **100%** |
| 20 000 | 5 | 20 000.0 ± 0.0 | **100%** |

**没有任何一个回合是因为倒杆或出界结束的**，全部都是跑满时限被截断。

![长时轨迹](figs/long_horizon.png)

20 000 步（400 秒）的 rollout：开局 10 秒内完成一次较大幅度回调（峰值 11.59°，还在 12° 边界内），之后杆角稳定在 0.15° 量级，20 秒滑动平均包络完全平坦。小车最终停在 x ≈ 1.79 m。

### ③ 阶段 B：放宽到 2 000 步上限继续训练

3 个种子，从阶段 A 热启动，各 10 万步，lr 1e-4，ε 0.2 → 0.02：最优评估能达到 2 000 步上限，但仍然出现同样的末期坍塌（末次评估 105 / 100 / 268）。瓶颈是 DQN 的价值估计稳定性，而不是时限设定，因此主结论以阶段 A + 长时评估为准。

---

## 📊 结果

![奖励曲线](figs/reward_curve.png)

细线是各 seed 的原始回合回报，粗线是 20 回合滑动平均；右图是 ε=0 的贪心评估曲线，阴影为 5 个种子的 ±1 标准差。

![损失曲线](figs/loss_curve.png)

TD 损失快速下降后在低水平波动，没有发散——梯度裁剪与余弦退火起了作用。

![短时轨迹](figs/trajectory.png)

500 步 rollout：杆角在 ±1° 内摆动，小车来回移动给杆提供反向加速度，是倒立摆的典型平衡动作。

![演示](figs/demo.gif)

---

## ⚡ CPU 与 XPU：为什么主实验在 CPU 上

直觉上 Arc 140V 应该更快，实测相反，而且原因很具体。

同一份代码、同一超参、同样 6 万步：

| 设备 | 用时 | 吞吐 |
| :--- | :--- | :--- |
| CPU（1 线程） | **85.6 s** | 701 步/s |
| Arc 140V（XPU） | 230.4 s | 260 步/s |

单步拆解（batch 256、hidden 128，含真实环境交互）：

| 阶段 | CPU | XPU |
| :--- | :--- | :--- |
| forward + backward | 0.56 ms | 1.0–1.5 ms |
| + `optimizer.step` | 1.25 ms | 1.8–3.1 ms |
| + `clip_grad_norm`（内部同步） | 1.77 ms | 2.8–4.8 ms |
| + 每步 3 次 `.item()` | 2.14 ms | 2.8–4.9 ms |
| 动作选择（含 `.item()`） | 0.026 ms | 0.264 ms |

把 batch 从 128 加到 1024、hidden 从 128 加到 256，XPU 单步耗时几乎不变（3.7–4.5 ms）。如果是算力瓶颈，耗时该随计算量增长；它没有。瓶颈是**每个内核约 150 µs 的提交/同步开销**，而一个 DQN 训练步有 30 个左右的小内核。4 维输入的网络每层只有零点几 MFLOP，算力根本来不及发挥。

顺带两个有用的副产品：

* 每 100 步才读一次 loss（`stats=False`）能省掉每步 3 次设备到主机的同步：**XPU 上 1.3–1.8 ms**，CPU 上 0.37 ms。默认开启。
* `torch.compile` 在这台机器上不可用：没有 MSVC 的 `cl.exe`，Inductor 的 CPU 与 XPU 后端都报 `Failed to find C compiler`。如果有编译工具链，30 个小内核可以融合成一两个，届时要重新做设备选型。

XPU 路径保留，并遵守全部五条硬件约束：`AdamW`/`clip_grad_norm_` 一律 `foreach=False`、不用 `channels_last`、bf16 需显式开启且不用 GradScaler、任何计时前先 `torch.xpu.synchronize()` 并 warmup、XPU 跑训练时不并行跑其它 CPU 训练（Level Zero 的 39/40/20 号错误是 CPU 饱和导致的，不是驱动缺陷）。

---

## 🔍 讨论

**DQN 会周期性坍塌。** 训练曲线上反复出现"冲到 500 又掉回 100"的循环，这是 deadly triad（函数逼近 + 自举 + off-policy 数据）放大 TD 误差的结果。Double DQN、目标网络、Huber、裁剪与退火能推迟并缩短坍塌，但治不了根：5 个种子里有 3 个在 30 万步末时已经掉下来。处理方式是工程性的——按评估均值挑最优 checkpoint、用 5 个种子做统计，并同时给出"最优"和"末次"两列。

**策略把小车停在了轨道边缘。** 长时 rollout 里小车最终稳定在 x ≈ 1.79 m，离 2.4 m 的出界阈值只剩 0.6 m。这个解在 CartPole 的评估协议下（初始扰动极小、无外力）完全成立，但并不鲁棒：加上随机推力、或放宽初始状态分布，这种"贴着边界停住"的策略会最先崩。给 reward 加位置惩罚、或对初始状态做 domain randomization，是最直接的改进方向。

**500 步上限是把双刃剑。** 它让回合更短、样本复用率更高，但也让"撑到截断"成为一种看起来最优的策略。2 万步的评估证明本实验里没有发生这种情况——但这份保证来自评估手段，而不是训练目标本身。

---

## 🖼️ 交互式可视化

`index.html` 是单个自包含文件（2.8 MB，不需要服务器、不引用任何 CDN），同时就是 GitHub Pages 的入口页：

* **实时场地** —— canvas 画出轨道、±2.4 m 边界、±12° 角度参考线、小车与杆。
* **三种模式** —— 训练好的策略、随机策略、以及用 ← → 手动控制。
* **物理一致** —— 与 `gymnasium.envs.classic_control.cartpole` 完全相同的方程与常数，包括半隐式 Euler 的两个半步。
* **仪表盘** —— 步数、模拟时间、|θ|、小车位置、实时的 Q(左)/Q(右) 条，以及最近若干回合的长度条。
* **时限选择** —— 500 / 2 000 / 20 000 / 无上限，把"截断"这件事从文字变成可视对比。

策略以纯 JavaScript 矩阵乘法运行。`tools/verify_visualizer.js` 在 Node 里用 DOM 桩加载页面，把 JS 前向与从 PyTorch 导出的 Q 值对拍：**argmax 24/24 一致，相对误差 3.2 × 10⁻⁶**（残余差异来自 fp32 与 fp64 的累加）。

重新构建：

```powershell
python -m tools.export_policy --ckpt results/phaseA_seed0/ckpt_best.pt
python -m tools.build_visualizer
node tools/verify_visualizer.js index.html
```

### 🌐 GitHub Pages

页面直接从仓库根目录提供，不需要构建、不需要 workflow：

1. 把 `index.html`、`.nojekyll`、`figs/` 推到 `main`。
2. **Settings → Pages → Build and deployment** → *Deploy from a branch*。
3. 分支选 `main`，目录选 `/ (root)` → Save。
4. 站点地址：<https://cgy22.github.io/cart-pole/>。

`.nojekyll` 会关闭 Jekyll，让文件按原样提供。页面需要的权重、图、图标全部内联，不产生任何外部请求。

---

## 🛠️ 从源码复现

```powershell
# 0) 环境与自检
python -m pip install "gymnasium[classic-control]" pillow
python -m tools.smoke_test --device cpu

# 1) 阶段 A：5 个种子，各 30 万步（建议并行，每个 1 线程）
python -m src.train --seed 0 --steps 300000 --horizon 500 --tag phaseA `
    --lr 5e-4 --lr-min 5e-5 --lr-decay-steps 300000 `
    --target-tau 0.005 --target-update 0 --batch-size 256 `
    --eval-every 10000 --eval-episodes 20

# 2) 批量评估 500 / 2000 / 5000
python -m tools.eval_all --pattern "results/phaseA_seed*/ckpt_best.pt" --label phaseA

# 3) 2 万步探针
python -m src.evaluate --ckpt results/phaseA_seed0/ckpt_best.pt --episodes 5 --horizon 20000

# 4) 出图、演示、报告数据
python -m tools.make_figures
python -m src.render --ckpt results/phaseA_seed0/ckpt_best.pt --horizon 2000 --out figs/demo.gif
python -m tools.make_report_data

# 5) 报告与可视化
python tools/md_to_docx.py report/report.md report/report.docx
python -m tools.export_policy && python -m tools.build_visualizer
```

单个 seed 在单线程 CPU 上约 13 分钟；5 个并行跑完约 14 分钟墙钟时间。

---

## ⚠️ 已知限制

* DQN 会周期性坍塌；报告的成绩取自每个种子的最优 checkpoint，同时列出了末次 checkpoint 的数字。
* 学到的策略把小车停在轨道边缘（x ≈ 1.79 m），遇到外部扰动会很脆。
* `torch.compile` 在本机不可用——缺 MSVC 工具链，Inductor 的 CPU 与 XPU 后端都无法编译。
* 演示 GIF 与可视化页面用的是 seed 0 的 checkpoint；其它种子策略等价，但行为不会逐位相同。
* `results/` 保留了所有 run 的日志与权重（数百 MB），可以按需清理旧目录。

---

## 📄 许可证

[MIT](LICENSE) —— Copyright © 2026 TonhTze AI，Copyright © 2021-2026 Dorn Hub。

Gymnasium、PyTorch 及第三方库遵循各自的许可证。

---

## 🙏 致谢

* **CartPole** —— Rich Sutton、Andrew Barto、Charles Anderson；环境实现来自 Gymnasium（Farama Foundation）
* **DQN / Double DQN** —— Mnih 等（2015），van Hasselt、Guez、Silver（2016）
* PyTorch、NumPy、Matplotlib、Pillow、pygame-ce —— 各自的作者

---

## ©️ 版权信息

Copyright © 2026 TonhTze AI. All rights reserved.  
Copyright © 2021-2026 Dorn Hub. All rights reserved.

敬上一杯刺梨汁

Dorn Hub
