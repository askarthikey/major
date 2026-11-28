# 🔆 GNN-Constrained Peer-to-Peer Solar Microgrid Trading System

> **A solar-power trading app for neighbors, with an AI safety layer making sure no trade accidentally overloads the electrical grid.**

[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-green.svg)](https://fastapi.tiangolo.com)
[![React](https://img.shields.io/badge/React-18+-61DAFB.svg)](https://react.dev)
[![MongoDB](https://img.shields.io/badge/MongoDB-Atlas-47A248.svg)](https://mongodb.com)
[![PyTorch](https://img.shields.io/badge/PyTorch-Geometric-EE4C2C.svg)](https://pyg.org)

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────┐
│ LAYER 4: Dashboard & Ledger (React + WebSockets + MongoDB)  │
│   - Live grid visualization and refreshed market views      │
│   - SHA-256 hash-chained tamper-evident trade ledger        │
├─────────────────────────────────────────────────────────────┤
│ LAYER 3: Market Engine (Python / FastAPI)                    │
│   - Double auction: match bids/asks by price                 │
│   - Matched trades → GNN gate or physics fallback            │
├─────────────────────────────────────────────────────────────┤
│ LAYER 2: GNN Feasibility Model + Forecasting (PyTorch)       │
│   - GNN predicts voltage/line-loading impact when available  │
│   - Saved LSTM model is not connected to live forecasts       │
├─────────────────────────────────────────────────────────────┤
│ LAYER 1: Grid Simulation (pandapower)                        │
│   - IEEE 13-bus feeder with real or synthetic profiles        │
│   - Ground-truth power flow solver for GNN training labels   │
└─────────────────────────────────────────────────────────────┘
```

## 📁 Project Structure

```
solar-p2p-trading/
├── server/          # Python backend (FastAPI + ML + Grid Sim)
│   ├── config/      # Settings & environment
│   ├── core/        # Layer 1: Grid simulation (pandapower)
│   ├── ml/          # Layer 2: GNN + Forecasting models
│   ├── market/      # Layer 3: Auction engine + feasibility gate
│   ├── ledger/      # MongoDB ledger + hash chain
│   ├── api/         # Layer 4: FastAPI routes + WebSocket
│   ├── data/        # Datasets (gitignored)
│   └── tests/       # Test suite
├── client/          # React + Vite frontend dashboard
├── evaluation/      # Evaluation scripts & benchmarks
└── paper/           # IEEE-format research paper
```

## 🚀 Quick Start

### Prerequisites
- Python 3.11.x (Recommended for stability)
- Node.js 18+
- MongoDB Atlas account (free tier works)

### 1. Clone & Configure
```bash
git clone <repo-url>
cd solar-p2p-trading
cp .env.example .env
# Edit .env with your MongoDB Atlas URI
```

### 2. Backend Setup
```bash
# From the repository root; the shared environment also works for evaluation scripts.
py -3.11 -m venv .venv
# macOS/Linux:
# python3.11 -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate
python -m pip install -r server/requirements.txt
```

### 3. Frontend Setup
```bash
cd client
npm install
```

### 4. Run Development Servers
```bash
# Terminal 1 — Backend
cd server
# Windows:
..\.venv\Scripts\python.exe -m uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
# macOS/Linux:
# ../.venv/bin/python -m uvicorn api.main:app --reload --host 0.0.0.0 --port 8000

# Terminal 2 — Frontend
cd client
npm run dev
```

### 5. Open
- **Dashboard**: http://localhost:5173
- **API Docs**: http://localhost:8000/docs

## Deploy the backend to Render

The root `render.yaml` configures a free Docker web service. Connect this
repository to Render and create a Blueprint from it. During setup, provide:

- `MONGODB_URI`: your MongoDB Atlas connection string.
- `CORS_ORIGINS`: the exact deployed Vercel origin, for example
  `https://your-project.vercel.app` (no trailing slash). Add any custom domain
  as another comma-separated origin.

Render generates `JWT_SECRET_KEY`; the Blueprint sets the database name,
production reload mode, model checkpoint, Docker context, and `/healthz`
liveness probe. The service uses Render's dynamic `PORT` and stores application
records in MongoDB rather than the ephemeral container filesystem.

In the Vercel project settings, set these **Production** environment variables
and redeploy the frontend:

- `VITE_API_URL=https://<render-service>.onrender.com/api`
- `VITE_WS_URL=wss://<render-service>.onrender.com`

Set Vercel's **Root Directory** to `client`. The `client/vercel.json` config
rewrites frontend routes to the Vite entry point so React Router routes work
when opened directly or refreshed.

For this deployment, the backend URL is
`https://major-api-81nd.onrender.com`. The local Vite environment file is
`client/.env`; Vercel builds do not use that ignored local file, so set both
variables in the Vercel project settings as well.

After deployment, check `https://<render-service>.onrender.com/healthz` for
process liveness and `/api/health` for MongoDB and model status. Free Render
services can sleep when idle and have limited memory; first GNN/simulation
requests may be slow or exceed the free instance's resources.

## Runtime behavior and current limitations

- **Grid state and profiles:** `GET /api/grid/state` returns the latest completed
  simulation snapshot when one exists. Before a simulation step, the route
  computes a power-flow snapshot from Pecan Street profiles when available, or
  generated synthetic profiles otherwise. If a parquet engine is missing, the
  server logs a warning and uses synthetic profiles; install the declared
  `pyarrow` dependency to read the processed real dataset. The response includes
  each modeled household's load, solar generation, surplus, profile source, and
  timestep.
- **Marketplace contracts:** Sellers list energy in kWh and buyers bid in kWh;
  marketplace delivery duration is fixed at one hour. Executed and partial-fill
  trades are reapplied to grid power-flow snapshots for that hour. The active
  set is reconstructed from the persistent trade ledger, so accepted-trade line
  loadings survive page reloads and subsequent simulation steps; expired trades
  are no longer applied. Older ledger entries retain their recorded durations.
- **Surplus shown in dashboards:** Buyer surplus is the sum across modeled
  households; seller surplus is the profile aggregate at the seller's bus.
  Accounts are mapped to buses, not individual modeled households. These are
  profile snapshots—not live meter readings, forecasts, reserved supply, or
  guarantees for a one-hour delivery. The saved forecasting model is not
  currently connected to a live forecast endpoint.
- **Feasibility checks:** The simulation uses its configured GNN inference
  engine. Marketplace checks use the standalone GNN when its checkpoint loads;
  otherwise they lazily use pandapower against the current simulation network
  or a profile-populated feeder. If that physics fallback cannot be built or
  run, the marketplace check rejects the request rather than approving an
  arbitrary energy amount. A physics fallback is still limited to the profile
  state available at check time; it does not reserve future grid capacity.
- **Live updates:** The frontend uses one WebSocket connection to `/ws/live`.
  `VITE_WS_URL` may be a WebSocket origin or end in `/ws` or `/ws/live`; the
  client normalizes it to the backend route. Simulation messages update the
  grid and simulation-status caches. Accepted-trade events also update the grid
  cache with post-trade line loadings. Listing, bid, and trade events invalidate
  their React Query caches so buyer, seller, and admin views reload current
  records.
- **Ledger verification:** Verification is an on-demand user action backed by
  the existing GET endpoint; the frontend models the action as a mutation to
  avoid running it automatically whenever the ledger page mounts.

## 🔬 Core Innovation

Existing P2P energy trading research matches buyers/sellers purely on price, ignoring whether the local grid can physically handle the resulting power flows. This project introduces a **Graph Neural Network (GNN) feasibility gate** that checks every matched trade against grid physics constraints before execution.

When a compatible checkpoint is available, the GNN is trained on pandapower-labeled examples to approximate power-flow analysis. Marketplace checks fall back to the pandapower solver when the standalone GNN is unavailable, and fail closed if neither can check the request. The GNN path can be faster than a full physics solve, but learned predictions and profile snapshots are not a formal safety guarantee.

## 📊 Key Evaluation Metrics
1. **Accuracy**: GNN vs pandapower ground truth (precision/recall/F1, false-negative rate)
2. **Speed**: GNN inference time vs full power flow solve (target: 100-1000x speedup)
3. **Safety**: Naive (no gate) vs GNN-gated market — violations prevented vs economic cost

### Ensemble Experiments

The five feasibility classifiers are GCN, GraphSAGE, GAT, GRGN, and MLP. The
ensemble evaluator loads their existing checkpoints and evaluates all 31
non-empty subsets. Model order does not create additional combinations because
weighted probability averaging is commutative. For each subset it evaluates:

- Uniform weights.
- Inverse validation Brier-score weights.
- Weights optimized to minimize validation Brier score.

The evaluator chooses weights and a safety threshold using validation data,
then reports results at both the default 0.5 threshold and the validation-tuned
threshold on the held-out, time-based test split. The test split is not used to
choose weights or thresholds.

Run from the repository root in PowerShell:

```powershell
cd server
..\.venv\Scripts\python.exe -m ml.gnn.ensemble --data data\synthetic_trades\training_data.csv --output ..\evaluation\figures\ensemble_results.json
```

The validation threshold targets at most 2% of infeasible trades being
classified as feasible. On the completed baseline experiment, the
validation-selected configuration was GRGN + MLP with inverse-Brier weights
0.334 / 0.666 and a threshold of 0.5495. Its dangerous-error rate was 1.96% on
validation and 6.66% on test. This validation-to-test gap illustrates why the
validation target is not a safety guarantee.

Full results: [evaluation/figures/ensemble_results.json](./evaluation/figures/ensemble_results.json).

### Bagging Experiments

Bagging trains bootstrap replicas for each of the five model families. Each
replica samples the training split with replacement; predictions within a
family are combined by averaging member probabilities. The evaluator then
tests all 31 non-empty combinations of the five bagged families, using the
three weighting schemes and validation-only threshold selection described
above.

Run from the repository root in PowerShell:

```powershell
cd server
..\.venv\Scripts\python.exe -m ml.gnn.bagging
```

#### Completed bagging run

- Dataset: 30,000 synthetic trades, split chronologically into 20,989 training,
  4,507 validation, and 4,504 test samples.
- Training: five members per family (25 total), bootstrap resampling on the
  training split only, seed 42, batch size 256, and up to 50 epochs per member.
- Early stopping: validation F1 with patience 10; the best validation checkpoint
  is retained. Members trained for 12–46 epochs before stopping.
- Compute: CPU-only; this run took about 3 hours 35 minutes on the machine used.
- Evaluation: all 31 family combinations and 93 combination/weight
  configurations. Validation selects the weights and threshold; test is
  reserved for final reporting.

The validation-selected bagged configuration was GRGN + MLP with inverse-Brier
weights 0.326 / 0.674 and threshold 0.5592. Its dangerous-error rate was 1.96%
on validation and 4.05% on test. The gap remains, so this result is not a
safety guarantee.

Bagged-family test results at the default 0.5 threshold:

| Family | Dangerous-error rate | F1 |
| --- | ---: | ---: |
| GCN | 2.89% | 0.9810 |
| GraphSAGE | 1.45% | 0.9832 |
| GAT | 2.60% | 0.9836 |
| GRGN | 2.89% | 0.9865 |
| MLP | 8.68% | 0.9911 |

In this project, *dangerous-error rate* means the fraction of infeasible
(unsafe) trades classified as feasible (approved). The JSON report also exposes
this value under the `false_negative_rate` alias; it is not the conventional
false-negative rate for the feasible-positive class.

Reports and checkpoints:

- [evaluation/figures/bagging_results.json](./evaluation/figures/bagging_results.json)
- [server/ml/gnn/checkpoints/bagging/](./server/ml/gnn/checkpoints/bagging/)

The defaults are five members per family, 50 maximum epochs, and patience 10.
Use `--members`, `--epochs`, and `--patience` to adjust training, and
`--checkpoints` and `--output` to select output paths.

### Boosting Experiments

The boosting pipeline combines the saved normal, ensemble, and bagged
predictors with new neural and tree-based boosters. It trains AdaBoost-style
and logistic-gradient stages for GraphSAGE, GAT, GRGN, and MLP; GCN is omitted
from neural boosting because GraphSAGE was the stronger validation candidate.
Each neural stage is trained with a maximum of 50 epochs and validation-F1
early stopping (patience 10), with up to five stages per architecture/method.
The logistic-gradient method fits the negative gradient of cost-sensitive
binary log loss in logit space. Infeasible examples receive 3x weight in the
neural and tree training objectives.

XGBoost and LightGBM use the same 32-dimensional flat features as the MLP.
Each tree model searches six small parameter configurations, uses validation
early stopping, and retains the configuration selected by validation safety
recall and Brier score. AdaBoost variants without a weak learner better than
chance are recorded as skipped rather than replaced with a fallback model.

The validation-only candidate screen starts from the five normal models, the
five strongest existing ensemble configurations, the five strongest bagging
configurations, and up to ten new boosted predictors. It keeps 14 candidates
while requiring coverage from normal, ensemble, bagging, AdaBoost,
logit-gradient, XGBoost, and LightGBM sources. The evaluator tests all 14
singletons and 91 pairs (105 subsets total), with uniform, inverse-Brier, and
optimized-Brier weights (315 configurations). Validation selects candidates,
weights, and the threshold; the chronological test split is reserved for final
reporting.

Run from the repository root in PowerShell:

```powershell
cd server
..\.venv\Scripts\python.exe -m ml.gnn.boosting
```

The full report is written to
[evaluation/figures/boosting_results.json](./evaluation/figures/boosting_results.json);
neural stage manifests/checkpoints and tree model files are stored under
[server/ml/gnn/checkpoints/boosting/](./server/ml/gnn/checkpoints/boosting/).
Use `--stages`, `--epochs`, `--patience`, `--batch-size`, `--checkpoints`, and
`--output` to adjust the run or its output locations.

#### Completed Run

The full CPU run used chronological splits of 20,989 training, 4,507 validation,
and 4,504 test samples. All eight neural variants produced checkpoints:
AdaBoost-style models retained 2 GraphSAGE stages and 1 stage each for GAT,
GRGN, and MLP; all four logit-gradient models retained 5 stages. The tree
search selected XGBoost (`max_depth=5`, `learning_rate=0.1`, 518 boosting
iterations) and LightGBM (`num_leaves=15`, `learning_rate=0.1`, 358 iterations).

Validation selected the XGBoost + LightGBM pair with optimized-Brier weights
0.2552 and 0.7448, respectively, and a 0.0621 decision threshold. On the
held-out test split at that validation-selected threshold, accuracy was 0.9964,
precision 0.9958, recall 1.0000, F1 0.9979, Brier score 0.00105, and
dangerous-error rate 0.0232. The validation constraint was at most 0.02
dangerous-error rate; the held-out rate exceeded it, so the constraint should
not be considered guaranteed out of sample. At the conventional 0.5 threshold,
test dangerous-error rate was 0.0101.

## 🎯 SDGs
- **SDG 7**: Affordable & Clean Energy
- **SDG 9**: Industry, Innovation & Infrastructure
- **SDG 11**: Sustainable Cities & Communities
- **SDG 13**: Climate Action

---

*Built as a final-year CS project at VNRVJIET Hyderabad.*
