# Urban Drone Multi-Objective Routing

Multi-objective route planning and experimental benchmarking for autonomous urban delivery drones operating over directed, multi-weighted visibility graphs with **polygonal no-fly zones**, **directional wind and risk asymmetries**, and **battery recharge stations**.

Given a central depot (hub), a set of urban delivery destinations, intermediate battery charging stations, and restricted no-fly polygons, the project computes and compares **Pareto-optimal** (and near-optimal) closed delivery tours under three conflicting minimization objectives: **distance**, **operational risk**, and **number of recharges**.

---

## Problem Formulation

### 1. Urban Airspace & Directed Visibility Graph

Each urban scenario is modeled in `common/graph.py` as a directed graph $G = (V, E)$ whose vertex set $V$ consists of:

- **Hub** (`id = 0`): departure and return depot (drone starts with full battery $B_{\max}$).
- **Delivery Destinations** (`id = 1..N`): urban delivery points that must each be visited **exactly once** in a closed tour.
- **Recharge Stations** (`id = N+1..`): intermediate stations where the drone can detour to restore its battery to $B_{\max}$.

Using exact 2D computational geometry primitives in `common/geometry.py` (orientation predicates, segment-segment intersection, and ray-casting point-in-polygon tests), a directed flight edge $(u, v)$ is **feasible** if and only if the closed line segment $\overline{uv}$ neither crosses any edge of nor enters the interior of any polygonal no-fly zone.

Every feasible directed edge $(u, v)$ carries three asymmetric weights:

- **Distance**: Euclidean flight length
  $$d(u, v) = \|p_v - p_u\|_2$$
- **Operational Risk**: combines flight distance, proximity to no-fly zones, and directional risk asymmetry
  $$r(u, v) = d(u, v) \cdot \left(1 + \frac{18}{\text{clearance}(u, v) + 4}\right) \cdot \delta_{\text{dir}}(u, v)$$
  where $\text{clearance}(u, v)$ is the minimum distance from the midpoint of $\overline{uv}$ to any no-fly polygon vertex, and $\delta_{\text{dir}}(u, v) \in \{1.15, 0.90\}$ captures directional risk asymmetry.
- **Battery Consumption**: incorporates the global 2D wind vector $\vec{w} = (w_x, w_y)$ via the opposing headwind component
  $$b(u, v) = \max\Big(0.1 \cdot d(u, v),\; d(u, v)\cdot (1 + 0.25 \cdot \text{headwind}(u, v))\Big)$$

### 2. Battery Safety & Recharge Detours

At every intermediate destination $v$, the drone must retain at least a minimum **safety reserve** (`min_safety_reserve`) sufficient to reach either the hub or the nearest feasible recharge station. Whenever a direct leg $(u, v)$ is blocked by a no-fly zone, would breach the safety reserve, or falls below an optional proactive recharge threshold, the tour detours through a precomputed minimum-cost single- or multi-hop **charger relay** (`charger_relay[u][v]`, computed via Dijkstra over recharge stations when a single station cannot bridge $(u, v)$), recharging to full capacity $B_{\max}$ at each station before continuing to $v$.

### 3. Multi-Objective Pareto Optimization

Every feasible closed tour $T$ (starting and ending at the hub and visiting all $N$ destinations) is evaluated as a 3-objective minimization vector:

$$\min\; F(T) = \big(\text{Distance}(T),\; \text{Risk}(T),\; \text{Recharges}(T)\big)$$

Non-dominated solutions are maintained in a deduplicated `ParetoArchive` (`common/pareto.py`), where solution $a$ Pareto-dominates $b$ if $a_k \le b_k$ for all $k \in \{1, 2, 3\}$ and $a_k < b_k$ for at least one objective.

---

## Algorithms

Three distinct multi-objective optimization paradigms are implemented and compared on identical problem instances:

### 1. Exact Multi-Objective Branch-and-Bound (`exact_bb/solver.py`)
- Explores Hamiltonian delivery tours using an **iterative Depth-First Search (DFS)** stack over `(current_node, visited_bitmask)` states for deterministic control and strict time-budget enforcement (`time_limit_sec = 2.0` s in the benchmark).
- Computes **admissible lower bounds** for remaining distance, risk, and minimum required extra recharges using precomputed minimum outgoing arc weights per unvisited vertex.
- Applies two pruning strategies:
  1. **Pareto lower-bound pruning**: discards branches whose lower bound is already dominated by a solution in the `ParetoArchive`.
  2. **State-dominance pruning**: maintains a non-dominated frontier per `(node, visited_mask)` state tracking `(distance, risk, recharges, remaining_battery)`.
- Evaluates both direct flights and single/multi-hop charger relays (mandatory when direct visibility is blocked, or optional when remaining battery drops below $65\%$ to uncover better risk/battery trade-offs).
- Marks each run as `complete` if the search tree is exhausted within the time budget, or `timeout_bound` if terminated early at the limit.

### 2. Geometric Visibility Graph Heuristic (`geo_heuristic/solver.py`)
- Multi-start constructive heuristic combining:
  - **3 Polar-Angle Sweeps**: orders destinations radially around the hub starting from offsets $0, \frac{2\pi}{3}, \frac{4\pi}{3}$.
  - **7 Weighted Nearest-Visibility Constructions**: builds visibility-aware tours across scalarized `(w_dist, w_risk, w_recharges, proactive_ratio)` configurations spanning distance-first `(1.0, 0.0)` to risk-first `(0.0, 1.0)`, falling back to `charger_relay` paths when direct visibility is blocked.
- Refines every candidate tour with **geometric 2-opt** segment reversals under each configuration's scalarized objective and proactive recharge ratio (`0.0` to `0.60`), inserting every feasible non-dominated intermediate and final tour into the `ParetoArchive`.

### 3. Multi-Objective Simulated Annealing — MOSA (`metaheuristic/solver.py`)
- Initializes from a randomized top-3 visibility-biased greedy tour (with multi-ratio and shuffled fallback attempts if needed).
- Explores neighborhoods using three permutation operators:
  - **2-opt segment reversal** ($45\%$)
  - **Node swap** ($35\%$)
  - **Node relocate** ($20\%$)
  alongside a $25\%$ probability of switching the proactive recharge threshold among $\{0.0, 0.25, 0.45, 0.60\}$.
- Runs geometric cooling ($T_{\text{start}} = 35.0 \to T_{\text{end}} = 0.25$, default `900` iterations) while **cyclically sweeping scalarization weights** `(w_dist, w_risk, w_recharges)` over a 120-step phase to spread exploration across the 3D trade-off surface.
- Accepts any Pareto-dominating or energy-improving move directly, accepts worsening moves via the Metropolis probability $\exp(-\Delta E / T)$, and inserts every feasible non-dominated route into the `ParetoArchive`.

---

## Project Structure

```text
urban-drone-multiobjective-routing/
├── .gitignore              # Git ignore rules for caches, virtualenvs, and OS files
├── LICENSE                 # MIT License
├── Makefile                # Automation targets (generate, test, benchmark, run, clean)
├── README.md               # Project documentation
├── requirements.txt        # Python dependencies (matplotlib>=3.8.0)
├── generate_instances.py   # Synthetic urban instance generator (N = 10, 15, 20, 25)
├── test_routing.py         # Unit test suite (geometry, Pareto metrics, end-to-end solvers)
├── benchmark.py            # 5-replica experimental benchmark, CSV export, and chart generator
├── common/
│   ├── __init__.py
│   ├── geometry.py         # 2D orientation, segment intersection, and ray-casting polygon checks
│   ├── graph.py            # UrbanGraph loader, asymmetric weights, and battery-aware tour evaluator
│   └── pareto.py           # Solution, ParetoArchive, exact 3D hypervolume, and diversity metrics
├── exact_bb/
│   ├── __init__.py
│   └── solver.py           # Exact multi-objective Branch-and-Bound solver
├── geo_heuristic/
│   ├── __init__.py
│   └── solver.py           # Visibility-graph polar sweep, weighted NN, and 2-opt heuristic
├── metaheuristic/
│   ├── __init__.py
│   └── solver.py           # Multi-Objective Simulated Annealing (MOSA) solver
├── instances/              # Generated JSON benchmark instances (instance_n10..n25.json)
└── results/                # Benchmark CSV summary and comparison PNG charts
```

---

## Instance Generation & Input Format

Running `generate_instances.py` creates four deterministic urban routing instances for $N \in \{10, 15, 20, 25\}$ on a $100 \times 100$ urban grid:

- **Hub**: `(50.0, 50.0)`
- **Recharge stations**: 4 symmetric stations at `(14, 50)`, `(50, 14)`, `(86, 50)`, and `(50, 86)`
- **No-fly zones**: 4 non-overlapping quadrilateral obstacles across the quadrants
- **Battery capacity**: `165.0` | **Wind vector**: `[0.35, -0.20]`
- **Connectivity check**: automatically verifies that every generated destination has at least one feasible incoming and outgoing visibility edge.

Custom instances can be evaluated as long as they follow this JSON schema:

```json
{
  "name": "urban_n15",
  "num_destinations": 15,
  "battery_capacity": 165.0,
  "wind": [0.35, -0.2],
  "hub": [50.0, 50.0],
  "chargers": [[14.0, 50.0], [50.0, 14.0], [86.0, 50.0], [50.0, 86.0]],
  "destinations": [[30.0, 30.0], [70.0, 30.0]],
  "no_fly_polygons": [
    [[22.0, 22.0], [36.0, 22.0], [36.0, 36.0], [22.0, 36.0]]
  ]
}
```

---

## Evaluation Metrics & Outputs

`benchmark.py` evaluates all three solvers on each instance using isolated measurements:

- **CPU Runtime (`mean_time_ms`, `std_time_ms`)**: averaged over **5 independent replicas** using `time.perf_counter()` with `tracemalloc` disabled to eliminate profiling overhead.
- **Peak Memory (`peak_mem_kb`)**: captured in a separate isolated run via Python's `tracemalloc`.
- **Exact 3D Dominated Hypervolume (`hypervolume`)**: computed across discrete integer recharge slices relative to a shared reference point derived from all solvers on the same instance (higher is better).
- **Pareto Front Diversity (`diversity`)**: mean normalized 3D Euclidean distance between consecutive sorted non-dominated solutions (measures spread across the objective space).
- **Best Individual Objectives**: `min_dist`, `min_risk`, `min_recharges`, and Pareto front cardinality (`pareto_size`).

All artifacts are written to `results/`:

| Output File | Description |
| :--- | :--- |
| `results/benchmark_results.csv` | Full numerical summary table across all tested instances and algorithms |
| `results/time_vs_n.png` | Mean execution time (ms, log scale) vs. number of destinations $N$ |
| `results/hypervolume_comparison.png` | Exact 3D dominated hypervolume vs. instance size $N$ |
| `results/diversity_comparison.png` | Normalized Pareto front diversity vs. instance size $N$ |

*(When evaluating a single instance via `--instance`, only `results/benchmark_results.csv` is generated.)*

---

## Requirements

- **Python 3.10+** (uses PEP 604 union types and `dataclass(slots=True)`)
- **`matplotlib >= 3.8.0`**:
  ```bash
  pip install -r requirements.txt
  ```
- **GNU Make** (`make`) — optional; all steps can also be invoked directly with `python`.

---

## Usage

### Full Pipeline via Make

Generate all benchmark instances ($N \in \{10, 15, 20, 25\}$), run the unit test suite, and execute the full 5-replica benchmark with a single command:

```bash
make run
```

Individual targets are also available:

```bash
make generate   # Generate instances/instance_n{10,15,20,25}.json
make test       # Run unit tests (unittest -v test_routing.py)
make benchmark  # Run 5-replica benchmark and generate CSV + PNG plots
make clean      # Remove __pycache__, instances/, and results/
```

### Direct Python Execution (Linux / macOS / Windows)

```bash
python generate_instances.py
python -m unittest -v test_routing.py
python benchmark.py
```

### Evaluating a Single Instance

To benchmark a specific `.json` instance file directly:

```bash
python benchmark.py --instance instances/instance_n15.json
```

---

## Testing

`test_routing.py` verifies core correctness properties via Python's built-in `unittest`:

- **Computational Geometry**: segment-segment intersection and segment-polygon obstacle collision detection.
- **Pareto & Quality Indicators**: dominance relations, exact 3D hypervolume positivity, and front diversity computation.
- **End-to-End Solver Validation**: runs `exact_bb`, `geo_heuristic`, and `metaheuristic` on a 5-destination test instance and verifies exact completion, non-empty Pareto fronts, hub start/end constraints, and complete destination coverage.

---

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.
