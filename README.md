# ModelVault

**A SISA-based machine unlearning framework**

Machine unlearning aims to remove the influence of a selected training record from a model without repeating the cost of training every model from scratch. ModelVault demonstrates this idea with **SISA** (Sharded, Isolated, Sliced, and Aggregated) training: it locates a sample in a fixed partition, restores a checkpoint from before the sample's slice, excludes the sample, and replays the remaining slices in that shard.

The current implementation is a focused experiment using the **MNIST** dataset and a **PyTorch multilayer perceptron (MLP)**. It includes a FastAPI service, PostgreSQL request history, and a React dashboard for submitting and inspecting deletion runs.

## Key features

- SISA training with deterministic sharding and sequential slices.
- Selective unlearning through checkpoint restoration and replay of the affected shard.
- A full-retraining comparison experiment.
- FastAPI backend with health, experiment, and unlearning endpoints.
- PostgreSQL persistence for requests, experiment metadata, and checkpoint-version history.
- React and TypeScript dashboard for overview, deletion requests, history, analytics, and service status.
- Runtime charts and a request-specific shard/slice replay visualization.
- Docker Compose deployment with PostgreSQL, FastAPI, and an Nginx-served frontend.

## How SISA works

1. **Sharding:** The training set is shuffled with a fixed seed and divided into five disjoint groups. Each group trains its own model.
2. **Isolation:** Each shard has an independent model and training history. A deletion in one shard does not require replaying the other shards.
3. **Slicing:** Each shard is divided into five sequential slices, which are trained in order.
4. **Checkpointing:** Model and optimizer state are saved after each slice. The checkpoint also records shard/slice identifiers and processed sample IDs.
5. **Aggregation:** For inference and evaluation, the five shard models produce class probabilities; ModelVault averages those probabilities.
6. **Selective replay:** A deletion request resolves the sample's shard and slice. ModelVault copies the checkpoint set into a new run directory, restores the checkpoint immediately before the affected slice (or initializes a fresh shard model for slice zero), removes the sample from its slice, then replays that slice and every later slice in that shard. Other shards are left unchanged in that run.

```mermaid
flowchart TD
    A[MNIST training samples] --> B[Deterministic partition]
    B --> C[Five isolated shards]
    C --> D[Five sequential slices per shard]
    D --> E[Train each slice and save checkpoint]
    E --> F[One model per shard]
    F --> G[Average shard probabilities]

    H[Deletion request: sample ID] --> I[Locate shard and slice]
    I --> J[Copy checkpoint set to versioned run]
    J --> K[Restore checkpoint before affected slice]
    K --> L[Exclude sample and replay affected and later slices]
    L --> M[Save updated shard checkpoints]
    M --> N[Persist request and run metadata in PostgreSQL]
```

## Architecture overview

```mermaid
flowchart LR
    Browser[React + TypeScript dashboard] -->|HTTP| Nginx[Nginx static server]
    Nginx --> Browser
    Browser -->|REST API| API[FastAPI backend]
    API --> Engine[SISA ML engine]
    API --> DB[(PostgreSQL)]
    Engine --> Artifacts[Mounted data, model checkpoints, and unlearning run artifacts]
    API --> Artifacts
```

The Compose setup serves the built frontend through Nginx on port `5173`, the API on port `8000`, and PostgreSQL on port `5432`. The API reads and writes data, original checkpoints, experiment results, and run artifacts through mounted project directories. PostgreSQL uses a named volume for its database files.

## Technology stack

| Area | Technologies | Role |
| --- | --- | --- |
| ML and data | Python 3.12, PyTorch, Torchvision | MNIST loading, MLP training, checkpointing, replay, and evaluation |
| Backend | FastAPI, Pydantic, Uvicorn | HTTP API, request validation, and ASGI serving |
| Persistence | PostgreSQL 17, SQLAlchemy, psycopg 3 | Request, experiment, and checkpoint-version records |
| Frontend | React, TypeScript, Vite, Tailwind CSS | Dashboard application and frontend build |
| Frontend libraries | React Router, Recharts, Axios, Lucide React | Navigation, charts, API requests, and icons |
| Deployment | Docker, Docker Compose, Nginx | Containerized services and static frontend delivery |

`requirements.txt` also declares NumPy, scikit-learn, Matplotlib, and tqdm; these are not part of the current API request path.

## Project structure

The tree below omits local virtual environments, caches, frontend build output, and other generated files. Checkpoint and unlearning-run directories are runtime artifacts and are gitignored.

```text
Model-Vault-/
├── .env.example
├── .github/
│   └── modernize/
│       └── .runtime/agent-hooks/
├── api/
│   ├── database.py
│   ├── main.py
│   ├── models.py
│   └── Dockerfile
├── checkpoints/                 # Local SISA checkpoint artifacts; gitignored
│   ├── shard_<0..4>/slice_<0..4>.pt
│   └── full_retrain/
├── data/
│   └── MNIST/raw/
├── experiments/
│   └── day2_results.json
├── frontend/
│   ├── public/
│   ├── src/
│   │   ├── components/
│   │   ├── context/
│   │   ├── pages/
│   │   ├── services/
│   │   └── types/
│   ├── Dockerfile
│   ├── nginx.conf
│   ├── package.json
│   └── vite.config.ts
├── src/
│   ├── aggregator.py
│   ├── dataset.py
│   ├── evaluation.py
│   ├── model.py
│   ├── partitioner.py
│   ├── retraining.py
│   ├── sisa.py
│   ├── trainer.py
│   └── unlearning.py
├── unlearning_runs/             # Versioned run artifacts; gitignored
├── docker-compose.yml
├── main.py                      # Day 2 experiment entry point
└── requirements.txt
```

## Getting started

### Prerequisites

- Git
- Docker Engine or Docker Desktop with the `docker compose` command
- The original SISA checkpoint set at `checkpoints/shard_0/` through `checkpoints/shard_4/`, with `slice_0.pt` through `slice_4.pt` in each shard directory, to process API deletion requests

The checkpoint directories are gitignored and are not included in a fresh clone. The backend can start without them, but `POST /api/v1/unlearn` returns `503` until the complete original checkpoint set is available. The root-level `main.py` is the experiment script that trains the original models and runs the Day 2 comparison; it is not run automatically by Compose.

### Clone and configure

```powershell
git clone https://github.com/adilzainulsyed/Model-Vault-.git
cd Model-Vault-
Copy-Item .env.example .env
```

Edit `.env` and set values for the variables below. Use a strong, private database password instead of the example placeholder. Keep the `DATABASE_URL` credentials and database name consistent with the corresponding `POSTGRES_*` settings. In the Compose network, the database hostname in `DATABASE_URL` must be `db`.

| Variable | Used by |
| --- | --- |
| `POSTGRES_USER` | PostgreSQL container |
| `POSTGRES_PASSWORD` | PostgreSQL container |
| `POSTGRES_DB` | PostgreSQL container |
| `DATABASE_URL` | FastAPI backend; PostgreSQL connection using psycopg 3 |

The frontend image receives `VITE_API_BASE_URL` as a Docker build argument from Compose, set to `http://localhost:8000` for a browser running on the host. A separate `frontend/.env.example` is present for frontend development outside the Compose setup.

### Build and start

From the repository root:

```powershell
docker compose up --build -d
```

Open:

- Dashboard: <http://localhost:5173>
- API root: <http://localhost:8000/>
- Swagger UI: <http://localhost:8000/docs>
- API health: <http://localhost:8000/health>

Stop the services while retaining the PostgreSQL data volume:

```powershell
docker compose down
```

Do not add `--volumes` (`-v`) if you want to retain the database volume.

## API documentation

The interactive API reference is available at [Swagger UI](http://localhost:8000/docs). All routes below are implemented in [`api/main.py`](api/main.py).

### `GET /`

Returns basic API identity and runtime status.

```json
{
  "project": "ModelVault",
  "description": "SISA-based Machine Unlearning Framework",
  "version": "1.0.0",
  "status": "running"
}
```

### `GET /health`

Checks connectivity to PostgreSQL. On success, returns `status`, `service`, and `database` strings. Returns HTTP `503` with a `detail` message when the database is unavailable.

```json
{
  "status": "healthy",
  "service": "ModelVault API",
  "database": "connected"
}
```

### `GET /api/v1/experiments/latest`

Returns the contents of [`experiments/day2_results.json`](experiments/day2_results.json), including the deleted sample ID, affected shard and slice, replay count, selective and full-retraining runtimes, speedup, deleted-sample probability difference, both accuracies, and mean test probability difference. Returns HTTP `404` if the report is missing and `500` if its JSON is invalid.

### `POST /api/v1/unlearn`

Submits a sample deletion request. The JSON body requires `sample_id` to be a non-negative integer.

```json
{
  "sample_id": 1250
}
```

On success, the response contains `status`, `sample_id`, `shard_id`, `affected_slice`, `replayed_slices`, `unlearning_time`, `checkpoint_version`, and `checkpoint_output`.

```json
{
  "status": "success",
  "sample_id": 1250,
  "shard_id": 0,
  "affected_slice": 2,
  "replayed_slices": 3,
  "unlearning_time": 0.49,
  "checkpoint_version": "run_<generated-id>",
  "checkpoint_output": "unlearning_runs/run_<generated-id>"
}
```

Invalid bodies receive HTTP `422`. A previously successful deletion of the same sample returns `409`; an unknown sample ID returns `404`; missing original checkpoints return `503`. The returned run identifier is generated for each execution.

### `GET /api/v1/unlearning/history`

Returns all persisted unlearning requests, newest first:

```json
{
  "requests": [
    {
      "id": "<request-uuid>",
      "sample_id": 1250,
      "status": "success",
      "created_at": "<ISO-8601 timestamp>",
      "completed_at": "<ISO-8601 timestamp>"
    }
  ]
}
```

`completed_at` is `null` while a request has not completed.

### `GET /api/v1/unlearning/{request_id}`

Returns one request with associated experiment and checkpoint-version records. `request_id` must be a UUID. Returns HTTP `404` when no request exists.

```json
{
  "request": {
    "id": "<request-uuid>",
    "sample_id": 1250,
    "status": "success",
    "created_at": "<ISO-8601 timestamp>",
    "completed_at": "<ISO-8601 timestamp>"
  },
  "experiment": {
    "id": 1,
    "request_id": "<request-uuid>",
    "affected_shard": 0,
    "affected_slice": 2,
    "replayed_slices": 3,
    "unlearning_time": 0.49,
    "full_retraining_time": null,
    "speedup": null
  },
  "checkpoint_version": {
    "id": 1,
    "request_id": "<request-uuid>",
    "version_name": "run_<generated-id>",
    "original_checkpoint_path": "<checkpoint-directory>",
    "updated_checkpoint_path": "<run-directory>",
    "created_at": "<ISO-8601 timestamp>"
  }
}
```

`experiment` and `checkpoint_version` are `null` if the corresponding record is absent. API-triggered deletion runs record their selective runtime; the full-retraining runtime and speedup are `null` for those individual requests because the comparison is performed by the separate experiment script.

## Benchmark results

The recorded Day 2 experiment in [`experiments/day2_results.json`](experiments/day2_results.json) reports:

| Measurement | Recorded result |
| --- | ---: |
| Dataset | MNIST |
| Topology | 5 shards × 5 slices |
| Test accuracy (selective unlearning) | 94.38% |
| Test accuracy (full retraining reference) | 94.38% |
| Selective unlearning runtime | 0.49 seconds |
| Full retraining runtime | 3.81 seconds |
| Measured speedup | 7.80× |
| Mean test probability difference | 0.000000 |

These are results from one recorded experiment and are not universal performance guarantees. A zero measured probability difference in this experiment is not proof of formal machine unlearning or a general guarantee that a model has forgotten a sample.

## Dashboard screenshots

No dashboard screenshots are currently present in the repository, so none are embedded here.

## Limitations and future improvements

- **Narrow model and dataset scope:** The implementation currently targets MNIST and a single MLP architecture.
- **Fixed topology and training setup:** The API uses five shards, five slices, fixed partition/training seeds, two epochs per slice, and a fixed learning rate.
- **Checkpoint dependency:** API deletion requires a complete original checkpoint set that is not tracked in Git.
- **Deletion runs start from the original checkpoints:** Each request creates a run from the original checkpoint tree rather than continuing from a prior unlearning run. Distinct deletion requests therefore do not compose into a cumulative sequence of removals.
- **Experimental evidence only:** The recorded benchmark compares one sample removal and one configuration; it is not a formal privacy or unlearning certification.

Reasonable future work includes supporting configurable datasets and model architectures, managing checkpoint creation and provenance as part of deployment, composing multiple deletion requests safely, and evaluating unlearning with broader datasets and formal or established verification methods. These are potential extensions, not capabilities claimed by the current implementation.

## License

No license has been specified yet.
