# ModelVault Technical Architecture

This document describes the current implementation in the repository. It focuses on data flow, training state, deletion behavior, persistence, and deployment boundaries; it does not imply a general-purpose or formally certified unlearning system.

## 1. System overview

ModelVault is a small end-to-end SISA experiment. Python modules under [`src/`](../src/) implement MNIST loading, partitioning, training, checkpoint replay, aggregation, and the full-retraining reference. [`api/main.py`](../api/main.py) exposes the experiment through FastAPI and persists request metadata in PostgreSQL. The React dashboard calls that API and displays run history, artifacts, and the fixed five-by-five shard/slice topology. Docker Compose wires the services and mounts the ML artifacts.

| Component | Responsibility and implementation |
| --- | --- |
| Dataset and partitioning | [`src/dataset.py`](../src/dataset.py) loads and normalizes MNIST, creates stable integer IDs from training-set positions, and exposes a non-shuffled test loader. [`src/partitioner.py`](../src/partitioner.py) deterministically shuffles training indices and maps each ID to a shard and slice. |
| SISA training engine | [`src/sisa.py`](../src/sisa.py) initializes one MLP and Adam optimizer per shard, then trains the shard's slices sequentially using [`src/trainer.py`](../src/trainer.py). |
| Checkpoint management | SISA writes a checkpoint after every slice. During an API deletion, the backend copies the original shard checkpoint directories into a uniquely named run directory; replay overwrites checkpoints in the affected shard of that copy. The original checkpoint tree is not updated by this API path. |
| Unlearning engine | [`src/unlearning.py`](../src/unlearning.py) finds the target's slice, restores the prior model and optimizer state or initializes a shard model for slice zero, filters out the target sample, and replays the affected shard's remaining slices. |
| Evaluation and retraining comparison | [`src/retraining.py`](../src/retraining.py) removes the sample from the partitioned data and trains all shard models again. [`src/evaluation.py`](../src/evaluation.py) compares test accuracies and mean absolute test-probability differences. [`main.py`](../main.py) runs the recorded Day 2 experiment and writes its JSON report. |
| FastAPI application | [`api/main.py`](../api/main.py) validates deletion input, coordinates the unlearning workflow, handles exceptions and cleanup, exposes history/detail/health routes, and serializes database records. |
| PostgreSQL persistence | [`api/database.py`](../api/database.py) loads the database URL, builds the SQLAlchemy engine/session factory, initializes tables, and checks connectivity. [`api/models.py`](../api/models.py) defines request, experiment, and checkpoint-version tables. |
| React dashboard | [`frontend/src/App.tsx`](../frontend/src/App.tsx) defines client-side routes. [`frontend/src/services/api.ts`](../frontend/src/services/api.ts) calls FastAPI, and [`frontend/src/context/AppDataContext.tsx`](../frontend/src/context/AppDataContext.tsx) shares request, benchmark, detail, and health state across pages. |
| Docker Compose infrastructure | [`docker-compose.yml`](../docker-compose.yml) runs PostgreSQL, the API, and the production frontend. The backend mounts local data and artifact directories; PostgreSQL stores its data in a named volume. |

The API produces versioned checkpoint artifacts and database records. The repository does not expose a model-inference endpoint or a serving model registry that automatically promotes an unlearned run to a live model.

## 2. SISA training architecture

### Training sequence

1. `load_mnist()` in [`src/dataset.py`](../src/dataset.py) loads train and test splits through Torchvision. Images are converted to tensors and normalized with MNIST mean `0.1307` and standard deviation `0.3081`. Training IDs are `0` through `len(train_dataset) - 1`; the test loader uses batches of 128 and `shuffle=False`.
2. `partition_dataset()` in [`src/partitioner.py`](../src/partitioner.py) seeds a PyTorch generator with `42`, permutes the training indices, and splits them into five shards using `torch.tensor_split`.
3. Each shard's ordered index list is divided into five sequential slices, also using `torch.tensor_split`. The partitioner returns both the nested shard/slice data and an in-memory mapping from sample ID to `{shard_id, slice_id}`. It does not stratify by label.
4. `SISA.train()` in [`src/sisa.py`](../src/sisa.py) initializes a fresh [`MLP`](../src/model.py) and Adam optimizer for each shard. Each model is independent. The MLP flattens a 28×28 image and uses linear layers `784 → 256 → 128 → 10` with ReLU activations between the hidden layers.
5. Within a shard, `train_slice()` is called in slice order, passing the same model and optimizer through the slice sequence. It uses `CrossEntropyLoss`, batches of 128, and a shuffled `DataLoader` whose generator is seeded per slice.
6. After each slice, `SISA.train()` saves a checkpoint named `checkpoints/shard_<shard_id>/slice_<slice_id>.pt`. Training defaults are two epochs and learning rate `0.001`; the API sets these values explicitly.
7. [`src/aggregator.py`](../src/aggregator.py) runs each shard model independently, applies softmax to each model's logits, and averages the resulting class-probability tensors. The final predicted class is the argmax of this averaged probability distribution. This is probability averaging, not parameter or logit averaging.

The shard initialization seed is `1000 + shard_id`. The per-slice loader seed is `5000 + shard_id * 100 + slice_id`. These seeds are derived by code rather than stored as fields in the initial checkpoint.

```mermaid
flowchart TD
    A[Load normalized MNIST and stable sample IDs] --> B[Seeded permutation: seed 42]
    B --> C[Split indices into five shards]
    C --> D[Split each shard into five sequential slices]
    D --> E[Initialize one MLP and Adam optimizer per shard]
    E --> F[Train slice 0, then slice 1 through slice 4]
    F --> G[Save model and optimizer checkpoint after every slice]
    G --> H[One trained model per shard]
    H --> I[Softmax each model's logits]
    I --> J[Average class probabilities]
    J --> K[Argmax gives ensemble prediction]
```

### Training details

`train_slice()` in [`src/trainer.py`](../src/trainer.py) creates a `TensorDataset` from the passed images and labels, then a `DataLoader` with `shuffle=True` and a seeded generator. For each minibatch it clears gradients, computes cross-entropy loss, backpropagates, and updates the model through the supplied optimizer. The optimizer is not recreated between slices in initial SISA training.

`SISA` selects CUDA when available and otherwise CPU. The API container installs CPU PyTorch wheels, so its normal Compose deployment runs the training/replay work on CPU.

## 3. Checkpoint design

The initial checkpoint dictionary is saved in [`SISA.train()`](../src/sisa.py) with these keys:

| Key | Stored value | Purpose |
| --- | --- | --- |
| `model_state_dict` | PyTorch model parameters and buffers | Restores the learned model state at the end of the slice. |
| `optimizer_state_dict` | Adam optimizer state | Preserves optimizer state, including its per-parameter update history, when continuing from a checkpoint. Recreating Adam without this state would not be an equivalent continuation. |
| `shard_id` | Integer shard index | Identifies the shard to which the checkpoint belongs. |
| `slice_id` | Integer slice index | Identifies the end-of-slice training boundary represented by the checkpoint. |
| `processed_sample_ids` | Tensor containing the IDs in all slices up to and including this one | Records the training prefix represented by the checkpoint. This is provenance/history metadata; current deletion lookup uses the freshly reconstructed partition mapping rather than consulting this field. |
| `config` | `epochs`, `learning_rate`, and `batch_size` | Records the principal training parameters associated with that checkpoint. |

The current replay path in [`src/unlearning.py`](../src/unlearning.py) loads both model and optimizer state from the checkpoint immediately before the affected slice. Preserving optimizer state matters because the optimizer is stateful across slices; replaying from only model weights would restart that optimizer history. The data-loader order is made repeatable by deriving the same per-slice seed from the shard and slice indices.

For a deletion run, replay writes the same keys with rebuilt `processed_sample_ids` that omit the deleted ID, and adds `deleted_sample_ids: [sample_id]`. This extra field is written for replayed checkpoints; it is not present in the initial SISA checkpoint dictionary. The checkpoint's `config` does not itself persist the random seeds.

The API validates that all 25 original checkpoint files exist before starting. It copies each original `shard_<id>` directory into `unlearning_runs/run_<uuid>/`, then points the replay engine at that copy. The affected shard's checkpoint files in the new run are replaced as replay proceeds; other copied shard files are not rewritten. This preserves the original checkpoint tree but also means that each new API run starts from the original tree rather than from the previous successful run.

The standalone [`main.py`](../main.py) benchmark behaves differently: it calls `unlearn_sample()` with `./checkpoints` directly, so the benchmark replay overwrites the affected shard's files in that directory. The API explicitly passes its copied run directory instead. Running the standalone benchmark can therefore change the checkpoint files later used as the API's assumed original set; there is no provenance check that detects or restores that state.

## 4. Machine unlearning workflow

### API deletion path

1. The request model `UnlearnRequest` in [`api/main.py`](../api/main.py) requires `sample_id` to be a strict integer greater than or equal to zero. FastAPI/Pydantic rejects malformed values before the endpoint body runs.
2. The endpoint creates and commits a `pending` `UnlearningRequest`, then enters the unlearning lock.
3. Under the lock, it checks whether that sample already has a successful request. It next validates the original checkpoint files, loads MNIST, recreates the fixed 5×5 partition with seed `42`, and checks that the ID appears in the training partition.
4. The endpoint creates a new UUID-based run directory and copies all five original shard checkpoint directories into it.
5. `unlearn_sample()` in [`src/unlearning.py`](../src/unlearning.py) gets the target's shard and slice from the partition metadata. For a slice after zero, it restores the prior slice's model and optimizer state. For slice zero, it initializes the shard model with the original shard initialization seed and a fresh Adam optimizer.
6. For the affected slice and all later slices in that shard, replay creates a mask excluding the target ID, trains on the remaining images and labels using the corresponding original per-slice seed, rebuilds processed-ID history without the deleted sample, and saves an updated checkpoint in the run directory.
7. Other shard checkpoints are copied into the run directory but are not retrained or rewritten. The separate in-memory ensemble logic in `main.py` likewise replaces only the affected shard model for its experiment comparison.
8. The API marks the request successful and, in one database transaction, stores an `Experiment` row and a `CheckpointVersion` row. It returns the run ID and affected shard/slice statistics.

```mermaid
flowchart TD
    A[POST with sample_id] --> B{Strict integer and non-negative?}
    B -- No --> E[HTTP 422]
    B -- Yes --> C[Commit pending request]
    C --> D[Acquire thread and file lock]
    D --> F{Previously successful sample?}
    F -- Yes --> G[HTTP 409 and mark new request failed]
    F -- No --> H{All original checkpoints present?}
    H -- No --> I[HTTP 503 and mark request failed]
    H -- Yes --> J[Load MNIST and rebuild seeded partition]
    J --> K{Sample ID found?}
    K -- No --> L[HTTP 404 and mark request failed]
    K -- Yes --> M[Copy original checkpoints to run directory]
    M --> N[Restore prior slice or initialize slice 0]
    N --> O[Filter sample and replay affected and later slices]
    O --> P[Save updated checkpoints in run copy]
    P --> Q[Commit success, experiment, and checkpoint metadata]
    Q --> R[Return run and replay statistics]
```

### Difference from full retraining

The selective path replays one shard from the affected slice onward. The comparison implementation in [`src/retraining.py`](../src/retraining.py) first removes the target ID from all shard/slice tensors, then constructs a new `SISA` instance and trains all five shard models from the beginning. It uses the same partitioned dataset, number of shards/slices, two epochs, learning rate, shard initialization seed scheme, and per-slice loader seed scheme.

This code-level comparison is a reproducible experiment under the recorded settings, not a proof that a deployed model has no residual information about the record. The API does not expose inference from or automatically activate the output checkpoints.

## 5. Evaluation methodology

The experiment entry point [`main.py`](../main.py) performs the following:

- Loads MNIST and creates the 5-shard × 5-slice partition with seed `42`.
- Trains the original SISA models with two epochs per slice and learning rate `0.001`.
- Selectively unlearns sample ID `1250`.
- Builds a clean reference by removing the sample from the partition and fully retraining every shard with the same SISA configuration and seed rules.
- Evaluates both five-model ensembles on the same MNIST test loader.
- Compares prediction probabilities on the full test set and separately compares the two ensembles' probabilities for the deleted sample.
- Writes the results to [`experiments/day2_results.json`](../experiments/day2_results.json).

`evaluate_ensemble()` measures accuracy as the percentage of test labels matching the argmax of the mean shard probability. `compare_models()` calculates mean absolute probability difference over the test examples and ten classes: the accumulated absolute difference divided by `number_of_test_samples * 10`. `main.py` separately calculates the mean absolute probability difference for the selected deleted sample.

| Day 2 result | Recorded value |
| --- | ---: |
| Dataset and topology | MNIST; 5 shards × 5 slices |
| Selective-unlearning test accuracy | 94.38% |
| Full-retraining test accuracy | 94.38% |
| Selective-unlearning runtime | 0.488809 seconds (0.49 s rounded) |
| Full-retraining runtime | 3.811028 seconds (3.81 s rounded) |
| Speedup (`full_retraining_time / selective_unlearning_time`) | 7.796553× (7.80× rounded) |
| Mean test-set probability difference | 0.000000 |
| Deleted-sample probability difference | 0.000000 |

The recorded values describe one experiment and one model/data configuration. The selective timer starts inside `unlearn_sample()` and includes checkpoint restoration, replay, and replay-checkpoint writes; in the API path it does **not** include API-side MNIST loading, partition construction, or copying the original checkpoints into the run directory. The full-retraining timer starts inside `full_retrain()` and includes sample filtering and training/checkpointing of all shards. The overall benchmark does not include the initial original-model training in either reported deletion/retraining runtime.

Equal measured accuracy and zero probability difference in this experiment are observations, not universal runtime or quality guarantees and not formal machine-unlearning certification.

## 6. Backend architecture

### Application responsibilities

[`api/main.py`](../api/main.py) owns HTTP routing, fixed SISA configuration, database lifecycle coordination, file operations, error translation, and response serialization. The model/data logic remains in `src/`. The routes are:

- `GET /` reports API identity.
- `GET /health` checks PostgreSQL connectivity.
- `GET /api/v1/experiments/latest` reads the static Day 2 JSON report from disk.
- `POST /api/v1/unlearn` executes the deletion workflow and records the result.
- `GET /api/v1/unlearning/history` returns request rows newest first.
- `GET /api/v1/unlearning/{request_id}` returns a request and its optional experiment/checkpoint metadata.

### Request lifecycle and transaction boundaries

The endpoint creates the pending request in its own transaction before it starts the long-running deletion work. Successful completion then updates that row and inserts the associated experiment and checkpoint metadata within a second transaction. Thus request history can represent pending, failed, and successful attempts. Failed attempts do not receive experiment/checkpoint rows through the normal deletion flow.

```mermaid
sequenceDiagram
    actor Browser
    participant API as FastAPI unlearn endpoint
    participant DB as PostgreSQL / SQLAlchemy
    participant Lock as Thread and file lock
    participant FS as Mounted artifact directories
    participant ML as MNIST partition and SISA replay

    Browser->>API: POST /api/v1/unlearn {sample_id}
    Note over API: Pydantic validates strict integer >= 0
    API->>DB: Insert pending request (commit)
    API->>Lock: Acquire exclusive unlearning lock
    API->>DB: Check for prior successful deletion
    API->>FS: Check all 25 original checkpoint files
    API->>ML: Load MNIST and rebuild fixed partition
    ML-->>API: Shards and sample-to-location metadata
    API->>FS: Copy original shard checkpoints to new run directory
    API->>ML: Restore prior state, filter target, replay suffix
    ML->>FS: Write replayed shard checkpoints into run copy
    ML-->>API: Affected shard/slice and runtime
    API->>DB: Mark success; insert experiment and checkpoint version (commit)
    API->>Lock: Release lock
    API-->>Browser: Success response and checkpoint run path

    Note over API,FS: On handled failures, remove the new run directory when possible and mark the request failed.
```

### Database sessions and startup

[`api/database.py`](../api/database.py) loads `.env` from the repository root and requires a PostgreSQL URL using the psycopg 3 driver. It normalizes `postgres://` and `postgresql://` prefixes to `postgresql+psycopg://`, creates a SQLAlchemy engine with `pool_pre_ping=True`, and provides a session factory. The `get_db()` dependency creates one session per request and closes it in a `finally` block. Endpoint reads and writes use SQLAlchemy transactions through `session.begin()`.

At FastAPI lifespan startup, `initialize_database()` calls SQLAlchemy `metadata.create_all()`. If the legacy `unlearning_runs/deletion_audit.json` exists, `_migrate_legacy_deletion_audit()` imports entries not already represented by successful request rows. The migration uses a PostgreSQL transaction-level advisory lock with key `734001`; that lock is specific to the migration path, not the general unlearning endpoint.

### Validation and error handling

- The Pydantic request model uses `StrictInt` and `Field(ge=0)`. Invalid or negative values are rejected by FastAPI with request-validation errors before an unlearning record is created.
- A previously successful deletion of the same sample produces HTTP `409`. The application checks this while holding the unlearning lock; a PostgreSQL partial unique index on successful sample IDs provides a persistence-level backstop.
- Missing/incomplete original checkpoints produce HTTP `503`; a non-negative ID absent from the reconstructed training partition produces HTTP `404`.
- SQLAlchemy persistence failures roll back the active session, remove the run directory when possible, attempt to mark the request failed, log the exception, and return HTTP `503`. If marking failure itself cannot be persisted, the endpoint also returns `503`.
- Handled filesystem, JSON, or value errors and unexpected exceptions remove the run directory when possible, attempt to mark the request failed, log the failure, and return HTTP `500`. If failure-state persistence fails, the response is `503`.
- `GET /health` executes `SELECT 1`; database errors are logged and surfaced as HTTP `503`. The root endpoint does not test the database.
- The experiment route returns `404` when its report file is absent and `500` if that file contains invalid JSON.

The initial pending-row transaction is committed before training/replay. If the API process terminates abruptly before its exception handlers execute, that row can remain `pending`; no background reconciliation worker is implemented.

### Concurrency

`_exclusive_unlearning_lock()` combines a Python `threading.Lock` with an OS file lock on `unlearning_runs/.unlearning.lock` (`fcntl.flock` on POSIX and `msvcrt.locking` on Windows). This serializes unlearning work within the process and coordinates processes that can access and honor the same lock file. It is not a distributed lock service and does not coordinate independent hosts or replicas without a shared filesystem and compatible lock semantics. The database partial unique index prevents more than one successful row for the same sample even if application-level coordination is insufficient.

## 7. Database design

The SQLAlchemy schema in [`api/models.py`](../api/models.py) defines three tables. The models declare foreign keys and uniqueness constraints but no ORM `relationship()` properties.

### `UnlearningRequest` → `unlearning_requests`

| Field | SQLAlchemy type / constraint | Meaning |
| --- | --- | --- |
| `id` | UUID primary key, generated with `uuid.uuid4` | Request identifier returned by history/detail APIs. |
| `sample_id` | Non-null integer, indexed | MNIST training-set position requested for deletion. |
| `status` | Non-null string of length 16; check constraint restricts values to `pending`, `success`, or `failed` | Current request outcome. |
| `created_at` | Non-null timezone-aware datetime, UTC default | Request creation time. |
| `completed_at` | Nullable timezone-aware datetime | Completion/failure time when set by the request handler or legacy migration. |

`uq_unlearning_request_success_sample` is a PostgreSQL partial unique index on `sample_id` with predicate `status = 'success'`. It permits multiple pending/failed attempts for a sample but only one successful deletion record for that sample.

### `Experiment` → `experiments`

| Field | SQLAlchemy type / constraint | Meaning |
| --- | --- | --- |
| `id` | Integer primary key | Experiment-row identifier. |
| `request_id` | Non-null UUID foreign key to `unlearning_requests.id`, unique | Associates at most one experiment row with a request. |
| `affected_shard`, `affected_slice`, `replayed_slices` | Non-null integers | Replay location and count. |
| `unlearning_time` | Non-null float | Time reported by `unlearn_sample()`. |
| `full_retraining_time`, `speedup` | Nullable floats | Optional comparison values; API deletion runs set both to `null`. |

### `CheckpointVersion` → `checkpoint_versions`

| Field | SQLAlchemy type / constraint | Meaning |
| --- | --- | --- |
| `id` | Integer primary key | Checkpoint-version row identifier. |
| `request_id` | Non-null UUID foreign key to `unlearning_requests.id`, unique | Associates at most one checkpoint-version row with a request. |
| `version_name` | Non-null string of length 255 | Generated run name. |
| `original_checkpoint_path`, `updated_checkpoint_path` | Non-null strings of length 1024 | Stored path values for the base and run directories. |
| `created_at` | Non-null timezone-aware datetime, UTC default | Metadata creation time. |

The foreign keys and unique `request_id` constraints establish one-to-zero-or-one experiment and checkpoint-version records per request. A pending or failed request may have neither record.

```mermaid
erDiagram
    UNLEARNING_REQUESTS ||--o| EXPERIMENTS : "has"
    UNLEARNING_REQUESTS ||--o| CHECKPOINT_VERSIONS : "has"

    UNLEARNING_REQUESTS {
        uuid id PK
        int sample_id
        string status
        datetime created_at
        datetime completed_at
    }
    EXPERIMENTS {
        int id PK
        uuid request_id FK
        int affected_shard
        int affected_slice
        int replayed_slices
        float unlearning_time
        float full_retraining_time
        float speedup
    }
    CHECKPOINT_VERSIONS {
        int id PK
        uuid request_id FK
        string version_name
        string original_checkpoint_path
        string updated_checkpoint_path
        datetime created_at
    }
```

## 8. Frontend architecture

### Routing and shared state

[`frontend/src/App.tsx`](../frontend/src/App.tsx) uses React Router with lazy-loaded page modules. Routes are:

| Route | Page | Responsibility |
| --- | --- | --- |
| `/` | `Overview` | Request counts, average recorded unlearning runtime, recent history, and topology summary. |
| `/unlearning` | `Unlearning` | Sample-ID entry, client-side validation, confirmation, submission, and success summary. |
| `/history` | `History` | Search/filter/paginate persisted requests. |
| `/history/:requestId` | `RequestDetail` | Retrieve and display a request, experiment fields, and checkpoint metadata. |
| `/analytics` | `Analytics` | Display the fixed topology, request-specific affected/replayed cells, experiment runtime charts, and request activity. |
| `/system` | `SystemStatus` | Show API and database health and frontend session status. |

Unknown routes redirect to `/`. The page routes are nested under `AppShell`.

[`frontend/src/services/api.ts`](../frontend/src/services/api.ts) wraps Axios calls to the root, health, latest experiment, history, request-detail, and unlearn endpoints. The API base URL comes from the built `VITE_API_BASE_URL` variable and falls back to `http://127.0.0.1:8000`; root and health checks use five-second timeouts, while the client default is 30 seconds. API errors are converted into user-facing messages.

`AppDataProvider` in [`frontend/src/context/AppDataContext.tsx`](../frontend/src/context/AppDataContext.tsx) initially fetches request history, the static experiment report, and API root/health status. It shares loading/error state and cached request details. It also coalesces concurrent fetches for the same detail while one request is in flight. `checkBackend()` requests both API root and health; if either fails, the shared connection state becomes disconnected.

### Submission and record retrieval

The `Unlearning` page accepts a non-negative safe integer in the browser, then presents a confirmation dialog before calling `POST /api/v1/unlearn`. The browser-side check improves input UX but does not replace the backend's strict Pydantic validation. After success, the page refreshes request history and matches the successful sample record to obtain its request UUID for a detail link.

`History` filters by status and searches by sample ID or request UUID, then paginates ten records at a time. `RequestDetail` loads one detail response through the shared context and presents the experiment and checkpoint fields. The overview loads details for successful requests to calculate the average recorded runtime; it does not calculate an average from the separate static benchmark report.

### Analytics and health

`Analytics` reads the latest static Day 2 experiment for the runtime bar chart and quality metrics. It derives request activity counts from history timestamps and fetches the selected request's detail to highlight the affected shard and slice plus later replayed slices. The grid is hard-coded to five shards and five slices; it is not a general topology renderer. Individual API runs do not have a full-retraining timing, so that comparison is shown only from the static experiment report.

`SystemStatus` checks API root and `/health` when entered, allows manual checks, and polls every 15 seconds while the page is mounted. Polling stops when the user leaves the page. A successful health response confirms the API can query PostgreSQL; it does not validate checkpoint presence or model-artifact readiness.

## 9. Container architecture

### Services and data flow

[`docker-compose.yml`](../docker-compose.yml) defines three services and a named volume:

| Compose service | Image/build | Ports and dependencies | Health/readiness |
| --- | --- | --- | --- |
| `db` | `postgres:17-alpine` | Host `5432` to container `5432`; stores database files in `postgres_data` at `/var/lib/postgresql/data`. | `pg_isready` uses the configured database/user every 10 seconds (5-second timeout, 5 retries, 10-second start period); backend waits for this health check. |
| `backend` | Built from repository root with [`api/Dockerfile`](../api/Dockerfile) | Host `8000` to container `8000`; waits for healthy `db`. | Requests `http://127.0.0.1:8000/health` every 30 seconds (5-second timeout, 3 retries, 30-second start period). This API check also tests PostgreSQL connectivity. |
| `frontend` | Built from `frontend/` with [`frontend/Dockerfile`](../frontend/Dockerfile) | Host `5173` to Nginx container port `80`; waits for healthy backend. | Compose defines no frontend health check. |

Compose's default network lets the backend resolve the database service as `db`. It interpolates `POSTGRES_USER`, `POSTGRES_PASSWORD`, and `POSTGRES_DB` from the root `.env` into the database container and passes `DATABASE_URL` from that file to the backend; the URL must use the in-network hostname `db` and matching database credentials. Missing required variables cause Compose configuration to fail. The frontend build receives `VITE_API_BASE_URL` as a build argument, set by Compose to `http://localhost:8000`. The browser does not call an API proxy in Nginx; it calls FastAPI directly at that URL. FastAPI's configured CORS origin is `http://localhost:5173`.

```mermaid
flowchart LR
    Browser[User browser]
    subgraph Compose[Docker Compose network]
        Nginx[frontend: Nginx serving React build]
        API[backend: FastAPI and SISA code]
        DB[(db: PostgreSQL 17)]
    end
    Browser -->|UI: localhost:5173| Nginx
    Browser -->|REST: localhost:8000| API
    API -->|DATABASE_URL host db:5432| DB
    DB --> Volume[(postgres_data named volume)]
    API -->|bind mounts| Artifacts[Host data, checkpoints, experiments, unlearning_runs]
```

### Image construction and artifact mounts

The backend image starts from `python:3.12-slim`, installs CPU PyTorch/Torchvision and `requirements.txt`, creates a non-root `modelvault` user, and copies `api/` and `src/`. The Compose backend mounts `./checkpoints`, `./unlearning_runs`, `./experiments`, and `./data` into `/app` equivalents. The API therefore reads/writes local mounted artifacts rather than baking checkpoint files into the backend image.

The frontend image has a Node 22 Alpine build stage that runs `npm ci` and `npm run build`, passing `VITE_API_BASE_URL` into the Vite build. Its Nginx Alpine runtime stage serves the generated `dist/` files. [`frontend/nginx.conf`](../frontend/nginx.conf) uses `try_files ... /index.html`, enabling client-side routes to load through the SPA entry point.

The root [`.dockerignore`](../.dockerignore) excludes `.git`, `.env` files, virtual environments, caches, `.dump`/`.pt` files, `checkpoints/`, `unlearning_runs/`, `experiments/`, `data/`, `frontend/`, and `node_modules/` from the root build context. Because Compose bind-mounts the data/artifact directories and builds the frontend from its own context, these files are not required inside the backend image. Checkpoints still need to exist in the mounted host `checkpoints/` directory for deletion requests to succeed.

PostgreSQL's `postgres_data` volume is independent of the bind-mounted ML artifacts. `docker compose down` retains this volume; removing volumes would delete its persisted database files.

## 10. Failure handling and limitations

### Observed failure behavior

| Condition | Current behavior |
| --- | --- |
| Invalid, negative, or non-integer `sample_id` | FastAPI request validation rejects the body (normally HTTP `422`) before the endpoint creates a pending row. |
| Sample already has a successful deletion | The endpoint returns HTTP `409`; the new request row is marked failed if that update can be persisted. The partial unique index provides a database constraint against a second success. |
| Non-negative ID not in the training partition | The endpoint returns HTTP `404` and attempts to mark the pending request failed. |
| One or more original slice checkpoints are absent | The endpoint returns HTTP `503` before loading/replaying the model and attempts to mark the request failed. |
| Database access or transaction failure | The session is rolled back, artifacts are cleaned up when possible, and a best-effort failed status is stored. The API returns HTTP `503`; inability to persist the failed status also yields `503`. |
| Filesystem, JSON, value, or unexpected training/runtime error | The endpoint logs the failure, removes the new run directory when possible, marks the request failed when possible, and returns HTTP `500` (or `503` if failure status cannot be saved). |
| API/database health failure | `GET /health` returns HTTP `503` if the `SELECT 1` database check raises a SQLAlchemy error. |
| Process exits during a pending run | Exception handlers and cleanup do not run; a pending database row or partial run directory may remain. No recovery worker is implemented. |

The run directory cleanup helper is best-effort: cleanup failures are logged and do not replace the original request error. Database session cleanup is performed by the `get_db()` dependency.

### Scope and operational limits

- The API and frontend use a fixed 5×5 partition, fixed seeds, MNIST sample-position IDs, and a single MLP. Dataset/model/general topology configuration is not exposed as an API option.
- Original checkpoints are required and gitignored. The backend checks all 25 expected slice checkpoint files before accepting a deletion. A clean clone can start the services while still lacking the artifacts needed for deletion.
- The standalone benchmark writes selective-replay checkpoints directly into `./checkpoints`, whereas the API copies its input checkpoints into a run directory first. Reusing the standalone benchmark's output as the API's original checkpoint set can make that baseline no longer represent the original trained model.
- Each API deletion copies the original checkpoint tree. Distinct successful requests therefore do not form a cumulative sequence of removals; later requests can be based on original checkpoints that still include an earlier, different deleted sample. The database prevents repeating a successful sample ID, but it does not make different sample deletions cumulative.
- The file lock serializes threads and processes that share the lock file and use compatible OS file-lock behavior. It is not distributed coordination across independent hosts/replicas. The PostgreSQL partial unique index enforces one successful row per sample but does not make checkpoint filesystem changes transactional with the database.
- No application-level authentication or authorization is implemented in the inspected API. The configured CORS origin is a browser-origin policy, not an access-control mechanism.
- The workflow is an experimental selective-retraining implementation. The recorded benchmark is not a formal deletion certificate, privacy guarantee, or proof of behavior for other datasets/models.
- The API writes replayed checkpoints and audit metadata, but it does not activate the new checkpoint set in a deployed inference service. Promotion, model serving, checkpoint retention/garbage collection, and distributed artifact storage are outside the current implementation.
