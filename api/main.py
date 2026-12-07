
from contextlib import contextmanager
from datetime import datetime, timezone
import errno
import json
import logging
import os
from pathlib import Path
import shutil
import threading
import time
import uuid

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, StrictInt

from src.dataset import load_mnist
from src.partitioner import partition_dataset
from src.unlearning import unlearn_sample

app = FastAPI(
    title="ModelVault API",
    description="SISA-based Machine Unlearning Framework",
    version="1.0.0"
)

# Allow the React development server to communicate with FastAPI.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

ROOT_DIR = Path(__file__).resolve().parent.parent
RESULTS_FILE = ROOT_DIR / "experiments" / "day2_results.json"
CHECKPOINTS_DIR = ROOT_DIR / "checkpoints"
UNLEARNING_RUNS_DIR = ROOT_DIR / "unlearning_runs"
AUDIT_FILE = UNLEARNING_RUNS_DIR / "deletion_audit.json"
LOCK_FILE = UNLEARNING_RUNS_DIR / ".unlearning.lock"

NUM_SHARDS = 5
NUM_SLICES = 5
PARTITION_SEED = 42
TRAINING_EPOCHS = 2
LEARNING_RATE = 0.001

logger = logging.getLogger(__name__)
_UNLEARNING_THREAD_LOCK = threading.Lock()


class UnlearnRequest(BaseModel):
    sample_id: StrictInt = Field(ge=0)


@contextmanager
def _exclusive_unlearning_lock():
    UNLEARNING_RUNS_DIR.mkdir(parents=True, exist_ok=True)

    with _UNLEARNING_THREAD_LOCK:
        with LOCK_FILE.open("a+b") as lock_file:
            if os.name == "nt":
                import msvcrt

                lock_file.seek(0, os.SEEK_END)
                if lock_file.tell() == 0:
                    lock_file.write(b"\0")
                    lock_file.flush()
                lock_file.seek(0)

                while True:
                    try:
                        msvcrt.locking(
                            lock_file.fileno(),
                            msvcrt.LK_NBLCK,
                            1
                        )
                        break
                    except OSError as error:
                        if error.errno not in (
                            errno.EACCES,
                            errno.EDEADLK,
                            errno.EAGAIN
                        ):
                            raise
                        time.sleep(0.1)

                try:
                    yield
                finally:
                    lock_file.seek(0)
                    msvcrt.locking(
                        lock_file.fileno(),
                        msvcrt.LK_UNLCK,
                        1
                    )
            else:
                import fcntl

                fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
                try:
                    yield
                finally:
                    fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


def _read_deletion_audit():
    if not AUDIT_FILE.exists():
        return {"deleted_samples": {}}

    with AUDIT_FILE.open("r", encoding="utf-8") as file:
        audit = json.load(file)

    if not isinstance(audit, dict) or not isinstance(
        audit.get("deleted_samples"), dict
    ):
        raise ValueError("Deletion audit file has an invalid structure")

    return audit


def _write_deletion_audit(audit):
    temporary_file = (
        UNLEARNING_RUNS_DIR / f".deletion_audit_{uuid.uuid4().hex}.tmp"
    )
    try:
        with temporary_file.open("w", encoding="utf-8") as file:
            json.dump(audit, file, indent=2)
            file.write("\n")
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary_file, AUDIT_FILE)
    finally:
        if temporary_file.exists():
            temporary_file.unlink()


def _validate_original_checkpoints():
    missing = [
        CHECKPOINTS_DIR / f"shard_{shard_id}" / f"slice_{slice_id}.pt"
        for shard_id in range(NUM_SHARDS)
        for slice_id in range(NUM_SLICES)
        if not (
            CHECKPOINTS_DIR
            / f"shard_{shard_id}"
            / f"slice_{slice_id}.pt"
        ).is_file()
    ]

    if missing:
        logger.error(
            "Original SISA checkpoints are missing: %s",
            ", ".join(str(path) for path in missing)
        )
        raise HTTPException(
            status_code=503,
            detail="Original SISA checkpoints are missing or incomplete"
        )


def _remove_run_directory(run_dir):
    if run_dir.exists():
        try:
            shutil.rmtree(run_dir)
        except OSError:
            logger.exception(
                "Could not remove failed unlearning run %s",
                run_dir
            )


@app.get("/")
def root():
    return {
        "project": "ModelVault",
        "description": "SISA-based Machine Unlearning Framework",
        "version": "1.0.0",
        "status": "running"
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "service": "ModelVault API"
    }


@app.get("/api/v1/experiments/latest")
def latest_experiment():
    if not RESULTS_FILE.exists():
        raise HTTPException(
            status_code=404,
            detail="No experiment results found"
        )

    try:
        with open(RESULTS_FILE, "r", encoding="utf-8") as file:
            results = json.load(file)
        return results
    except json.JSONDecodeError:
        raise HTTPException(
            status_code=500,
            detail="Experiment results file contains invalid JSON"
        )


@app.post("/api/v1/unlearn")
def unlearn(request: UnlearnRequest):
    run_dir = None

    try:
        with _exclusive_unlearning_lock():
            audit = _read_deletion_audit()
            sample_key = str(request.sample_id)

            if sample_key in audit["deleted_samples"]:
                raise HTTPException(
                    status_code=409,
                    detail=f"Sample ID {request.sample_id} has already been deleted"
                )

            _validate_original_checkpoints()

            images, labels, sample_ids, _ = load_mnist(
                data_dir=str(ROOT_DIR / "data")
            )
            shards, metadata = partition_dataset(
                images,
                labels,
                sample_ids,
                num_shards=NUM_SHARDS,
                num_slices=NUM_SLICES,
                seed=PARTITION_SEED
            )

            if request.sample_id not in metadata:
                raise HTTPException(
                    status_code=404,
                    detail=f"Sample ID {request.sample_id} was not found"
                )

            run_id = f"run_{uuid.uuid4().hex}"
            run_dir = UNLEARNING_RUNS_DIR / run_id
            run_dir.mkdir()

            for shard_id in range(NUM_SHARDS):
                source = CHECKPOINTS_DIR / f"shard_{shard_id}"
                destination = run_dir / f"shard_{shard_id}"
                shutil.copytree(source, destination)

            _, stats = unlearn_sample(
                sample_id=request.sample_id,
                shards=shards,
                metadata=metadata,
                checkpoint_dir=str(run_dir),
                epochs=TRAINING_EPOCHS,
                learning_rate=LEARNING_RATE
            )

            audit["deleted_samples"][sample_key] = {
                "checkpoint_version": run_id,
                "shard_id": stats["shard_id"],
                "affected_slice": stats["affected_slice"],
                "replayed_slices": stats["replayed_slices"],
                "unlearning_time": stats["unlearning_time"],
                "completed_at": datetime.now(timezone.utc).isoformat()
            }
            _write_deletion_audit(audit)

            return {
                "status": "success",
                "sample_id": stats["sample_id"],
                "shard_id": stats["shard_id"],
                "affected_slice": stats["affected_slice"],
                "replayed_slices": stats["replayed_slices"],
                "unlearning_time": stats["unlearning_time"],
                "checkpoint_version": run_id,
                "checkpoint_output": run_dir.relative_to(ROOT_DIR).as_posix()
            }
    except HTTPException:
        if run_dir is not None:
            _remove_run_directory(run_dir)
        raise
    except (json.JSONDecodeError, OSError, ValueError):
        if run_dir is not None:
            _remove_run_directory(run_dir)
        logger.exception(
            "Unlearning request failed for sample_id=%s",
            request.sample_id
        )
        raise HTTPException(
            status_code=500,
            detail="Unable to complete the unlearning request"
        )
    except Exception:
        if run_dir is not None:
            _remove_run_directory(run_dir)
        logger.exception(
            "Unexpected unlearning failure for sample_id=%s",
            request.sample_id
        )
        raise HTTPException(
            status_code=500,
            detail="Unable to complete the unlearning request"
        )
