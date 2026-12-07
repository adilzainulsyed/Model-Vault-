
from contextlib import asynccontextmanager, contextmanager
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
from typing import AsyncGenerator

from fastapi import Depends, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, StrictInt
from sqlalchemy import select, text
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.orm import Session

from api.database import (
    SessionLocal,
    check_database_connection,
    get_db,
    initialize_database,
)
from api.models import CheckpointVersion, Experiment, UnlearningRequest
from src.dataset import load_mnist
from src.partitioner import partition_dataset
from src.unlearning import unlearn_sample


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncGenerator[None, None]:
    initialize_database()
    _migrate_legacy_deletion_audit()
    yield


app = FastAPI(
    title="ModelVault API",
    description="SISA-based Machine Unlearning Framework",
    version="1.0.0",
    lifespan=lifespan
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


def _migrate_legacy_deletion_audit() -> None:
    if not AUDIT_FILE.is_file():
        return

    with AUDIT_FILE.open("r", encoding="utf-8") as file:
        audit = json.load(file)

    if not isinstance(audit, dict) or not isinstance(
        audit.get("deleted_samples"), dict
    ):
        raise ValueError("Deletion audit file has an invalid structure")

    session = SessionLocal()
    try:
        with session.begin():
            session.execute(
                text("SELECT pg_advisory_xact_lock(:lock_key)"),
                {"lock_key": 734001}
            )
            migrated_samples = set(session.scalars(
                select(UnlearningRequest.sample_id).where(
                    UnlearningRequest.status == "success"
                )
            ).all())

            for sample_key, details in audit["deleted_samples"].items():
                try:
                    sample_id = int(sample_key)
                except (TypeError, ValueError) as error:
                    raise ValueError(
                        f"Invalid sample ID in deletion audit: {sample_key}"
                    ) from error

                if sample_id in migrated_samples:
                    continue
                if not isinstance(details, dict):
                    raise ValueError(
                        f"Invalid deletion audit entry for sample {sample_id}"
                    )

                completed_at = datetime.fromisoformat(details["completed_at"])
                if completed_at.tzinfo is None:
                    completed_at = completed_at.replace(tzinfo=timezone.utc)

                record = UnlearningRequest(
                    sample_id=sample_id,
                    status="success",
                    created_at=completed_at,
                    completed_at=completed_at
                )
                session.add(record)
                session.flush()
                session.add(Experiment(
                    request_id=record.id,
                    affected_shard=int(details["shard_id"]),
                    affected_slice=int(details["affected_slice"]),
                    replayed_slices=int(details["replayed_slices"]),
                    unlearning_time=float(details["unlearning_time"]),
                    full_retraining_time=None,
                    speedup=None
                ))
                session.add(CheckpointVersion(
                    request_id=record.id,
                    version_name=str(details["checkpoint_version"]),
                    original_checkpoint_path=str(CHECKPOINTS_DIR),
                    updated_checkpoint_path=str(
                        UNLEARNING_RUNS_DIR / details["checkpoint_version"]
                    ),
                    created_at=completed_at
                ))
                migrated_samples.add(sample_id)
    finally:
        session.close()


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


def _mark_request_failed(session: Session, request_id: uuid.UUID) -> bool:
    try:
        with session.begin():
            record = session.get(UnlearningRequest, request_id)
            if record is not None and record.status == "pending":
                record.status = "failed"
                record.completed_at = datetime.now(timezone.utc)
        return True
    except SQLAlchemyError:
        session.rollback()
        logger.exception(
            "Could not mark unlearning request %s as failed",
            request_id
        )
        return False


def _request_payload(record: UnlearningRequest):
    return {
        "id": str(record.id),
        "sample_id": record.sample_id,
        "status": record.status,
        "created_at": record.created_at.isoformat(),
        "completed_at": (
            record.completed_at.isoformat()
            if record.completed_at is not None else None
        ),
    }


def _experiment_payload(experiment: Experiment | None):
    if experiment is None:
        return None

    return {
        "id": experiment.id,
        "request_id": str(experiment.request_id),
        "affected_shard": experiment.affected_shard,
        "affected_slice": experiment.affected_slice,
        "replayed_slices": experiment.replayed_slices,
        "unlearning_time": experiment.unlearning_time,
        "full_retraining_time": experiment.full_retraining_time,
        "speedup": experiment.speedup,
    }


def _checkpoint_payload(checkpoint: CheckpointVersion | None):
    if checkpoint is None:
        return None

    return {
        "id": checkpoint.id,
        "request_id": str(checkpoint.request_id),
        "version_name": checkpoint.version_name,
        "original_checkpoint_path": checkpoint.original_checkpoint_path,
        "updated_checkpoint_path": checkpoint.updated_checkpoint_path,
        "created_at": checkpoint.created_at.isoformat(),
    }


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
    try:
        check_database_connection()
    except SQLAlchemyError:
        logger.exception("Database health check failed")
        raise HTTPException(
            status_code=503,
            detail="Database is unavailable"
        )

    return {
        "status": "healthy",
        "service": "ModelVault API",
        "database": "connected"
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
def unlearn(request: UnlearnRequest, session: Session = Depends(get_db)):
    run_dir = None
    request_id = None

    try:
        pending_request = UnlearningRequest(
            sample_id=request.sample_id,
            status="pending"
        )
        with session.begin():
            session.add(pending_request)
        request_id = pending_request.id

        with _exclusive_unlearning_lock():
            with session.begin():
                previously_deleted = session.scalar(
                    select(UnlearningRequest.id).where(
                        UnlearningRequest.sample_id == request.sample_id,
                        UnlearningRequest.status == "success"
                    ).limit(1)
                )

            if previously_deleted is not None:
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

            try:
                with session.begin():
                    request_record = session.get(
                        UnlearningRequest,
                        request_id
                    )
                    if request_record is None:
                        raise RuntimeError(
                            "Pending unlearning request disappeared"
                        )

                    request_record.status = "success"
                    request_record.completed_at = datetime.now(timezone.utc)
                    session.add(Experiment(
                        request_id=request_id,
                        affected_shard=stats["shard_id"],
                        affected_slice=stats["affected_slice"],
                        replayed_slices=stats["replayed_slices"],
                        unlearning_time=stats["unlearning_time"],
                        full_retraining_time=None,
                        speedup=None
                    ))
                    session.add(CheckpointVersion(
                        request_id=request_id,
                        version_name=run_id,
                        original_checkpoint_path=str(CHECKPOINTS_DIR),
                        updated_checkpoint_path=str(run_dir)
                    ))
            except IntegrityError as error:
                session.rollback()
                constraint_name = getattr(
                    getattr(error.orig, "diag", None),
                    "constraint_name",
                    None
                )
                if constraint_name == "uq_unlearning_request_success_sample":
                    raise HTTPException(
                        status_code=409,
                        detail=(
                            f"Sample ID {request.sample_id} has already "
                            "been deleted"
                        )
                    ) from error
                raise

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
    except HTTPException as error:
        if run_dir is not None:
            _remove_run_directory(run_dir)
        if request_id is not None and not _mark_request_failed(
            session,
            request_id
        ):
            raise HTTPException(
                status_code=503,
                detail="Unable to persist the unlearning request status"
            ) from error
        raise
    except SQLAlchemyError:
        session.rollback()
        if run_dir is not None:
            _remove_run_directory(run_dir)
        if request_id is not None:
            _mark_request_failed(session, request_id)
        logger.exception(
            "Database failure while handling sample_id=%s",
            request.sample_id
        )
        raise HTTPException(
            status_code=503,
            detail="Unable to persist the unlearning request"
        )
    except (json.JSONDecodeError, OSError, ValueError):
        if run_dir is not None:
            _remove_run_directory(run_dir)
        if request_id is not None and not _mark_request_failed(
            session,
            request_id
        ):
            raise HTTPException(
                status_code=503,
                detail="Unable to persist the unlearning request status"
            )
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
        if request_id is not None and not _mark_request_failed(
            session,
            request_id
        ):
            raise HTTPException(
                status_code=503,
                detail="Unable to persist the unlearning request status"
            )
        logger.exception(
            "Unexpected unlearning failure for sample_id=%s",
            request.sample_id
        )
        raise HTTPException(
            status_code=500,
            detail="Unable to complete the unlearning request"
        )


@app.get("/api/v1/unlearning/history")
def unlearning_history(session: Session = Depends(get_db)):
    with session.begin():
        records = session.scalars(
            select(UnlearningRequest).order_by(
                UnlearningRequest.created_at.desc()
            )
        ).all()

    return {"requests": [_request_payload(record) for record in records]}


@app.get("/api/v1/unlearning/{request_id}")
def unlearning_request_details(
    request_id: uuid.UUID,
    session: Session = Depends(get_db)
):
    with session.begin():
        record = session.get(UnlearningRequest, request_id)
        if record is None:
            raise HTTPException(
                status_code=404,
                detail="Unlearning request not found"
            )

        experiment = session.scalar(
            select(Experiment).where(Experiment.request_id == request_id)
        )
        checkpoint = session.scalar(
            select(CheckpointVersion).where(
                CheckpointVersion.request_id == request_id
            )
        )

        result = {
            "request": _request_payload(record),
            "experiment": _experiment_payload(experiment),
            "checkpoint_version": _checkpoint_payload(checkpoint),
        }

    return result
