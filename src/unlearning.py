import hashlib
from collections.abc import Iterable, Mapping
from numbers import Integral
from pathlib import Path
import shutil
import tempfile
import time
from typing import NotRequired, TypedDict

import torch

from src.model import MLP
from src.trainer import train_slice


class BatchUnlearningStats(TypedDict):
    deleted_sample_ids: list[int]
    affected_shards: list[int]
    earliest_affected_slice_by_shard: dict[int, int]
    replayed_slices_by_shard: dict[int, int]
    replayed_slices: int
    distinct_records_replayed: int
    sample_presentations: int
    unlearning_time: float
    replay_training_time: float
    source_checkpoint_sha256: str
    sample_id: NotRequired[int]
    shard_id: NotRequired[int]
    affected_slice: NotRequired[int]


def _normalize_sample_ids(sample_ids: Iterable[int]) -> list[int]:
    if isinstance(sample_ids, (str, bytes)):
        raise TypeError("sample_ids must be an iterable of integer IDs")

    try:
        requested_ids = list(sample_ids)
    except TypeError as error:
        raise TypeError(
            "sample_ids must be an iterable of integer IDs"
        ) from error

    if not requested_ids:
        raise ValueError("At least one sample ID is required")

    normalized_ids: list[int] = []
    for sample_id in requested_ids:
        if isinstance(sample_id, bool) or not isinstance(sample_id, Integral):
            raise TypeError("Sample IDs must be integers")
        if sample_id < 0:
            raise ValueError("Sample IDs must be non-negative")
        normalized_ids.append(int(sample_id))

    if len(set(normalized_ids)) != len(normalized_ids):
        raise ValueError("Sample IDs must be unique")

    return sorted(normalized_ids)


def _partition_locations(shards) -> dict[int, dict[str, int]]:
    if not shards:
        raise ValueError("The training partition contains no shards")

    locations: dict[int, dict[str, int]] = {}
    for shard_id, shard in enumerate(shards):
        if not shard:
            raise ValueError(f"Shard {shard_id} contains no slices")

        for slice_id, slice_data in enumerate(shard):
            try:
                images = slice_data["images"]
                labels = slice_data["labels"]
                sample_ids = slice_data["sample_ids"]
            except (KeyError, TypeError) as error:
                raise ValueError(
                    f"Shard {shard_id}, slice {slice_id} is incomplete"
                ) from error

            if len(images) != len(labels) or len(labels) != len(sample_ids):
                raise ValueError(
                    f"Shard {shard_id}, slice {slice_id} has mismatched "
                    "images, labels, and sample IDs"
                )

            for raw_sample_id in sample_ids.tolist():
                if isinstance(raw_sample_id, bool) or not isinstance(
                    raw_sample_id, Integral
                ):
                    raise ValueError(
                        f"Invalid sample ID in shard {shard_id}, "
                        f"slice {slice_id}"
                    )

                sample_id = int(raw_sample_id)
                if sample_id in locations:
                    raise ValueError(
                        f"Sample ID {sample_id} appears more than once "
                        "in the training partition"
                    )

                locations[sample_id] = {
                    "shard_id": shard_id,
                    "slice_id": slice_id,
                }

    return locations


def _checkpoint_manifest(checkpoint_dir: Path) -> dict[str, str]:
    manifest = {}
    for path in sorted(checkpoint_dir.rglob("*")):
        if not path.is_file():
            continue

        digest = hashlib.sha256()
        with path.open("rb") as checkpoint_file:
            for chunk in iter(lambda: checkpoint_file.read(1024 * 1024), b""):
                digest.update(chunk)

        relative_path = path.relative_to(checkpoint_dir).as_posix()
        manifest[relative_path] = digest.hexdigest()

    return manifest


def _manifest_sha256(manifest: Mapping[str, str]) -> str:
    digest = hashlib.sha256()
    for relative_path, file_digest in sorted(manifest.items()):
        digest.update(relative_path.encode("utf-8"))
        digest.update(b"\0")
        digest.update(file_digest.encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def _paths_overlap(first: Path, second: Path) -> bool:
    return (
        first == second
        or first in second.parents
        or second in first.parents
    )


def unlearn_samples(
    sample_ids: Iterable[int],
    shards,
    metadata: Mapping[int, Mapping[str, int]],
    source_checkpoint_dir: str | Path,
    output_checkpoint_dir: str | Path,
    epochs: int = 2,
    learning_rate: float = 0.001,
) -> tuple[dict[int, MLP], BatchUnlearningStats]:
    """Replay the affected shard suffixes into a new checkpoint directory.

    The source directory is read-only for this operation. The output directory
    must not already exist and is removed if replay fails.
    """
    start_time = time.perf_counter()
    deleted_ids = _normalize_sample_ids(sample_ids)
    locations = _partition_locations(shards)

    for sample_id in deleted_ids:
        if sample_id not in locations:
            raise ValueError(
                f"Sample ID {sample_id} was not found in the training partition"
            )

        metadata_location = metadata.get(sample_id)
        if not isinstance(metadata_location, Mapping):
            raise ValueError(
                f"Partition metadata is missing sample ID {sample_id}"
            )
        if (
            metadata_location.get("shard_id")
            != locations[sample_id]["shard_id"]
            or metadata_location.get("slice_id")
            != locations[sample_id]["slice_id"]
        ):
            raise ValueError(
                f"Partition metadata does not match sample ID {sample_id}"
            )

    source_dir = Path(source_checkpoint_dir).expanduser()
    if not source_dir.is_dir():
        raise FileNotFoundError(
            f"Source checkpoint directory does not exist: {source_dir}"
        )
    source_dir = source_dir.resolve()

    output_dir = Path(output_checkpoint_dir).expanduser().resolve()
    if _paths_overlap(source_dir, output_dir):
        raise ValueError(
            "Source and output checkpoint directories must be separate"
        )
    if output_dir.exists():
        raise FileExistsError(
            f"Output checkpoint directory already exists: {output_dir}"
        )

    for shard_id, shard in enumerate(shards):
        shard_dir = source_dir / f"shard_{shard_id}"
        for slice_id in range(len(shard)):
            checkpoint_path = shard_dir / f"slice_{slice_id}.pt"
            if not checkpoint_path.is_file():
                raise FileNotFoundError(
                    f"Required source checkpoint is missing: {checkpoint_path}"
                )

    source_manifest = _checkpoint_manifest(source_dir)
    source_digest = _manifest_sha256(source_manifest)
    deleted_by_shard: dict[int, set[int]] = {}
    for sample_id in deleted_ids:
        shard_id = locations[sample_id]["shard_id"]
        deleted_by_shard.setdefault(shard_id, set()).add(sample_id)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    updated_models: dict[int, MLP] = {}
    earliest_slices: dict[int, int] = {}
    replayed_slices_by_shard: dict[int, int] = {}
    replayed_record_ids: set[int] = set()
    sample_presentations = 0
    replay_training_time = 0.0
    output_created = False
    completed = False

    try:
        output_dir.mkdir(parents=True, exist_ok=False)
        output_created = True

        for shard_id, shard in enumerate(shards):
            shutil.copytree(
                source_dir / f"shard_{shard_id}",
                output_dir / f"shard_{shard_id}",
            )

        for shard_id in sorted(deleted_by_shard):
            shard = shards[shard_id]
            shard_deleted_ids = deleted_by_shard[shard_id]
            earliest_slice = min(
                locations[sample_id]["slice_id"]
                for sample_id in shard_deleted_ids
            )
            earliest_slices[shard_id] = earliest_slice
            replayed_slices_by_shard[shard_id] = (
                len(shard) - earliest_slice
            )

            if earliest_slice > 0:
                previous_checkpoint_path = (
                    output_dir
                    / f"shard_{shard_id}"
                    / f"slice_{earliest_slice - 1}.pt"
                )
                checkpoint = torch.load(
                    previous_checkpoint_path,
                    map_location=device,
                    weights_only=True,
                )
                if (
                    checkpoint.get("shard_id") != shard_id
                    or checkpoint.get("slice_id") != earliest_slice - 1
                ):
                    raise ValueError(
                        "Checkpoint shard/slice metadata does not match "
                        f"{previous_checkpoint_path}"
                    )

                model = MLP().to(device)
                model.load_state_dict(checkpoint["model_state_dict"])
                optimizer = torch.optim.Adam(
                    model.parameters(),
                    lr=learning_rate,
                )
                optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            else:
                torch.manual_seed(1000 + shard_id)
                model = MLP().to(device)
                optimizer = torch.optim.Adam(
                    model.parameters(),
                    lr=learning_rate,
                )

            deleted_tensor = torch.tensor(
                sorted(shard_deleted_ids),
                dtype=shard[earliest_slice]["sample_ids"].dtype,
                device=shard[earliest_slice]["sample_ids"].device,
            )

            for slice_id in range(earliest_slice, len(shard)):
                slice_data = shard[slice_id]
                ids = slice_data["sample_ids"]
                keep_mask = ~torch.isin(ids, deleted_tensor)
                retained_images = slice_data["images"][keep_mask]
                retained_labels = slice_data["labels"][keep_mask]
                retained_ids = ids[keep_mask]

                training_start = time.perf_counter()
                model = train_slice(
                    model,
                    optimizer,
                    retained_images,
                    retained_labels,
                    epochs=epochs,
                    seed=5000 + shard_id * 100 + slice_id,
                )
                replay_training_time += (
                    time.perf_counter() - training_start
                )

                retained_id_list = [
                    int(sample_id)
                    for sample_id in retained_ids.tolist()
                ]
                replayed_record_ids.update(retained_id_list)
                sample_presentations += len(retained_id_list) * epochs

                processed_ids = [
                    int(sample_id)
                    for previous_slice in shard[:slice_id + 1]
                    for sample_id in previous_slice["sample_ids"].tolist()
                    if int(sample_id) not in shard_deleted_ids
                ]

                checkpoint_path = (
                    output_dir
                    / f"shard_{shard_id}"
                    / f"slice_{slice_id}.pt"
                )
                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "shard_id": shard_id,
                        "slice_id": slice_id,
                        "processed_sample_ids": torch.tensor(
                            processed_ids,
                            dtype=torch.long,
                        ),
                        "config": {
                            "epochs": epochs,
                            "learning_rate": learning_rate,
                            "batch_size": 128,
                        },
                        "deleted_sample_ids": sorted(shard_deleted_ids),
                    },
                    checkpoint_path,
                )

            updated_models[shard_id] = model

        completed = True
    finally:
        try:
            source_unchanged = (
                _checkpoint_manifest(source_dir) == source_manifest
            )
        except OSError as error:
            if output_created and output_dir.exists():
                shutil.rmtree(output_dir)
            raise RuntimeError(
                "Could not verify source checkpoint immutability"
            ) from error

        if not source_unchanged:
            if output_created and output_dir.exists():
                shutil.rmtree(output_dir)
            raise RuntimeError(
                "Source checkpoint directory changed during batch unlearning"
            )

        if output_created and not completed and output_dir.exists():
            shutil.rmtree(output_dir)

    stats: BatchUnlearningStats = {
        "deleted_sample_ids": deleted_ids,
        "affected_shards": sorted(deleted_by_shard),
        "earliest_affected_slice_by_shard": earliest_slices,
        "replayed_slices_by_shard": replayed_slices_by_shard,
        "replayed_slices": sum(replayed_slices_by_shard.values()),
        "distinct_records_replayed": len(replayed_record_ids),
        "sample_presentations": sample_presentations,
        "unlearning_time": time.perf_counter() - start_time,
        "replay_training_time": replay_training_time,
        "source_checkpoint_sha256": source_digest,
    }
    return updated_models, stats


def unlearn_sample(
    sample_id,
    shards,
    metadata,
    checkpoint_dir="./checkpoints",
    epochs=2,
    learning_rate=0.001,
    output_checkpoint_dir=None,
) -> tuple[MLP, BatchUnlearningStats]:
    """Compatibility wrapper for the existing single-sample call sites.

    When output_checkpoint_dir is provided, checkpoint_dir is read-only. When
    omitted, the legacy behavior of updating the supplied checkpoint directory
    is preserved after replay succeeds in a temporary output directory.
    """
    if output_checkpoint_dir is not None:
        updated_models, stats = unlearn_samples(
            [sample_id],
            shards,
            metadata,
            source_checkpoint_dir=checkpoint_dir,
            output_checkpoint_dir=output_checkpoint_dir,
            epochs=epochs,
            learning_rate=learning_rate,
        )
    else:
        source_dir = Path(checkpoint_dir).expanduser().resolve()
        if not source_dir.is_dir():
            raise FileNotFoundError(
                f"Checkpoint directory does not exist: {source_dir}"
            )

        with tempfile.TemporaryDirectory(
            prefix="modelvault-single-unlearn-",
            dir=source_dir.parent,
        ) as temporary_dir:
            temporary_root = Path(temporary_dir)
            source_snapshot = temporary_root / "source"
            output_dir = temporary_root / "updated"
            shutil.copytree(source_dir, source_snapshot)

            updated_models, stats = unlearn_samples(
                [sample_id],
                shards,
                metadata,
                source_checkpoint_dir=source_snapshot,
                output_checkpoint_dir=output_dir,
                epochs=epochs,
                learning_rate=learning_rate,
            )

            shard_id = stats["affected_shards"][0]
            destination_shard = source_dir / f"shard_{shard_id}"
            for checkpoint_path in (
                output_dir / f"shard_{shard_id}"
            ).iterdir():
                if checkpoint_path.is_file():
                    shutil.copy2(
                        checkpoint_path,
                        destination_shard / checkpoint_path.name,
                    )

    shard_id = stats["affected_shards"][0]
    stats.update({
        "sample_id": sample_id,
        "shard_id": shard_id,
        "affected_slice": stats[
            "earliest_affected_slice_by_shard"
        ][shard_id],
        "replayed_slices": stats["replayed_slices_by_shard"][shard_id],
    })
    return updated_models[shard_id], stats
