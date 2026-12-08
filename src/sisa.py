
import os
import time

import torch

from src.model import MLP
from src.trainer import train_slice


class SISA:

    def __init__(
        self,
        num_shards=5,
        num_slices=5,
        epochs=2,
        learning_rate=0.001,
        checkpoint_dir="./checkpoints"
    ):

        self.num_shards = num_shards
        self.num_slices = num_slices
        self.epochs = epochs
        self.learning_rate = learning_rate
        self.checkpoint_dir = checkpoint_dir

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.models = []
        self.training_time = 0.0

    def train(self, shards):

        os.makedirs(self.checkpoint_dir, exist_ok=True)

        self.models = []
        self.training_time = 0.0

        start_time = time.perf_counter()

        for shard_id, shard in enumerate(shards):

            print(f"\n========== SHARD {shard_id} ==========")

            # Reproducible initialization for each shard
            torch.manual_seed(1000 + shard_id)

            model = MLP().to(self.device)

            optimizer = torch.optim.Adam(
                model.parameters(),
                lr=self.learning_rate
            )

            shard_dir = os.path.join(
                self.checkpoint_dir,
                f"shard_{shard_id}"
            )

            os.makedirs(shard_dir, exist_ok=True)

            for slice_id, slice_data in enumerate(shard):

                print(
                    f"\nTraining Shard {shard_id}, "
                    f"Slice {slice_id}"
                )

                training_start = time.perf_counter()
                model = train_slice(
                    model,
                    optimizer,
                    slice_data["images"],
                    slice_data["labels"],
                    epochs=self.epochs,
                    seed=5000 + shard_id * 100 + slice_id
                )
                self.training_time += (
                    time.perf_counter() - training_start
                )

                checkpoint_path = os.path.join(
                    shard_dir,
                    f"slice_{slice_id}.pt"
                )

                processed_ids = torch.cat([
                    s["sample_ids"] for s in shard[:slice_id + 1]
                ])

                torch.save({
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "shard_id": shard_id,
                    "slice_id": slice_id,
                    "processed_sample_ids": processed_ids,
                    "config": {
                        "epochs": self.epochs,
                        "learning_rate": self.learning_rate,
                        "batch_size": 128
                    }
                }, checkpoint_path)

                print(f"Saved: {checkpoint_path}")

            self.models.append(model)

        elapsed = time.perf_counter() - start_time

        print(f"\nSISA training completed in {elapsed:.2f}s")

        return self.models
