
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

    def train(self, shards):

        os.makedirs(self.checkpoint_dir, exist_ok=True)

        start_time = time.time()

        for shard_id, shard in enumerate(shards):

            print(f"\n========== SHARD {shard_id} ==========")

            # Independent model and optimizer for this shard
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

                model = train_slice(
                    model,
                    optimizer,
                    slice_data["images"],
                    slice_data["labels"],
                    epochs=self.epochs
                )

                # Save checkpoint after every slice
                checkpoint_path = os.path.join(
                    shard_dir,
                    f"slice_{slice_id}.pt"
                )

                torch.save({
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "shard_id": shard_id,
                    "slice_id": slice_id,
                    "processed_sample_ids": torch.cat([
                        s["sample_ids"] for s in shard[:slice_id + 1]
                    ]),
                    "config": {
                        "epochs": self.epochs,
                        "learning_rate": self.learning_rate
                    }
                }, checkpoint_path)

                print(f"Saved: {checkpoint_path}")

            self.models.append(model)

        elapsed = time.time() - start_time

        print("\nSISA training completed.")
        print(f"Total training time: {elapsed:.2f} seconds")

        return self.models
