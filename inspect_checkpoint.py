
import torch

checkpoint_path = "./checkpoints/shard_2/slice_0.pt"

# Load checkpoint onto CPU
checkpoint = torch.load(
    checkpoint_path,
    map_location="cpu",
    weights_only=True
)

print("\n========== CHECKPOINT INSPECTION ==========")

# Display all stored keys
print("\nStored keys:")
for key in checkpoint.keys():
    print("-", key)

# Verify required fields
required_keys = [
    "model_state_dict",
    "optimizer_state_dict",
    "shard_id",
    "slice_id",
    "processed_sample_ids",
    "config"
]

print("\n========== VALIDATION ==========")

for key in required_keys:
    if key in checkpoint:
        print(f"[PASS] {key}")
    else:
        print(f"[FAIL] {key}")

# Display metadata
print("\n========== METADATA ==========")

print("Shard ID:", checkpoint["shard_id"])
print("Slice ID:", checkpoint["slice_id"])

print(
    "Processed samples:",
    len(checkpoint["processed_sample_ids"])
)

print("Configuration:", checkpoint["config"])

# Inspect model parameters
print("\n========== MODEL PARAMETERS ==========")

for name, tensor in checkpoint["model_state_dict"].items():
    print(name, tensor.shape)

print("\nCheckpoint inspection completed.")
