import torch

# Create example mask tensor (B=64)
mask = torch.randint(0, 2, (64,), dtype=torch.bool)
print(f"mask is {mask}")

# Get indices where mask is True
true_indices = torch.nonzero(mask, as_tuple=True)[0].tolist()
K = len(true_indices)
print(f"true_indices is {true_indices}")
print("Total elements:", len(true_indices))  # Will always be 32 or K (if K >= 32)

# Calculate number of samples needed from False indices
num_samples = max(0, 48 - K)

if num_samples > 0:
    # Get indices where mask is False
    false_indices = torch.nonzero(~mask, as_tuple=True)[0]
    
    # Randomly sample without replacement
    perm = torch.randperm(false_indices.size(0))
    sampled_false = false_indices[perm[:num_samples]].tolist()
else:
    sampled_false = []
print(f"sampled_false is {sampled_false}")
print("Total elements:", len(sampled_false))  # Will always be 32 or K (if K >= 32)

# Combine both sets of indices
final_indices = true_indices + sampled_false

print("Final indices list:", final_indices)
print("Total elements:", len(final_indices))  # Will always be 32 or K (if K >= 32)
