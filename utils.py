import random
import pickle
import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from torch.nn.functional import interpolate, grid_sample
import matplotlib.pyplot as plt


def set_seed(seed=0):
    """ Set the seed for all possible sources of randomness to allow for reproduceability. """
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.enabled = False
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    np.random.seed(seed)
    random.seed(seed)

def interpolate3D(data, shape, mode='bilinear', align_corners=False):
    d_1 = torch.linspace(-1, 1, shape[0])
    d_2 = torch.linspace(-1, 1, shape[1])
    d_3 = torch.linspace(-1, 1, shape[2])
    meshz, meshy, meshx = torch.meshgrid((d_1, d_2, d_3))
    grid = torch.stack((meshx, meshy, meshz), 3)
    grid = grid.unsqueeze(0).to(data.device)

    scaled = grid_sample(data, grid, mode=mode, align_corners=align_corners)
    return scaled


def save_pkl(obj, name, prepath='output/'):
    with open(prepath + name + '.pkl', 'wb') as f:
        pickle.dump(obj, f, pickle.HIGHEST_PROTOCOL)


def load_pkl(name, prepath='output/'):
    with open(prepath + name + '.pkl', 'rb') as f:
        return pickle.load(f)

def calculate_anchor_location(block2repr, tag, aliases_dict):
    tagged_embeddings = []
    for i, block in enumerate(block2repr.keys()):
        clean_block = block.replace("minecraft:", "")
        if tag in aliases_dict[clean_block][1]:
            tagged_embeddings.append(block2repr[block])
    anchor = np.mean(tagged_embeddings, axis=0)
    return anchor

def get_tag(block_name: str, aliases_dict: dict) -> str:
        clean_name = block_name.replace("minecraft:", "")
        # Test original naming variations (underscores vs spaces) to match pickle state
        for variant in [clean_name, clean_name.replace(" ", "_"), clean_name.replace("_", " ")]:
            if variant in aliases_dict:
                val = aliases_dict[variant]
                if isinstance(val, (tuple, list)) and len(val) > 1:
                    return val[1]
        return ""

def gravity_loss(fake_embeddings, target_tag, token_tags, max_steps=25):
    """
    Computes gravity loss by aggregating token probabilities into tag probabilities.

    The loss penalizes voxels that have high probability of target_tag
    but receive low support from the ground anchor via propagation.

    Args:
        fake_embeddings (Tensor): Shape (B, C, H, W, D) token probability distributions.
        target_tag (str): The tag to compute gravity penalty for (e.g., 'tree').
        token_tags (Dict): Maps token (str) to tag (str).
        max_steps (int): Number of diffusion steps for support propagation.
    """
    B, C, H, W, D = fake_embeddings.shape
    device = fake_embeddings.device

    # Validate preconditions
    if target_tag is None or not token_tags:
        return torch.tensor(0.0, device=device, requires_grad=True)

    # Group token indices by tag
    tag_to_indices = {}
    for i, tok in enumerate(token_tags.keys()):
        tag = token_tags[tok]
        if tag not in tag_to_indices:
            tag_to_indices[tag] = []
        tag_to_indices[tag].append(i)

    if 'ground' not in tag_to_indices or target_tag not in tag_to_indices:
        return torch.tensor(0.0, device=device, requires_grad=True)

    # Convert raw generator outputs into token probabilities if needed
    token_probs = F.softmax(fake_embeddings, dim=1)

    # Aggregate token probabilities by tag: sum probabilities of all tokens with the same tag
    p_ground = torch.zeros((B, H, W, D), device=device, dtype=token_probs.dtype)
    for i in tag_to_indices['ground']:
        p_ground = p_ground + token_probs[:, i, :, :, :]

    p_target = torch.zeros((B, H, W, D), device=device, dtype=token_probs.dtype)
    for i in tag_to_indices[target_tag]:
        p_target = p_target + token_probs[:, i, :, :, :]

    # innate_support and conductivity fields
    innate_support = p_ground
    conductivity = p_target
    support = innate_support.clone()

    # 3x3x3 kernel: propagates support from same and lower layers only
    kernel = torch.ones((3, 3, 3), dtype=fake_embeddings.dtype, device=device)
    kernel[2, :, :] = 0.0  # disallow propagation from above (z+1)
    kernel = kernel.unsqueeze(0).unsqueeze(0)  # (1, 1, 3, 3, 3)
    kernel_sum = kernel.sum()
    if kernel_sum > 0:
        kernel = kernel / kernel_sum

    # Iterative diffusion: propagate support upward
    for _ in range(max_steps):
        # Reorder (B, H, W, D) -> (B, 1, D, H, W) for conv3d
        support_reordered = support.permute(0, 3, 1, 2).unsqueeze(1)
        neighbor_sum = F.conv3d(support_reordered, kernel, padding=1)
        neighbor_sum = neighbor_sum.squeeze(1).permute(0, 2, 3, 1)  # back to (B, H, W, D)

        # Update support: voxels gain support from neighbors weighted by conductivity
        support = innate_support + conductivity * neighbor_sum
        support = support.clamp(0.0, 1.0)

    # Penalize target-tag voxels that lack propagated support
    penalty = conductivity * (1.0 - support) ** 2
    loss = penalty.mean()
    return loss
    
