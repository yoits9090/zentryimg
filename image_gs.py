"""
Image-GS style image reconstruction with 2D Gaussians.

This is a self-contained approximation of the official method that keeps the
core behaviors that matter most in practice:
- content-adaptive initialization
- top-k normalized Gaussian splatting
- progressive error-guided Gaussian insertion
- unconstrained Gaussian features optimized with L1 + SSIM

It is designed to run on Apple Silicon (MPS), CUDA, or CPU without the custom
CUDA rasterizer from the original project.
"""

import argparse
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image


def pick_device():
    if torch.backends.mps.is_available():
        return torch.device("mps"), "Apple MPS (Metal)"
    if torch.cuda.is_available():
        return torch.device("cuda"), "CUDA GPU"
    return torch.device("cpu"), "CPU"


def inverse_softplus(value):
    value = torch.as_tensor(value, dtype=torch.float32)
    return torch.log(torch.expm1(value))


def gaussian_kernel(window_size=11, sigma=1.5, channels=3, device=None, dtype=torch.float32):
    coords = torch.arange(window_size, dtype=dtype, device=device) - window_size // 2
    g = torch.exp(-(coords**2) / (2 * sigma**2))
    g = g / g.sum()
    kernel_2d = torch.outer(g, g)
    kernel_2d = kernel_2d.view(1, 1, window_size, window_size)
    return kernel_2d.expand(channels, 1, window_size, window_size).contiguous()


def sobel_kernels(channels, device=None, dtype=torch.float32):
    kernel_x = torch.tensor(
        [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
        device=device,
        dtype=dtype,
    )
    kernel_y = torch.tensor(
        [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]],
        device=device,
        dtype=dtype,
    )
    kernel_x = kernel_x.view(1, 1, 3, 3).expand(channels, 1, 3, 3).contiguous()
    kernel_y = kernel_y.view(1, 1, 3, 3).expand(channels, 1, 3, 3).contiguous()
    return kernel_x, kernel_y


def compute_image_gradients(image):
    channels = image.shape[0]
    kernel_x, kernel_y = sobel_kernels(channels, device=image.device, dtype=image.dtype)
    batch = image.unsqueeze(0)
    grad_x = F.conv2d(batch, kernel_x, padding=1, groups=channels)
    grad_y = F.conv2d(batch, kernel_y, padding=1, groups=channels)
    return grad_x[0], grad_y[0]


def compute_edge_map(image_tensor):
    grad_x, grad_y = compute_image_gradients(image_tensor)
    magnitude = torch.sqrt(grad_x.pow(2) + grad_y.pow(2) + 1e-8).mean(dim=0)
    magnitude = magnitude / magnitude.max().clamp_min(1e-8)
    return magnitude


def compute_ssim(pred, target, window_size=11, sigma=1.5):
    channels = pred.shape[0]
    device = pred.device
    dtype = pred.dtype
    kernel = gaussian_kernel(window_size, sigma, channels, device=device, dtype=dtype)
    pred_b = pred.unsqueeze(0)
    target_b = target.unsqueeze(0)
    padding = window_size // 2

    mu_pred = F.conv2d(pred_b, kernel, padding=padding, groups=channels)
    mu_target = F.conv2d(target_b, kernel, padding=padding, groups=channels)

    mu_pred_sq = mu_pred.pow(2)
    mu_target_sq = mu_target.pow(2)
    mu_pred_target = mu_pred * mu_target

    sigma_pred = F.conv2d(pred_b * pred_b, kernel, padding=padding, groups=channels) - mu_pred_sq
    sigma_target = F.conv2d(target_b * target_b, kernel, padding=padding, groups=channels) - mu_target_sq
    sigma_pred_target = F.conv2d(pred_b * target_b, kernel, padding=padding, groups=channels) - mu_pred_target

    c1 = 0.01**2
    c2 = 0.03**2
    ssim_map = ((2 * mu_pred_target + c1) * (2 * sigma_pred_target + c2)) / (
        (mu_pred_sq + mu_target_sq + c1) * (sigma_pred + sigma_target + c2) + 1e-8
    )
    return ssim_map.mean()


def compute_psnr(pred, target):
    mse = F.mse_loss(pred, target).item()
    if mse <= 1e-12:
        return float("inf")
    return -10.0 * math.log10(mse)


def multiscale_l1_loss(pred, target, levels=3):
    loss = 0.0
    curr_pred = pred.unsqueeze(0)
    curr_target = target.unsqueeze(0)
    for level in range(levels):
        weight = 1.0 / (2**level)
        loss = loss + weight * F.l1_loss(curr_pred, curr_target)
        if min(curr_pred.shape[-2:]) <= 32:
            break
        curr_pred = F.avg_pool2d(curr_pred, kernel_size=2, stride=2)
        curr_target = F.avg_pool2d(curr_target, kernel_size=2, stride=2)
    return loss


def gradient_loss(pred, target):
    pred_gx, pred_gy = compute_image_gradients(pred)
    target_gx, target_gy = compute_image_gradients(target)
    return F.l1_loss(pred_gx, target_gx) + F.l1_loss(pred_gy, target_gy)


def image_to_tensor(image):
    return torch.from_numpy(np.asarray(image, dtype=np.float32) / 255.0).permute(2, 0, 1).contiguous()


def tensor_to_image(tensor):
    data = tensor.detach().cpu().clamp(0, 1)
    data = (data * 255.0).round().byte().permute(1, 2, 0).numpy()
    return Image.fromarray(data)


def save_image(tensor, path, quality=95):
    image = tensor_to_image(tensor)
    ext = os.path.splitext(path)[1].lower()
    save_kwargs = {}
    if ext in {".jpg", ".jpeg"}:
        save_kwargs = {"quality": quality, "subsampling": 0, "optimize": True}
    elif ext == ".webp":
        save_kwargs = {"quality": quality, "method": 6}
    image.save(path, **save_kwargs)


def save_comparison(original, rendered, path, quality=95):
    orig_np = np.asarray(tensor_to_image(original))
    rend_np = np.asarray(tensor_to_image(rendered))
    h, w = orig_np.shape[:2]
    gap = 10
    comparison = np.full((h, w * 2 + gap, 3), 255, dtype=np.uint8)
    comparison[:, :w] = orig_np
    comparison[:, w + gap:] = rend_np
    image = Image.fromarray(comparison)
    ext = os.path.splitext(path)[1].lower()
    save_kwargs = {}
    if ext in {".jpg", ".jpeg"}:
        save_kwargs = {"quality": quality, "subsampling": 0, "optimize": True}
    elif ext == ".webp":
        save_kwargs = {"quality": quality, "method": 6}
    image.save(path, **save_kwargs)


def load_training_image(image_path, max_dim=None):
    image = Image.open(image_path).convert("RGB")
    orig_w, orig_h = image.size
    train_image = image

    if max_dim is not None and max_dim > 0 and max(orig_w, orig_h) > max_dim:
        scale = max_dim / max(orig_w, orig_h)
        new_w = max(1, int(round(orig_w * scale)))
        new_h = max(1, int(round(orig_h * scale)))
        train_image = image.resize((new_w, new_h), Image.LANCZOS)

    train_tensor = image_to_tensor(train_image)
    full_tensor = image_to_tensor(image)
    return image, full_tensor, train_image, train_tensor


def compute_sampling_prob(weight_map):
    weight_map = weight_map.detach().cpu().to(dtype=torch.float32)
    weight_map = weight_map / weight_map.max().clamp_min(1e-8)
    weights = weight_map.numpy().astype(np.float32)
    weights = weights + 1e-4
    weights = weights.reshape(-1)
    weights = weights / weights.sum()
    return weights


def compute_gradient_prob(image_tensor):
    return compute_sampling_prob(compute_edge_map(image_tensor))


def build_position_grid(height, width):
    ys = (torch.arange(height, dtype=torch.float32) + 0.5) / height
    xs = (torch.arange(width, dtype=torch.float32) + 0.5) / width
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
    return torch.stack([grid_x.reshape(-1), grid_y.reshape(-1)], dim=-1)


def sample_image_at_positions(image_tensor, positions):
    channels, height, width = image_tensor.shape
    grid = positions.view(1, 1, -1, 2) * 2.0 - 1.0
    sampled = F.grid_sample(
        image_tensor.unsqueeze(0),
        grid,
        mode="bilinear",
        padding_mode="border",
        align_corners=False,
    )
    return sampled[0, :, 0, :].permute(1, 0).contiguous()


def sample_scalar_at_positions(image_tensor, positions):
    sampled = sample_image_at_positions(image_tensor.unsqueeze(0), positions)
    return sampled[:, 0]


def pack_uints(values, bits):
    values = np.asarray(values, dtype=np.uint32).reshape(-1)
    out = bytearray()
    buffer = 0
    filled = 0
    mask = (1 << bits) - 1
    for value in values:
        buffer |= (int(value) & mask) << filled
        filled += bits
        while filled >= 8:
            out.append(buffer & 0xFF)
            buffer >>= 8
            filled -= 8
    if filled > 0:
        out.append(buffer & 0xFF)
    return np.frombuffer(bytes(out), dtype=np.uint8)


def unpack_uints(packed, bits, count):
    packed = np.asarray(packed, dtype=np.uint8).reshape(-1)
    out = np.empty(count, dtype=np.uint32)
    buffer = 0
    filled = 0
    index = 0
    mask = (1 << bits) - 1
    for byte in packed:
        buffer |= int(byte) << filled
        filled += 8
        while filled >= bits and index < count:
            out[index] = buffer & mask
            buffer >>= bits
            filled -= bits
            index += 1
    if index != count:
        raise ValueError("Packed Gaussian data is truncated")
    return out


def quantize_array(array, bits, min_val=None, max_val=None):
    array = np.asarray(array, dtype=np.float32)
    min_val = np.asarray(min_val if min_val is not None else array.min(axis=0), dtype=np.float32)
    max_val = np.asarray(max_val if max_val is not None else array.max(axis=0), dtype=np.float32)
    scale = np.maximum(max_val - min_val, 1e-8)
    levels = float((1 << bits) - 1)
    quantized = np.clip(np.round((array - min_val) / scale * levels), 0, levels).astype(np.uint32)
    return quantized, min_val, max_val


def dequantize_array(values, bits, min_val, max_val, shape):
    values = values.reshape(shape).astype(np.float32)
    min_val = np.asarray(min_val, dtype=np.float32)
    max_val = np.asarray(max_val, dtype=np.float32)
    scale = np.maximum(max_val - min_val, 1e-8)
    levels = float((1 << bits) - 1)
    return values / levels * scale + min_val


class GaussianImage(nn.Module):
    def __init__(
        self,
        total_num_gaussians,
        image_tensor,
        importance_map=None,
        init_scale=4.0,
        init_mode="gradient",
        init_random_ratio=0.3,
        initial_ratio=0.75,
        progressive=True,
        topk=10,
        use_topk_norm=True,
        inverse_scale=True,
    ):
        super().__init__()
        self.total_num_gaussians = int(total_num_gaussians)
        self.init_scale = float(init_scale)
        self.init_mode = init_mode
        self.init_random_ratio = float(init_random_ratio)
        self.progressive = bool(progressive)
        self.topk = int(topk)
        self.use_topk_norm = bool(use_topk_norm)
        self.inverse_scale = bool(inverse_scale)
        self.min_scale_px = 0.25
        self._grid_cache = {}

        _, self.H, self.W = image_tensor.shape
        self.image_tensor = image_tensor.detach().cpu()
        if importance_map is None:
            importance_map = compute_edge_map(self.image_tensor)
        self.edge_map = importance_map.detach().cpu().to(dtype=torch.float32)
        self.edge_map = self.edge_map / self.edge_map.max().clamp_min(1e-8)
        self.pixel_positions = build_position_grid(self.H, self.W)
        self.grad_prob = compute_sampling_prob(self.edge_map)

        initial_num = self.total_num_gaussians
        if self.progressive:
            initial_num = max(16, math.ceil(initial_ratio * self.total_num_gaussians))
        initial_num = min(initial_num, self.total_num_gaussians)

        positions = self._sample_positions(initial_num)
        features = sample_image_at_positions(self.image_tensor, positions)
        scale_raw = self._init_scale_raw(initial_num, positions=positions)
        rotations = torch.zeros(initial_num, dtype=torch.float32)
        background = self.image_tensor.mean(dim=(1, 2))

        self.positions = nn.Parameter(positions)
        self.scale_raw = nn.Parameter(scale_raw)
        self.rotations = nn.Parameter(rotations)
        self.features = nn.Parameter(features)
        self.background = nn.Parameter(background)

    @property
    def num_gaussians(self):
        return int(self.positions.shape[0])

    def _init_scale_raw(self, count, positions=None):
        if positions is None:
            scale = torch.full((count, 2), self.init_scale, dtype=torch.float32)
        else:
            detail = sample_scalar_at_positions(self.edge_map, positions.cpu()).unsqueeze(-1)
            scale = self.init_scale * (1.0 - 0.80 * detail)
            scale = torch.clamp(scale, min=self.min_scale_px, max=self.init_scale)
            scale = scale.repeat(1, 2)
        if self.inverse_scale:
            start = inverse_softplus(1.0 / scale)
        else:
            start = inverse_softplus(scale)
        return start

    def _sample_positions(self, count, prob=None):
        if prob is None:
            prob = None if self.init_mode == "random" else self.grad_prob
        num_pixels = self.H * self.W
        num_random = min(count, round(self.init_random_ratio * count))
        num_guided = count - num_random
        replace = count > num_pixels

        picked = []
        if num_random > 0:
            picked.append(np.random.choice(num_pixels, size=num_random, replace=replace))
        if num_guided > 0:
            picked.append(np.random.choice(num_pixels, size=num_guided, replace=replace, p=prob))
        selected = np.concatenate(picked, axis=0) if picked else np.empty((0,), dtype=np.int64)
        np.random.shuffle(selected)
        return self.pixel_positions[selected].clone()

    def actual_scales(self, upsample_ratio=1.0):
        scale = F.softplus(self.scale_raw) + 1e-4
        if self.inverse_scale:
            scale = 1.0 / scale
        scale = torch.clamp(scale, min=self.min_scale_px)
        return scale * upsample_ratio

    def _grid(self, height, width, device, dtype):
        key = (height, width, device.type, device.index, str(dtype))
        cached = self._grid_cache.get(key)
        if cached is not None:
            return cached
        ys = (torch.arange(height, device=device, dtype=dtype) + 0.5) / height
        xs = (torch.arange(width, device=device, dtype=dtype) + 0.5) / width
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
        self._grid_cache[key] = (grid_x, grid_y)
        return grid_x, grid_y

    def _chunk_size(self, height, width):
        target_elements = 12_000_000
        chunk = max(8, int(target_elements / max(height * width, 1)))
        return min(self.num_gaussians, chunk)

    def render(self, height=None, width=None):
        height = self.H if height is None else int(height)
        width = self.W if width is None else int(width)
        device = self.positions.device
        dtype = self.positions.dtype
        grid_x, grid_y = self._grid(height, width, device, dtype)

        positions = self.positions
        scale_ratio = torch.tensor(
            [float(width) / float(self.W), float(height) / float(self.H)],
            device=device,
            dtype=dtype,
        )
        scales = self.actual_scales() * scale_ratio.view(1, 2)
        scales_x = (scales[:, 0] / width).view(-1, 1, 1)
        scales_y = (scales[:, 1] / height).view(-1, 1, 1)
        rotations = self.rotations
        features = self.features
        background = self.background.view(3, 1, 1)

        if self.use_topk_norm:
            topk = max(1, min(self.topk, self.num_gaussians))
            top_weights = torch.zeros(topk, height, width, device=device, dtype=dtype)
            top_features = torch.zeros(topk, 3, height, width, device=device, dtype=dtype)
        else:
            weighted_sum = torch.zeros(3, height, width, device=device, dtype=dtype)
            weight_sum = torch.zeros(1, height, width, device=device, dtype=dtype)

        chunk_size = self._chunk_size(height, width)
        for start in range(0, self.num_gaussians, chunk_size):
            end = min(start + chunk_size, self.num_gaussians)
            pos = positions[start:end]
            sx = scales_x[start:end].clamp_min(1e-6)
            sy = scales_y[start:end].clamp_min(1e-6)
            rot = rotations[start:end]
            feat = features[start:end]
            count = end - start

            dx = grid_x.unsqueeze(0) - pos[:, 0].view(count, 1, 1)
            dy = grid_y.unsqueeze(0) - pos[:, 1].view(count, 1, 1)

            cos_r = torch.cos(rot).view(count, 1, 1)
            sin_r = torch.sin(rot).view(count, 1, 1)
            rx = cos_r * dx + sin_r * dy
            ry = -sin_r * dx + cos_r * dy

            weights = torch.exp(-0.5 * ((rx / sx) ** 2 + (ry / sy) ** 2))

            if self.use_topk_norm:
                local_k = min(topk, count)
                local_weights, local_idx = torch.topk(weights, k=local_k, dim=0)
                local_features = feat[local_idx].permute(0, 3, 1, 2)

                merged_weights = torch.cat([top_weights, local_weights], dim=0)
                merged_features = torch.cat([top_features, local_features], dim=0)
                merged_idx = torch.topk(merged_weights, k=topk, dim=0).indices

                top_weights = torch.gather(merged_weights, 0, merged_idx)
                top_features = torch.gather(
                    merged_features,
                    0,
                    merged_idx.unsqueeze(1).expand(-1, 3, -1, -1),
                )
            else:
                weight_sum = weight_sum + weights.sum(dim=0, keepdim=True)
                weighted_sum = weighted_sum + (weights.unsqueeze(1) * feat.view(count, 3, 1, 1)).sum(dim=0)

        if self.use_topk_norm:
            weight_sum = top_weights.sum(dim=0, keepdim=True)
            weighted_sum = (top_features * top_weights.unsqueeze(1)).sum(dim=0)

        mean = weighted_sum / weight_sum.clamp_min(1e-8)
        coverage = 1.0 - torch.exp(-weight_sum)
        image = mean * coverage + background * (1.0 - coverage)
        return image

    def add_gaussians(self, target, add_num):
        add_num = min(add_num, self.total_num_gaussians - self.num_gaussians)
        if add_num <= 0:
            return 0

        with torch.no_grad():
            rendered = self.render().clamp(0, 1)
            residual = target - rendered
            error_map = torch.abs(residual).mean(dim=0)
            edge_error = torch.abs(compute_edge_map(target) - compute_edge_map(rendered))
            detail_prior = self.edge_map.to(error_map.device, dtype=error_map.dtype)
            error_map = error_map + 0.5 * edge_error + 0.2 * detail_prior

            smooth_kernel = max(3, int(round(math.sqrt(self.H * self.W) / 128)))
            if smooth_kernel % 2 == 0:
                smooth_kernel += 1
            error_map = F.avg_pool2d(
                error_map.unsqueeze(0).unsqueeze(0),
                kernel_size=smooth_kernel,
                stride=1,
                padding=smooth_kernel // 2,
            )[0, 0]
            error_prob = error_map.reshape(-1).pow(2)
            error_prob = error_prob / error_prob.sum().clamp_min(1e-8)

            selected = np.random.choice(self.H * self.W, size=add_num, replace=False, p=error_prob.cpu().numpy())
            new_positions = self.pixel_positions[selected].to(self.positions.device)
            sampled_target = sample_image_at_positions(self.image_tensor, new_positions.cpu()).to(self.features.device)
            sampled_render = sample_image_at_positions(rendered.detach().cpu(), new_positions.cpu()).to(self.features.device)
            sampled_residual = sampled_target - sampled_render
            new_features = sampled_target + 0.75 * sampled_residual
            new_scale_raw = self._init_scale_raw(add_num, positions=new_positions.cpu()).to(self.scale_raw.device)
            new_rotations = torch.zeros(add_num, dtype=self.rotations.dtype, device=self.rotations.device)

            self.positions = nn.Parameter(torch.cat([self.positions.detach(), new_positions], dim=0))
            self.scale_raw = nn.Parameter(torch.cat([self.scale_raw.detach(), new_scale_raw], dim=0))
            self.rotations = nn.Parameter(torch.cat([self.rotations.detach(), new_rotations], dim=0))
            self.features = nn.Parameter(torch.cat([self.features.detach(), new_features], dim=0))

        return add_num

    def get_file_size_estimate(self, quant_bits=12):
        params_per_gaussian = 2 + 2 + 1 + 3
        bits = self.total_num_gaussians * params_per_gaussian * quant_bits + 3 * quant_bits
        return math.ceil(bits / 8)


def build_optimizer(model, lr):
    return torch.optim.Adam(
        [
            {"params": [model.positions], "lr": lr * 0.10},
            {"params": [model.scale_raw], "lr": lr * 0.40},
            {"params": [model.rotations], "lr": lr * 0.20},
            {"params": [model.features], "lr": lr},
            {"params": [model.background], "lr": lr * 0.50},
        ]
    )


def evaluate(model, target, height=None, width=None):
    with torch.no_grad():
        rendered = model.render(height=height, width=width).clamp(0, 1)
        psnr = compute_psnr(rendered, target)
        ssim = compute_ssim(rendered, target).item()
    return rendered, psnr, ssim


def _save_quantized_blob(payload, name, array, bits, min_val=None, max_val=None):
    quantized, qmin, qmax = quantize_array(array, bits, min_val=min_val, max_val=max_val)
    payload[f"{name}_packed"] = pack_uints(quantized, bits)
    payload[f"{name}_shape"] = np.array(array.shape, dtype=np.int32)
    payload[f"{name}_min"] = qmin.astype(np.float32)
    payload[f"{name}_max"] = qmax.astype(np.float32)


def _load_quantized_blob(data, name, bits):
    shape = tuple(int(v) for v in data[f"{name}_shape"])
    count = int(np.prod(shape))
    packed = data[f"{name}_packed"]
    min_val = data[f"{name}_min"]
    max_val = data[f"{name}_max"]
    quantized = unpack_uints(packed, bits, count)
    return dequantize_array(quantized, bits, min_val, max_val, shape)


def save_gaussians(model, path, quant_bits=12):
    positions = model.positions.detach().cpu().numpy()
    scales = model.actual_scales().detach().cpu().numpy()
    rotations = model.rotations.detach().cpu().numpy().reshape(-1, 1)
    features = model.features.detach().cpu().numpy()
    background = model.background.detach().cpu().numpy()

    payload = {
        "format_version": np.array([2], dtype=np.int32),
        "quant_bits": np.array([quant_bits], dtype=np.int32),
        "height": np.array([model.H], dtype=np.int32),
        "width": np.array([model.W], dtype=np.int32),
        "topk": np.array([model.topk], dtype=np.int32),
        "use_topk_norm": np.array([1 if model.use_topk_norm else 0], dtype=np.int32),
        "inverse_scale": np.array([1 if model.inverse_scale else 0], dtype=np.int32),
    }

    _save_quantized_blob(payload, "positions", positions, quant_bits, min_val=np.zeros(2, dtype=np.float32), max_val=np.ones(2, dtype=np.float32))
    _save_quantized_blob(payload, "scales", scales, quant_bits)
    _save_quantized_blob(payload, "rotations", rotations, quant_bits, min_val=np.array([-math.pi], dtype=np.float32), max_val=np.array([math.pi], dtype=np.float32))
    _save_quantized_blob(payload, "features", features, quant_bits)
    _save_quantized_blob(payload, "background", background, quant_bits, min_val=np.zeros(3, dtype=np.float32), max_val=np.ones(3, dtype=np.float32))
    np.savez_compressed(path, **payload)


def load_and_render(npz_path, height=None, width=None, device=None):
    data = np.load(npz_path)
    device = torch.device("cpu") if device is None else torch.device(device)
    height_train = int(data["height"][0])
    width_train = int(data["width"][0])

    if "format_version" in data and int(data["format_version"][0]) >= 2:
        quant_bits = int(data["quant_bits"][0])
        positions = _load_quantized_blob(data, "positions", quant_bits)
        scales = _load_quantized_blob(data, "scales", quant_bits)
        rotations = _load_quantized_blob(data, "rotations", quant_bits).reshape(-1)
        features = _load_quantized_blob(data, "features", quant_bits)
        background = _load_quantized_blob(data, "background", quant_bits)
    else:
        positions = data["positions"].astype(np.float32)
        scales = data["scales"].astype(np.float32)
        rotations = data["rotations"].astype(np.float32)
        features = data["features"].astype(np.float32)
        background = data["background"].astype(np.float32) if "background" in data else np.zeros(3, dtype=np.float32)

    dummy = torch.zeros(3, height_train, width_train)
    model = GaussianImage(
        total_num_gaussians=len(features),
        image_tensor=dummy,
        progressive=False,
        topk=int(data["topk"][0]) if "topk" in data else 10,
        use_topk_norm=bool(int(data["use_topk_norm"][0])) if "use_topk_norm" in data else True,
        inverse_scale=bool(int(data["inverse_scale"][0])) if "inverse_scale" in data else True,
    )

    model.positions = nn.Parameter(torch.from_numpy(positions.astype(np.float32)))
    actual_scales = torch.from_numpy(scales.astype(np.float32))
    if model.inverse_scale:
        model.scale_raw = nn.Parameter(inverse_softplus(1.0 / actual_scales))
    else:
        model.scale_raw = nn.Parameter(inverse_softplus(actual_scales))
    model.rotations = nn.Parameter(torch.from_numpy(rotations.astype(np.float32)))
    model.features = nn.Parameter(torch.from_numpy(features.astype(np.float32)))
    model.background = nn.Parameter(torch.from_numpy(background.astype(np.float32)))
    model = model.to(device)

    with torch.no_grad():
        rendered = model.render(height=height, width=width).clamp(0, 1)
    return rendered


def train(
    image_path,
    num_gaussians=5000,
    iterations=2000,
    lr=0.01,
    output_dir="output",
    save_every=500,
    max_dim=512,
    topk=10,
    init_scale=4.0,
    init_mode="gradient",
    init_random_ratio=0.3,
    disable_topk_norm=False,
    disable_inverse_scale=False,
    disable_prog_optim=False,
    initial_ratio=0.75,
    add_steps=400,
    add_times=4,
    post_steps=1000,
    eval_every=100,
    l1_weight=1.0,
    l2_weight=0.0,
    ssim_weight=0.1,
    edge_weight=0.15,
    multiscale_weight=0.25,
    quant_bits=12,
    preview_format="webp",
    preview_quality=92,
):
    os.makedirs(output_dir, exist_ok=True)

    device, device_name = pick_device()
    print(f"Using {device_name}")

    orig_image, full_tensor, train_image, train_tensor = load_training_image(image_path, max_dim=max_dim)
    _, train_h, train_w = train_tensor.shape
    _, full_h, full_w = full_tensor.shape
    full_edge_map = compute_edge_map(full_tensor)
    detail_prior = F.adaptive_max_pool2d(
        full_edge_map.unsqueeze(0).unsqueeze(0),
        output_size=(train_h, train_w),
    )[0, 0]
    detail_prior = torch.maximum(detail_prior, compute_edge_map(train_tensor))
    detail_prior = detail_prior / detail_prior.max().clamp_min(1e-8)

    print(f"Original image: {full_w}x{full_h}")
    if (train_w, train_h) != (full_w, full_h):
        print(f"Training resolution: {train_w}x{train_h} (rendering will scale back to source size)")

    if not disable_prog_optim:
        min_steps = add_steps * add_times + post_steps
        if iterations < min_steps:
            print(f"Iterations {iterations} too small for progressive optimization, bumping to {min_steps}")
            iterations = min_steps

    model = GaussianImage(
        total_num_gaussians=num_gaussians,
        image_tensor=train_tensor,
        importance_map=detail_prior,
        init_scale=init_scale,
        init_mode=init_mode,
        init_random_ratio=init_random_ratio,
        initial_ratio=initial_ratio,
        progressive=not disable_prog_optim,
        topk=topk,
        use_topk_norm=not disable_topk_norm,
        inverse_scale=not disable_inverse_scale,
    ).to(device)

    train_target = train_tensor.to(device)
    optimizer = build_optimizer(model, lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=iterations, eta_min=lr * 0.05)

    orig_file_size = os.path.getsize(image_path)
    est_gs_size = model.get_file_size_estimate(quant_bits=quant_bits)
    print(f"\nOriginal file: {orig_file_size:,} bytes")
    print(f"Estimated Gaussian representation ({quant_bits}-bit): {est_gs_size:,} bytes")
    print(f"Training {model.num_gaussians}/{num_gaussians} Gaussians for {iterations} steps\n")

    additions_done = 0
    best_psnr = -float("inf")
    best_state = None
    start_time = time.time()

    for step in range(1, iterations + 1):
        optimizer.zero_grad(set_to_none=True)
        rendered = model.render()

        loss = 0.0
        if l1_weight > 0:
            loss = loss + l1_weight * F.l1_loss(rendered, train_target)
        if l2_weight > 0:
            loss = loss + l2_weight * F.mse_loss(rendered, train_target)
        if ssim_weight > 0:
            loss = loss + ssim_weight * (1.0 - compute_ssim(rendered.clamp(0, 1), train_target))
        if edge_weight > 0:
            loss = loss + edge_weight * gradient_loss(rendered, train_target)
        if multiscale_weight > 0:
            loss = loss + multiscale_weight * multiscale_l1_loss(rendered, train_target)

        loss.backward()
        optimizer.step()
        scheduler.step()

        if step == 1 or step % eval_every == 0:
            with torch.no_grad():
                eval_render = rendered.clamp(0, 1)
                psnr = compute_psnr(eval_render, train_target)
                ssim = compute_ssim(eval_render, train_target).item()
            elapsed = time.time() - start_time
            print(
                f"step {step:5d}/{iterations} | loss {loss.item():.6f} | "
                f"PSNR {psnr:.2f} dB | SSIM {ssim:.4f} | "
                f"gaussians {model.num_gaussians}/{num_gaussians} | {elapsed:.1f}s"
            )
            if psnr > best_psnr:
                best_psnr = psnr
                best_state = {
                    "positions": model.positions.detach().clone(),
                    "scale_raw": model.scale_raw.detach().clone(),
                    "rotations": model.rotations.detach().clone(),
                    "features": model.features.detach().clone(),
                    "background": model.background.detach().clone(),
                }

        if step % save_every == 0 or step == iterations:
            with torch.no_grad():
                preview = model.render().clamp(0, 1)
            save_image(preview, os.path.join(output_dir, f"step_{step:05d}.{preview_format}"), quality=preview_quality)

        if (
            not disable_prog_optim
            and additions_done < add_times
            and step % add_steps == 0
            and model.num_gaussians < num_gaussians
        ):
            remaining_rounds = max(1, add_times - additions_done)
            add_num = math.ceil((num_gaussians - model.num_gaussians) / remaining_rounds)
            added = model.add_gaussians(train_target, add_num)
            if added > 0:
                additions_done += 1
                optimizer = build_optimizer(model, lr)
                scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                    optimizer,
                    T_max=max(iterations - step, 1),
                    eta_min=lr * 0.05,
                )
                print(f"  added {added} Gaussians -> {model.num_gaussians}/{num_gaussians}")

    if best_state is not None:
        with torch.no_grad():
            model.positions.copy_(best_state["positions"])
            model.scale_raw.copy_(best_state["scale_raw"])
            model.rotations.copy_(best_state["rotations"])
            model.features.copy_(best_state["features"])
            model.background.copy_(best_state["background"])

    final_preview_name = f"final.{preview_format}"
    comparison_name = f"comparison.{preview_format}"
    with torch.no_grad():
        final_train = model.render().clamp(0, 1)
    save_image(final_train, os.path.join(output_dir, final_preview_name), quality=preview_quality)
    save_comparison(train_target, final_train, os.path.join(output_dir, comparison_name), quality=preview_quality)
    save_gaussians(model, os.path.join(output_dir, "gaussians.npz"), quant_bits=quant_bits)

    final_psnr = compute_psnr(final_train, train_target)
    final_ssim = compute_ssim(final_train, train_target).item()
    preview_file_size = os.path.getsize(os.path.join(output_dir, final_preview_name))
    gs_file_size = os.path.getsize(os.path.join(output_dir, "gaussians.npz"))

    print(f"\n{'=' * 56}")
    print("RESULTS")
    print(f"{'=' * 56}")
    print(f"Training time:     {time.time() - start_time:.1f}s")
    print(f"Final PSNR:        {final_psnr:.2f} dB")
    print(f"Final SSIM:        {final_ssim:.4f}")
    print(f"Original file:     {orig_file_size:,} bytes")
    print(f"Gaussian file:     {gs_file_size:,} bytes")
    print(f"Preview {preview_format.upper()}:   {preview_file_size:,} bytes")
    print(f"Compression ratio: {orig_file_size / max(gs_file_size, 1):.2f}x")

    if (train_w, train_h) != (full_w, full_h):
        full_target = full_tensor.to(device)
        with torch.no_grad():
            full_render = model.render(height=full_h, width=full_w).clamp(0, 1)
        save_image(full_render, os.path.join(output_dir, f"final_fullres.{preview_format}"), quality=preview_quality)
        save_comparison(
            full_target,
            full_render,
            os.path.join(output_dir, f"comparison_fullres.{preview_format}"),
            quality=preview_quality,
        )
        full_psnr = compute_psnr(full_render, full_target)
        full_ssim = compute_ssim(full_render, full_target).item()
        print(f"Full-res PSNR:     {full_psnr:.2f} dB")
        print(f"Full-res SSIM:     {full_ssim:.4f}")

    print(f"\nOutput saved to: {output_dir}/")


def parse_args():
    parser = argparse.ArgumentParser(description="Image-GS style image representation with 2D Gaussians")
    parser.add_argument("--input", type=str, required=True, help="Path to input image")
    parser.add_argument("--num_gaussians", type=int, default=5000, help="Number of Gaussians")
    parser.add_argument("--iterations", type=int, default=2000, help="Optimization steps")
    parser.add_argument("--lr", type=float, default=0.01, help="Base learning rate")
    parser.add_argument("--output_dir", type=str, default="output", help="Output directory")
    parser.add_argument("--save_every", type=int, default=500, help="Save interval for preview renders")
    parser.add_argument("--eval_every", type=int, default=100, help="Metric logging interval")
    parser.add_argument("--max_dim", type=int, default=512, help="Training max image dimension, 0 disables resizing")

    parser.add_argument("--topk", type=int, default=10, help="Top-k Gaussians kept per pixel")
    parser.add_argument("--init_scale", type=float, default=4.0, help="Initial Gaussian scale in pixels")
    parser.add_argument("--init_mode", type=str, default="gradient", choices=["gradient", "random"], help="Position init mode")
    parser.add_argument("--init_random_ratio", type=float, default=0.3, help="Random placement ratio during initialization")
    parser.add_argument("--disable_topk_norm", action="store_true", help="Disable top-k normalized splatting")
    parser.add_argument("--disable_inverse_scale", action="store_true", help="Optimize scale directly instead of inverse scale")

    parser.add_argument("--disable_prog_optim", action="store_true", help="Disable progressive Gaussian insertion")
    parser.add_argument("--initial_ratio", type=float, default=0.75, help="Initial fraction of Gaussians when progressive optimization is enabled")
    parser.add_argument("--add_steps", type=int, default=400, help="Steps between Gaussian insertion rounds")
    parser.add_argument("--add_times", type=int, default=4, help="Number of Gaussian insertion rounds")
    parser.add_argument("--post_steps", type=int, default=1000, help="Minimum tail steps after the last insertion round")

    parser.add_argument("--l1_weight", type=float, default=1.0, help="L1 loss weight")
    parser.add_argument("--l2_weight", type=float, default=0.0, help="L2 loss weight")
    parser.add_argument("--ssim_weight", type=float, default=0.1, help="SSIM loss weight")
    parser.add_argument("--edge_weight", type=float, default=0.15, help="Image-gradient loss weight")
    parser.add_argument("--multiscale_weight", type=float, default=0.25, help="Multi-scale L1 loss weight")
    parser.add_argument("--quant_bits", type=int, default=12, help="Bit depth used when saving the Gaussian package")
    parser.add_argument("--preview_format", type=str, default="webp", choices=["webp", "jpg", "png"], help="Format for rendered preview images")
    parser.add_argument("--preview_quality", type=int, default=92, help="Quality used for WEBP/JPEG preview outputs")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(
        image_path=args.input,
        num_gaussians=args.num_gaussians,
        iterations=args.iterations,
        lr=args.lr,
        output_dir=args.output_dir,
        save_every=args.save_every,
        max_dim=args.max_dim,
        topk=args.topk,
        init_scale=args.init_scale,
        init_mode=args.init_mode,
        init_random_ratio=args.init_random_ratio,
        disable_topk_norm=args.disable_topk_norm,
        disable_inverse_scale=args.disable_inverse_scale,
        disable_prog_optim=args.disable_prog_optim,
        initial_ratio=args.initial_ratio,
        add_steps=args.add_steps,
        add_times=args.add_times,
        post_steps=args.post_steps,
        eval_every=args.eval_every,
        l1_weight=args.l1_weight,
        l2_weight=args.l2_weight,
        ssim_weight=args.ssim_weight,
        edge_weight=args.edge_weight,
        multiscale_weight=args.multiscale_weight,
        quant_bits=args.quant_bits,
        preview_format=args.preview_format,
        preview_quality=args.preview_quality,
    )
