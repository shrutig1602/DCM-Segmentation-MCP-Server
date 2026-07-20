"""
nerve_seg.py

Reusable inference pipeline: DICOM (multi-frame ultrasound) in ->
DICOM (RGB overlay) out.

This is a refactor of the original infer_dicom.py script into a set of
importable functions/classes with no argparse/CLI and no forced disk I/O,
so it can be driven by the MCP server: fetch bytes from Orthanc -> run
inference in memory -> push resulting DICOM bytes back to Orthanc.

Models are loaded once and cached (see get_models()) so repeated MCP tool
calls don't reload weights from disk every time.
"""

from __future__ import annotations

import io
import threading
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision.models as models
import albumentations as A
import pydicom
from pydicom.filebase import DicomBytesIO
from pydicom.uid import ExplicitVRLittleEndian, generate_uid
from albumentations.pytorch import ToTensorV2
from scipy.ndimage import binary_fill_holes


# ---------------------------------------------------------------------------
# Model architectures (must match the ones used during training exactly,
# so that load_state_dict works).
# ---------------------------------------------------------------------------

class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.InstanceNorm2d(out_ch),
            nn.LeakyReLU(0.01, inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.InstanceNorm2d(out_ch),
            nn.LeakyReLU(0.01, inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class DecoderBlock(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.conv = ConvBlock(in_ch + skip_ch, out_ch)

    def forward(self, x, skip):
        x = self.up(x)
        if x.shape[2:] != skip.shape[2:]:
            x = nn.functional.interpolate(x, size=skip.shape[2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat([x, skip], dim=1))


class UNetIN(nn.Module):
    """Segmentation model — matches best_model.pth / last_model.pth."""

    def __init__(self, in_ch=3, out_ch=1):
        super().__init__()
        base = 32
        self.enc1 = ConvBlock(in_ch, base)
        self.enc2 = ConvBlock(base, base * 2)
        self.enc3 = ConvBlock(base * 2, base * 4)
        self.enc4 = ConvBlock(base * 4, base * 8)
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = ConvBlock(base * 8, base * 16)
        self.dec4 = DecoderBlock(base * 16, base * 8, base * 8)
        self.dec3 = DecoderBlock(base * 8, base * 4, base * 4)
        self.dec2 = DecoderBlock(base * 4, base * 2, base * 2)
        self.dec1 = DecoderBlock(base * 2, base, base)
        self.out = nn.Conv2d(base, out_ch, 1)

    def forward(self, x):
        s1 = self.enc1(x)
        s2 = self.enc2(self.pool(s1))
        s3 = self.enc3(self.pool(s2))
        s4 = self.enc4(self.pool(s3))
        b = self.bottleneck(self.pool(s4))
        d4 = self.dec4(b, s4)
        d3 = self.dec3(d4, s3)
        d2 = self.dec2(d3, s2)
        d1 = self.dec1(d2, s1)
        return self.out(d1)


class NerveClassifier(nn.Module):
    """Presence/absence classifier — matches best_cls_model.pth."""

    def __init__(self, pretrained=False):
        super().__init__()
        self.backbone = models.resnet18(pretrained=pretrained)
        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Linear(in_features, 1)

    def forward(self, x):
        return self.backbone(x)


# ---------------------------------------------------------------------------
# Preprocessing (same normalization used at val/inference time in training)
# ---------------------------------------------------------------------------

val_transform = A.Compose([
    A.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
    ToTensorV2(),
])


# ---------------------------------------------------------------------------
# Model cache — load once, reuse across MCP tool calls.
# ---------------------------------------------------------------------------

@dataclass
class ModelBundle:
    cls_model: nn.Module
    seg_model: nn.Module
    device: str


_bundle: Optional[ModelBundle] = None
_bundle_lock = threading.Lock()


def get_models(cls_ckpt: str, seg_ckpt: str, device: Optional[str] = None) -> ModelBundle:
    """Load (or return cached) classifier + segmentation models.

    Safe to call on every MCP tool invocation; only loads from disk once
    per process (per checkpoint pair), then reuses the cached bundle.
    """
    global _bundle
    with _bundle_lock:
        if _bundle is not None:
            return _bundle

        resolved_device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        cls_model = NerveClassifier(pretrained=False).to(resolved_device)
        cls_model.load_state_dict(torch.load(cls_ckpt, map_location=resolved_device))
        cls_model.eval()

        seg_model = UNetIN().to(resolved_device)
        seg_model.load_state_dict(torch.load(seg_ckpt, map_location=resolved_device))
        seg_model.eval()

        _bundle = ModelBundle(cls_model=cls_model, seg_model=seg_model, device=resolved_device)
        return _bundle


def reset_model_cache():
    """Force models to reload on next get_models() call (e.g. after swapping checkpoints)."""
    global _bundle
    with _bundle_lock:
        _bundle = None


# ---------------------------------------------------------------------------
# DICOM loading (from bytes, not just from a file path, since the MCP
# server fetches instance bytes over HTTP from Orthanc).
# ---------------------------------------------------------------------------

def load_dicom_bytes_as_rgb(dicom_bytes: bytes):
    """Parse DICOM bytes and convert every frame to 8-bit RGB.

    Handles single-frame grayscale, single-frame RGB, multi-frame
    grayscale (frames, H, W), and multi-frame RGB (frames, H, W, 3).

    Returns:
        ds: the pydicom dataset
        frames_rgb: list of HxWx3 uint8 arrays, one per frame
    """
    ds = pydicom.dcmread(DicomBytesIO(dicom_bytes))
    arr = ds.pixel_array.astype(np.float32)

    if arr.ndim == 2:
        arr = arr[np.newaxis, ...]
    elif arr.ndim == 3 and arr.shape[-1] == 3:
        arr = arr[np.newaxis, ...]
    elif arr.ndim == 3:
        pass
    elif arr.ndim == 4 and arr.shape[-1] == 3:
        pass
    else:
        raise ValueError(f"Unsupported pixel array shape: {arr.shape}")

    frames_rgb = []
    for frame in arr:
        f = frame - frame.min()
        if f.max() > 0:
            f = f / f.max()
        f = (f * 255).astype(np.uint8)

        if f.ndim == 2:
            f_rgb = cv2.cvtColor(f, cv2.COLOR_GRAY2RGB)
        elif f.ndim == 3 and f.shape[-1] == 3:
            f_rgb = f
        else:
            raise ValueError(f"Unsupported per-frame shape: {f.shape}")

        frames_rgb.append(f_rgb)

    return ds, frames_rgb


def remove_small_objects(mask, min_size=100):
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    cleaned = np.zeros_like(mask)
    for i in range(1, num_labels):
        if stats[i, cv2.CC_STAT_AREA] >= min_size:
            cleaned[labels == i] = 1
    return cleaned


def fill_holes(mask):
    return binary_fill_holes(mask).astype(np.uint8)


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------

def predict_mask_from_bytes(dicom_bytes: bytes, cls_model, seg_model, device,
                             cls_thres=0.4, seg_thres=0.9, min_size=100):
    """Run classifier + segmentation on every frame of an in-memory DICOM.

    Returns:
        ds: pydicom dataset (source metadata)
        frames_rgb: list of original HxWx3 uint8 frames
        mask_volume: (num_frames, H, W) uint8 array, values in {0, 1}
        cls_probs: list of per-frame classifier probabilities
    """
    ds, frames_rgb = load_dicom_bytes_as_rgb(dicom_bytes)

    masks = []
    cls_probs = []

    with torch.no_grad():
        for img_rgb in frames_rgb:
            orig_h, orig_w = img_rgb.shape[:2]
            tensor = val_transform(image=img_rgb)["image"].unsqueeze(0).to(device)

            cls_prob = torch.sigmoid(cls_model(tensor)).item()
            cls_probs.append(cls_prob)

            if cls_prob < cls_thres:
                mask = np.zeros((orig_h, orig_w), dtype=np.uint8)
            else:
                prob = torch.sigmoid(seg_model(tensor))[0, 0].cpu().numpy()
                prob = cv2.resize(prob, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
                mask = (prob > seg_thres).astype(np.uint8)
                mask = remove_small_objects(mask, min_size)
                mask = fill_holes(mask)

            masks.append(mask)

    mask_volume = np.stack(masks, axis=0)  # (num_frames, H, W)
    return ds, frames_rgb, mask_volume, cls_probs


# ---------------------------------------------------------------------------
# Overlay + DICOM output (returns bytes instead of writing to disk, so the
# MCP server can POST them straight to Orthanc)
# ---------------------------------------------------------------------------

def create_overlay_frame(orig_rgb, mask, color=(255, 0, 0), alpha=0.4):
    """Blend a binary mask onto the original RGB frame as a translucent overlay."""
    overlay = orig_rgb.copy().astype(np.float32)
    color_layer = np.zeros_like(overlay)
    color_layer[..., 0] = color[0]
    color_layer[..., 1] = color[1]
    color_layer[..., 2] = color[2]

    mask_bool = mask.astype(bool)
    overlay[mask_bool] = (
        (1 - alpha) * overlay[mask_bool] + alpha * color_layer[mask_bool]
    )
    return overlay.astype(np.uint8)


def _dataset_to_bytes(out_ds: pydicom.Dataset) -> bytes:
    buf = io.BytesIO()
    out_ds.save_as(buf, write_like_original=False)
    return buf.getvalue()


def build_overlay_dicom_bytes(ds, frames_rgb, mask_volume,
                               color=(255, 0, 0), alpha=0.4) -> bytes:
    """Build an overlay DICOM (original frames + translucent mask) as bytes,
    with a fresh SeriesInstanceUID/SOPInstanceUID so Orthanc stores it as a
    new series under the same study rather than overwriting the original.
    """
    out_ds = ds.copy()

    overlay_frames = [
        create_overlay_frame(frames_rgb[i], mask_volume[i], color=color, alpha=alpha)
        for i in range(len(frames_rgb))
    ]
    overlay_volume = np.stack(overlay_frames, axis=0)  # (frames, H, W, 3)

    out_ds.PixelData = overlay_volume.tobytes()
    out_ds.NumberOfFrames = overlay_volume.shape[0]
    out_ds.Rows = overlay_volume.shape[1]
    out_ds.Columns = overlay_volume.shape[2]
    out_ds.SamplesPerPixel = 3
    out_ds.PhotometricInterpretation = "RGB"
    out_ds.PlanarConfiguration = 0
    out_ds.BitsAllocated = 8
    out_ds.BitsStored = 8
    out_ds.HighBit = 7
    out_ds.PixelRepresentation = 0
    out_ds.SeriesDescription = "Nerve Segmentation Overlay"

    out_ds.SeriesInstanceUID = generate_uid()
    out_ds.SOPInstanceUID = generate_uid()
    out_ds.file_meta.MediaStorageSOPInstanceUID = out_ds.SOPInstanceUID
    if getattr(out_ds, "SeriesNumber", None) is not None:
        try:
            out_ds.SeriesNumber = int(out_ds.SeriesNumber) + 1000
        except (ValueError, TypeError):
            out_ds.SeriesNumber = 1000
    else:
        out_ds.SeriesNumber = 1000

    out_ds.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    out_ds.is_little_endian = True
    out_ds.is_implicit_VR = False

    return _dataset_to_bytes(out_ds)


def build_mask_only_dicom_bytes(ds, mask_volume) -> bytes:
    """Build the raw binary mask volume as a separate DICOM series, as bytes."""
    out_ds = ds.copy()
    mask_uint8 = (mask_volume * 255).astype(np.uint8)  # (frames, H, W)

    out_ds.PixelData = mask_uint8.tobytes()
    out_ds.NumberOfFrames = mask_uint8.shape[0]
    out_ds.Rows = mask_uint8.shape[1]
    out_ds.Columns = mask_uint8.shape[2]
    out_ds.SamplesPerPixel = 1
    out_ds.PhotometricInterpretation = "MONOCHROME2"
    out_ds.BitsAllocated = 8
    out_ds.BitsStored = 8
    out_ds.HighBit = 7
    out_ds.PixelRepresentation = 0
    if hasattr(out_ds, "PlanarConfiguration"):
        del out_ds.PlanarConfiguration
    out_ds.SeriesDescription = "Nerve Segmentation Mask Only"

    out_ds.SeriesInstanceUID = generate_uid()
    out_ds.SOPInstanceUID = generate_uid()
    out_ds.file_meta.MediaStorageSOPInstanceUID = out_ds.SOPInstanceUID
    if getattr(out_ds, "SeriesNumber", None) is not None:
        try:
            out_ds.SeriesNumber = int(out_ds.SeriesNumber) + 2000
        except (ValueError, TypeError):
            out_ds.SeriesNumber = 2000
    else:
        out_ds.SeriesNumber = 2000

    out_ds.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    out_ds.is_little_endian = True
    out_ds.is_implicit_VR = False

    return _dataset_to_bytes(out_ds)


# ---------------------------------------------------------------------------
# One-call convenience wrapper used by the MCP server tool.
# ---------------------------------------------------------------------------

def run_pipeline_on_bytes(dicom_bytes: bytes, cls_ckpt: str, seg_ckpt: str,
                           cls_thres=0.4, seg_thres=0.9, min_size=100,
                           alpha=0.4, color=(255, 0, 0), also_mask=False,
                           device: Optional[str] = None):
    """Full pipeline: bytes in -> (overlay_bytes, mask_bytes_or_None, stats).

    stats is a small dict with per-frame classifier probabilities and mask
    pixel counts, useful for returning a text summary to the MCP caller.
    """
    bundle = get_models(cls_ckpt, seg_ckpt, device=device)

    ds, frames_rgb, mask_volume, cls_probs = predict_mask_from_bytes(
        dicom_bytes, bundle.cls_model, bundle.seg_model, bundle.device,
        cls_thres=cls_thres, seg_thres=seg_thres, min_size=min_size,
    )

    overlay_bytes = build_overlay_dicom_bytes(
        ds, frames_rgb, mask_volume, color=color, alpha=alpha,
    )

    mask_bytes = None
    if also_mask:
        mask_bytes = build_mask_only_dicom_bytes(ds, mask_volume)

    stats = {
        "num_frames": len(cls_probs),
        "mean_cls_prob": float(np.mean(cls_probs)) if cls_probs else 0.0,
        "frames_with_nerve": int(sum(1 for p in cls_probs if p >= cls_thres)),
        "total_mask_pixels": int(mask_volume.sum()),
        "device": bundle.device,
    }

    return overlay_bytes, mask_bytes, stats