#!/usr/bin/env python3
"""
Lightweight Optical Flow Alternatives for OP-HTD

For OP-HTD, we only need motion features to calculate variance for complexity.
We don't need pixel-perfect optical flow - just enough to distinguish
motion patterns. This allows us to use much lighter alternatives.
"""

import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision.models import resnet50, ResNet50_Weights


class LightweightFlowExtractor:
    """
    Lightweight optical flow extraction using classical CV methods
    instead of deep learning (RAFT).

    For OP-HTD variance calculation, we just need motion features,
    not perfect optical flow fields.
    """

    def __init__(self, method='farneback', device='cuda'):
        """
        Initialize flow extractor

        Args:
            method: 'farneback' (CPU), 'lucaskanade' (CPU), or 'frame_diff' (fastest)
            device: 'cuda' or 'cpu' (mostly CPU methods, ResNet uses GPU)
        """
        self.method = method
        self.device = device

        # Load ResNet for embedding (this is fine on GPU)
        weights = ResNet50_Weights.DEFAULT
        self.resnet = resnet50(weights=weights)
        self.resnet.fc = nn.Identity()
        self.resnet.eval()
        self.resnet.to(device)
        self.transforms = weights.transforms()

        print(f"[INFO] Lightweight flow extractor initialized: {method}")

    def calculate_farneback_flow(self, frame1, frame2):
        """
        Farneback optical flow (CPU-based, fast, good enough for variance)

        Much faster than RAFT, runs on CPU, ~100x less memory
        """
        # Convert to grayscale
        gray1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
        gray2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)

        # Calculate optical flow
        flow = cv2.calcOpticalFlowFarneback(
            gray1, gray2,
            None,
            pyr_scale=0.5,
            levels=3,
            winsize=15,
            iterations=3,
            poly_n=5,
            poly_sigma=1.2,
            flags=0
        )

        return flow

    def calculate_lucaskanade_flow(self, frame1, frame2):
        """
        Lucas-Kanade sparse optical flow (CPU-based, very fast)

        Faster than Farneback, but sparse. Still good for variance.
        """
        gray1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
        gray2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)

        # Detect corners in first frame
        corners = cv2.goodFeaturesToTrack(
            gray1,
            maxCorners=200,
            qualityLevel=0.01,
            minDistance=10
        )

        if corners is None:
            # No features found, return zero flow
            return np.zeros((frame1.shape[0], frame1.shape[1], 2), dtype=np.float32)

        # Calculate optical flow for tracked points
        new_corners, status, _ = cv2.calcOpticalFlowPyrLK(
            gray1, gray2, corners, None
        )

        # Create dense flow field from sparse points
        flow = np.zeros((frame1.shape[0], frame1.shape[1], 2), dtype=np.float32)

        if new_corners is not None:
            for i, (new, old) in enumerate(zip(new_corners, corners)):
                if status[i]:
                    a, b = old.ravel()
                    c, d = new.ravel()
                    # Simple nearest-neighbor interpolation
                    x, y = int(a), int(b)
                    if 0 <= x < flow.shape[1] and 0 <= y < flow.shape[0]:
                        flow[y, x] = [c - a, d - b]

        return flow

    def calculate_frame_diff(self, frame1, frame2):
        """
        Simple frame difference (fastest, CPU-based)

        Not true optical flow, but captures motion. Good enough for
        variance-based complexity classification.
        """
        # Convert to grayscale
        gray1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY).astype(np.float32)
        gray2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY).astype(np.float32)

        # Calculate difference
        diff = gray2 - gray1

        # Create 2-channel "flow" (horizontal and vertical gradients)
        grad_x = cv2.Sobel(diff, cv2.CV_32F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(diff, cv2.CV_32F, 0, 1, ksize=3)

        flow = np.stack([grad_x, grad_y], axis=-1)

        return flow

    def flow_to_rgb(self, flow):
        """
        Convert optical flow to RGB image for ResNet

        Uses HSV color space (like RAFT's flow_to_image)

        IMPORTANT: Normalizes flow to match RAFT's scale for comparable variance
        """
        mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])

        # Normalize magnitude to reasonable range (similar to RAFT)
        # Clip large flows and scale to [0, 1] range
        mag_normalized = np.clip(mag, 0, 20)  # Clip at 20 pixels
        mag_normalized = mag_normalized / 20.0  # Scale to [0, 1]

        # Create HSV image
        hsv = np.zeros((flow.shape[0], flow.shape[1], 3), dtype=np.uint8)
        hsv[..., 0] = ang * 180 / np.pi / 2  # Hue: direction
        hsv[..., 1] = 255  # Saturation: max
        hsv[..., 2] = (mag_normalized * 255).astype(np.uint8)  # Value: normalized magnitude

        # Convert to RGB
        rgb = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)

        return rgb

    def process_frame_pair(self, frame1, frame2):
        """
        Process a pair of frames and return embedding

        Args:
            frame1, frame2: BGR frames from OpenCV

        Returns:
            embedding: 2048-dim feature vector
        """
        # Calculate optical flow
        if self.method == 'farneback':
            flow = self.calculate_farneback_flow(frame1, frame2)
        elif self.method == 'lucaskanade':
            flow = self.calculate_lucaskanade_flow(frame1, frame2)
        elif self.method == 'frame_diff':
            flow = self.calculate_frame_diff(frame1, frame2)
        else:
            raise ValueError(f"Unknown method: {self.method}")

        # Convert flow to RGB
        flow_rgb = self.flow_to_rgb(flow)

        # Convert to tensor and normalize to [0, 1] range
        flow_tensor = torch.from_numpy(flow_rgb).permute(2, 0, 1).float() / 255.0
        flow_tensor = flow_tensor.unsqueeze(0)  # Add batch dim

        # Apply ImageNet transforms (expects [0, 1] input)
        flow_transformed = self.transforms(flow_tensor)
        flow_transformed = flow_transformed.to(self.device)

        # Get embedding
        with torch.no_grad():
            embedding = self.resnet(flow_transformed)

        return embedding.cpu()

    def process_leaf_node(self, frames):
        """
        Process all frames in a leaf node

        Args:
            frames: List of BGR frames

        Returns:
            embeddings: [N-1, 2048] tensor of embeddings
        """
        embeddings = []

        for i in range(len(frames) - 1):
            frame1 = frames[i]
            frame2 = frames[i + 1]

            embedding = self.process_frame_pair(frame1, frame2)
            embeddings.append(embedding)

        if embeddings:
            return torch.cat(embeddings, dim=0)
        else:
            return torch.zeros(1, 2048)


def benchmark_methods(video_path, num_frames=100):
    """
    Benchmark different optical flow methods

    Args:
        video_path: Path to test video
        num_frames: Number of frames to test
    """
    import time

    cap = cv2.VideoCapture(video_path)
    frames = []

    for _ in range(num_frames):
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)

    cap.release()

    if len(frames) < 2:
        print("Not enough frames")
        return

    print(f"\n{'='*70}")
    print(f"OPTICAL FLOW BENCHMARK ({len(frames)} frames)")
    print(f"{'='*70}\n")

    methods = ['frame_diff', 'lucaskanade', 'farneback']

    for method in methods:
        print(f"Testing {method}...")

        extractor = LightweightFlowExtractor(method=method, device='cuda')

        start = time.time()
        embeddings = extractor.process_leaf_node(frames)
        elapsed = time.time() - start

        # Calculate variance
        if len(embeddings) > 1:
            cov = torch.cov(embeddings.T)
            variance = torch.trace(cov).item()
        else:
            variance = 0.0

        print(f"  Time: {elapsed:.2f}s ({elapsed/len(frames):.3f}s/frame)")
        print(f"  Embeddings: {embeddings.shape}")
        print(f"  Variance: {variance:.2f}")
        print()

    # RAFT for comparison (if it doesn't OOM)
    print("RAFT (for comparison) - may OOM on 6GB GPU:")
    try:
        from torchvision.models.optical_flow import raft_small, Raft_Small_Weights

        weights = Raft_Small_Weights.DEFAULT
        model = raft_small(weights=weights, progress=False).to('cuda')
        model.eval()

        start = time.time()
        # Just test a few frames to avoid OOM
        test_frames = frames[:10]

        for i in range(len(test_frames) - 1):
            frame1 = torch.from_numpy(test_frames[i]).permute(2, 0, 1).float().unsqueeze(0).to('cuda')
            frame2 = torch.from_numpy(test_frames[i+1]).permute(2, 0, 1).float().unsqueeze(0).to('cuda')

            with torch.no_grad():
                flow = model(frame1, frame2)

        elapsed = time.time() - start
        print(f"  Time (10 frames): {elapsed:.2f}s ({elapsed/10:.3f}s/frame)")
        print(f"  Estimated full time: {elapsed/10 * len(frames):.2f}s")

        del model
        torch.cuda.empty_cache()

    except Exception as e:
        print(f"  Failed: {e}")


if __name__ == "__main__":
    print("Lightweight Optical Flow for OP-HTD")
    print("="*70)
    print("\nThis module provides CPU-based optical flow alternatives")
    print("that use much less memory than RAFT while still providing")
    print("good motion features for variance-based complexity classification.")
    print("\nMethods:")
    print("  - farneback: Dense optical flow (good quality, moderate speed)")
    print("  - lucaskanade: Sparse optical flow (fast, less accurate)")
    print("  - frame_diff: Frame difference + gradients (fastest, simplest)")
    print("\nFor OP-HTD, any of these should work well since we only need")
    print("variance scores, not perfect optical flow fields.")
