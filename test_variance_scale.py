#!/usr/bin/env python3
"""
Quick test to verify variance scale fix (div by 255)
"""

import cv2
import torch
from lightweight_flow import LightweightFlowExtractor

# Load just 20 frames from test video
video_path = "test_videos/P01-20240203-093333.mp4"
cap = cv2.VideoCapture(video_path)

frames = []
for _ in range(20):
    ret, frame = cap.read()
    if not ret:
        break
    frames.append(frame)

cap.release()

print(f"Loaded {len(frames)} frames")
print()

# Test with Farneback
print("="*60)
print("TESTING FARNEBACK VARIANCE SCALE")
print("="*60)

extractor = LightweightFlowExtractor(method='farneback', device='cuda')
embeddings = extractor.process_leaf_node(frames)

print(f"Embeddings shape: {embeddings.shape}")
print(f"Embedding norm (first): {torch.norm(embeddings[0]).item():.2f}")
print(f"Embedding mean: {embeddings.mean().item():.6f}")
print(f"Embedding std: {embeddings.std().item():.6f}")
print()

# Calculate variance
if len(embeddings) > 1:
    cov = torch.cov(embeddings.T)
    variance = torch.trace(cov).item()
    print(f"Variance: {variance:.2f}")
    print()

    if variance < 1000:
        print("✓ GOOD: Variance is in reasonable range (< 1000)")
        print("  Expected range for RAFT: 50-500")
    elif variance < 100000:
        print("✗ STILL TOO HIGH: Variance is in thousands")
        print("  Something else is wrong")
    else:
        print("✗ WAY TOO HIGH: Variance is in millions")
        print("  The /255 fix didn't work")
else:
    print("Not enough embeddings")

print()
print("="*60)
