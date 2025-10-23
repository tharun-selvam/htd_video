# HTD Video Processing Pipeline

A hierarchical temporal decomposition (HTD) pipeline for efficient video analysis using optical flow and deep learning embeddings.

## Overview

This pipeline implements the O-HTD (Optical Flow - Hierarchical Temporal Decomposition) method for video analysis. It automatically segments videos into scenes, builds hierarchical tree structures, and identifies complex segments that require expensive VLM (Vision Language Model) annotation while filtering out simple segments that can be processed with lightweight methods.

## Key Features

- **Scene Detection**: Automatic scene boundary detection using PySceneDetect
- **Hierarchical Decomposition**: Recursive binary tree splitting of video segments
- **Optical Flow Analysis**: RAFT-based optical flow computation for motion analysis
- **Embedding Generation**: ResNet-50 based feature extraction from optical flow
- **Complexity Classification**: Variance-based classification of segments into simple/complex
- **Comprehensive Visualizations**: Multiple chart types showing analysis results
- **Memory Efficient**: Adaptive batch sizing and memory pressure monitoring

## Requirements

```
torch
torchvision
opencv-python
scikit-learn
matplotlib
numpy
ffmpeg-python
scenedetect
psutil
```

## Usage

1. **Basic Usage**:
   ```python
   python process_video.py
   ```

2. **Configuration**:
   Edit the parameters in `process_video.py`:
   ```python
   VIDEO_PATH = "path/to/your/video.mp4"
   D_MIN_SECONDS = 3.0    # Minimum leaf duration in seconds
   THRESHOLD_TAU = 100.0  # Variance threshold for complexity classification
   ```

## Pipeline Stages

### 1. Scene Detection (SBD)
- Uses PySceneDetect's ContentDetector
- Segments video into coherent scenes
- Creates scene-level video clips

### 2. Hierarchical Tree Building
- Builds binary tree structure for each scene
- Recursively splits segments based on duration constraints
- Creates leaf nodes representing atomic video segments

### 3. Optical Flow Processing
- Processes each leaf node with RAFT optical flow model
- Generates flow fields between consecutive frames
- Memory-efficient batched processing

### 4. Embedding Generation
- Converts optical flow to RGB images
- Extracts 2048-dimensional features using ResNet-50
- Computes variance scores for complexity classification

### 5. Visualization Generation
- Creates comprehensive analysis dashboard
- Generates variance distribution plots
- Produces timeline visualization showing complexity over time

## Output Structure

```
out_clips/
├── scene_001/
│   ├── leaf_node_clips...
├── scene_002/
│   ├── leaf_node_clips...
├── htd_analysis_dashboard.png
├── variance_distribution.png
└── htd_timeline.png
```

## Visualization Types

1. **HTD Analysis Dashboard**: 6-panel comprehensive view including:
   - Variance score distribution
   - Scene-by-scene breakdown
   - Duration vs variance scatter plot
   - Complexity percentage by scene
   - Node duration distribution
   - Summary statistics

2. **Variance Distribution**: Histogram showing simple vs complex nodes

3. **HTD Timeline**: Temporal visualization showing complexity across the entire video

## Memory Management

The pipeline includes several memory optimization features:

- Adaptive batch sizing for optical flow computation
- Memory pressure monitoring
- Automatic batch size reduction on OOM
- GPU memory cleanup between operations
- Embedding deletion after processing to save memory

## Configuration Parameters

- `D_MIN_SECONDS`: Minimum duration for leaf nodes (default: 3.0s)
- `THRESHOLD_TAU`: Variance threshold for complexity classification (default: 100.0)
- `VIDEO_PATH`: Path to input video file

## Output Interpretation

- **Complex Nodes**: High variance segments requiring VLM annotation
- **Simple Nodes**: Low variance segments that can be processed with lightweight methods
- **VLM Efficiency**: Percentage of nodes that don't require expensive annotation

The pipeline aims to maximize VLM efficiency by identifying only the segments that truly require expensive processing, while filtering out simple, repetitive, or static content.

## Performance Notes

- GPU acceleration is automatically detected and used when available
- Memory usage scales with video length and resolution
- Processing time depends on optical flow computation complexity
- Larger batch sizes improve throughput but require more memory

## Error Handling

The pipeline includes graceful error handling for:
- Out of memory conditions
- Signal interruption (Ctrl+C)
- File I/O errors
- Model loading failures

Press Ctrl+C at any time to gracefully stop processing and save intermediate results.