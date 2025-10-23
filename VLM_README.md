# OP-HTD with VLM Annotation

Complete implementation of the OP-HTD (Optical flow-based Hierarchical Temporal Decomposition) pipeline with VLM annotation and bottom-up description concatenation.

## What's New

This extends the original OP-HTD pipeline with:
- **VLM Annotation**: Uses Qwen2-VL to annotate complex leaf nodes
- **Bottom-Up Concatenation**: Generates hierarchical video descriptions by concatenating leaf descriptions up through the tree
- **HD-EPIC Integration**: Ready to process Participant 1 videos from the HD-EPIC dataset

## Pipeline Overview

```
1. Scene Detection (SBD)
   ↓
2. Hierarchical Tree Building (binary splits down to d_min)
   ↓
3. RAFT Optical Flow (on leaf nodes only)
   ↓
4. ResNet-50 Embeddings (from flow fields)
   ↓
5. Variance Analysis (classify complex vs simple)
   ↓
6. VLM Annotation (Qwen2-VL on complex leaves) ← NEW
   ↓
7. Bottom-Up Concatenation (hierarchical description) ← NEW
```

## Hardware Requirements

- **GPU**: Tested on RTX 3060 Laptop (6GB VRAM)
- **Model**: Qwen2-VL-2B-Instruct (fits in 6GB)
- **Alternative**: Qwen2-VL-7B-Instruct (requires ~14GB VRAM)

## Installation

### 1. Base Requirements (if not already installed)
```bash
pip install torch torchvision opencv-python ffmpeg-python scenedetect psutil matplotlib scikit-learn numpy
```

### 2. VLM Requirements
```bash
pip install -r requirements_vlm.txt
```

This installs:
- `transformers` - HuggingFace library
- `qwen-vl-utils` - Qwen2-VL utilities
- `accelerate` - Model loading optimization
- `Pillow` - Image processing

## Quick Start

### Step 1: Download HD-EPIC P01 Test Video

```bash
# Option 1: Use our download script (recommended)
./download_test_video.sh

# Option 2: Manual download
git clone https://github.com/hd-epic/hd-epic-downloader.git
cd hd-epic-downloader
python3 hd-epic-downloader.py ../test_videos --videos --video-id P01-20240203-135502
cd ..
```

This downloads `P01-20240203-135502` (~1-2GB), which has 401 VQA questions.

### Step 2: Run Complete Pipeline

```bash
# Basic usage (annotate only complex leaves)
python process_video_with_vlm.py test_videos/HD-EPIC/P01/videos/P01-20240203-135502.mp4

# Annotate ALL leaves (slower but more complete)
python process_video_with_vlm.py test_videos/HD-EPIC/P01/videos/P01-20240203-135502.mp4 --annotate-all

# Quick test with shorter leaves
python process_video_with_vlm.py test_videos/HD-EPIC/P01/videos/P01-20240203-135502.mp4 --d-min 2.0

# Use 7B model (if you have >12GB VRAM)
python process_video_with_vlm.py test_videos/HD-EPIC/P01/videos/P01-20240203-135502.mp4 --vlm-model Qwen/Qwen2-VL-7B-Instruct
```

### Step 3: View Results

Outputs are saved to `out_clips/`:

```
out_clips/
├── scene_001/                              # Video clips by scene
│   ├── scene_1_root_L_frames_0-90.mp4
│   └── ...
├── vlm_annotations.json                    # VLM descriptions (JSON)
├── hierarchical_description.txt            # Full hierarchical description
├── leaf_nodes_detailed_report.csv          # Detailed metrics
├── htd_analysis_dashboard.png              # 6-panel visualization
├── variance_distribution.png               # Complexity distribution
└── htd_timeline.png                        # Timeline view
```

## Command Line Options

```bash
python process_video_with_vlm.py <video_path> [options]

Required:
  video                 Path to input video file

Options:
  --d-min FLOAT         Minimum leaf duration in seconds (default: 3.0)
  --threshold FLOAT     Variance threshold for complexity (default: 100.0)
  --vlm-model MODEL     Qwen2-VL model variant (default: Qwen/Qwen2-VL-2B-Instruct)
                        Choices: Qwen/Qwen2-VL-2B-Instruct, Qwen/Qwen2-VL-7B-Instruct
  --annotate-all        Annotate all leaves, not just complex ones
  --output-dir DIR      Output directory (default: out_clips)
```

## Output Files Explained

### 1. `hierarchical_description.txt`
Complete hierarchical video description with bottom-up concatenation:
```
SCENE 1
======================================================================
[scene_1_root | 30.5s | internal node]

[scene_1_root_L | 15.2s | internal node]

[scene_1_root_L_L | 3.1s | complex | V=145.2]
The person opens the upper cupboard with their left hand, gripping the handle
firmly. The cupboard door swings open revealing stacked plates inside...

[scene_1_root_L_R | 3.2s | simple | V=45.1]
(No VLM annotation - simple segment)

[scene_1_root_R | 15.3s | internal node]
...
```

### 2. `vlm_annotations.json`
Raw VLM annotations in JSON format:
```json
{
  "scene_1_root_L_L": "The person opens the upper cupboard...",
  "scene_2_root_R_L": "A plate is being retrieved from..."
}
```

### 3. `leaf_nodes_detailed_report.csv`
Detailed metrics for every leaf node:
```csv
scene_number,node_id,start_frame,end_frame,duration_seconds,variance_score,is_complex
1,scene_1_root_L_L,0,90,3.0,145.23,True
1,scene_1_root_L_R,90,180,3.0,45.12,False
```

## Architecture

### Files Added/Modified

**New Files:**
- `vlm_annotator.py` - VLM annotation and concatenation logic
- `process_video_with_vlm.py` - Complete pipeline with VLM
- `requirements_vlm.txt` - VLM dependencies
- `download_test_video.sh` - Helper to download test data
- `download_p01_sample.py` - P01 video selection helper

**Existing Files (unchanged):**
- `process_video.py` - Original OP-HTD pipeline
- `_htd_tree.py` - Tree data structures
- `merge_clips.py` - Clip utilities

### VLM Integration Points

The `TreeNode` class in `_htd_tree.py` already has the necessary field:
```python
class TreeNode:
    ...
    vlm_labels: Optional[Dict] = None  # Stores VLM annotations
```

VLM annotations are stored directly in leaf nodes and propagated up during concatenation.

## Memory Management

For 6GB VRAM:
- Uses `Qwen2-VL-2B-Instruct` (fits comfortably)
- Processes one clip at a time
- Clears GPU cache after each annotation
- Uses `torch.float16` precision

If you encounter OOM:
1. Reduce `--d-min` (longer leaves = more frames = more VRAM)
2. Close other GPU applications
3. Use CPU mode (add `device='cpu'` in `vlm_annotator.py`)

## Testing with VQA Benchmark

The downloaded video `P01-20240203-135502` has 401 VQA questions. After running the pipeline, you can:

1. Compare your hierarchical description to VQA ground truth
2. Evaluate if VLM captures the fine-grained actions in questions
3. Analyze complex vs simple node distributions

Load VQA questions for this video:
```python
import json
with open('vqa_p01/p01_all_questions.json', 'r') as f:
    vqa = json.load(f)

# Filter for this video
video_questions = {
    qid: q for qid, q in vqa.items()
    if any('P01-20240203-135502' in inp.get('id', '')
           for inp in q.get('inputs', {}).values())
}
print(f"Questions for this video: {len(video_questions)}")
```

## Comparison: With vs Without VLM

### Without VLM Annotation (original OP-HTD)
```
Pros:
- Fast (no VLM inference)
- Identifies complex segments
- Reduces annotation cost

Cons:
- No semantic descriptions
- Can't evaluate action understanding
- Complex nodes still need manual annotation
```

### With VLM Annotation (this implementation)
```
Pros:
- Automatic semantic descriptions
- Hierarchical structure preserved
- Ready for VQA evaluation
- Only annotates complex segments (efficient)

Cons:
- Slower (VLM inference ~1-3s per clip)
- Requires GPU with sufficient VRAM
- VLM quality depends on model size
```

## Performance Estimates

For a 10-minute P01 video with `d_min=3.0`:
- **Scene Detection**: ~30 seconds
- **Tree Building**: ~5 seconds
- **RAFT + ResNet**: ~2-5 minutes (depends on #leaves and GPU)
- **VLM Annotation**: ~2-3 seconds per complex leaf
  - If 30% are complex and 200 total leaves: ~2 minutes
- **Total**: ~8-12 minutes

## Troubleshooting

### "CUDA out of memory"
```bash
# Use smaller model
--vlm-model Qwen/Qwen2-VL-2B-Instruct

# Or increase d_min (fewer, longer leaves)
--d-min 5.0
```

### "qwen-vl-utils not found"
```bash
pip install qwen-vl-utils
```

### "Video file not found"
Check the download path:
```bash
ls -la test_videos/HD-EPIC/P01/videos/
```

### VLM produces generic descriptions
- This is normal for simple segments
- The variance threshold (100.0) may need tuning
- Try lowering `--threshold 75.0` to mark more as complex

## Next Steps

1. **Evaluate VQA Performance**: Compare VLM descriptions to VQA ground truth
2. **Tune Threshold**: Adjust τ to balance annotation cost vs quality
3. **Batch Processing**: Process all 60 P01 videos
4. **Description Analysis**: Study hierarchical descriptions for patterns

## References

- **HD-EPIC Dataset**: https://hd-epic.github.io/
- **Qwen2-VL**: https://huggingface.co/Qwen/Qwen2-VL-2B-Instruct
- **OP-HTD Paper**: (Your paper citation here)

## Contact

For questions about this implementation, create an issue on the repository.
