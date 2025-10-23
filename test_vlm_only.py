#!/usr/bin/env python3
"""
Test VLM annotation only (skip RAFT/ResNet)

This script tests Qwen2-VL annotation on existing video clips
without running the expensive RAFT optical flow processing.
"""

import os
import json
import cv2
import torch
from pathlib import Path
from vlm_annotator import VLMAnnotator
from _htd_tree import TreeNode


def create_mock_tree_from_clips(clips_dir: str, fps: float = 30.0):
    """
    Create mock tree structure from existing video clips in clips_dir

    Args:
        clips_dir: Directory containing scene_XXX folders with video clips
        fps: Video FPS (default: 30)

    Returns:
        List of tree structures (one per scene)
    """
    scene_trees = []

    # Find all scene directories
    scene_dirs = sorted([d for d in os.listdir(clips_dir)
                        if d.startswith('scene_') and os.path.isdir(os.path.join(clips_dir, d))])

    print(f"[INFO] Found {len(scene_dirs)} scene directories")

    for scene_dir_name in scene_dirs:
        scene_path = os.path.join(clips_dir, scene_dir_name)
        scene_num = int(scene_dir_name.split('_')[1])

        # Get all video clips in this scene
        clips = sorted([f for f in os.listdir(scene_path) if f.endswith('.mp4')])

        if not clips:
            continue

        print(f"\n[SCENE {scene_num}] Found {len(clips)} video clips")

        # Create a simple tree structure with all clips as leaves
        # For simplicity, we'll make them all direct children of root
        leaf_nodes = []

        for i, clip_filename in enumerate(clips):
            clip_path = os.path.join(scene_path, clip_filename)

            # Get video duration
            cap = cv2.VideoCapture(clip_path)
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.release()

            # Parse node_id from filename
            # Format: {node_id}_frames_{start}-{end}_{complexity}_V{variance}.mp4
            parts = clip_filename.replace('.mp4', '').split('_')

            # Extract node_id (everything before '_frames_')
            node_id_parts = []
            for part in parts:
                if part == 'frames':
                    break
                node_id_parts.append(part)
            node_id = '_'.join(node_id_parts)

            # Create leaf node (mark all as complex to force annotation)
            leaf = TreeNode(
                start_frame=i * 100,  # Mock frame numbers
                end_frame=(i + 1) * 100,
                frame_count=frame_count,
                depth=1,
                node_id=node_id,
                variance_score=150.0,  # Mock variance > threshold
                is_complex=True  # Mark as complex to trigger VLM annotation
            )

            leaf_nodes.append(leaf)
            print(f"  -> Created leaf node: {node_id} ({frame_count} frames)")

        # Create simple root node
        if leaf_nodes:
            root = TreeNode(
                start_frame=0,
                end_frame=len(leaf_nodes) * 100,
                frame_count=len(leaf_nodes) * 100,
                depth=0,
                node_id=f"scene_{scene_num}_root"
            )

            # Attach leaves to root (simplified tree)
            root.left_child = leaf_nodes[0] if len(leaf_nodes) > 0 else None
            root.right_child = leaf_nodes[1] if len(leaf_nodes) > 1 else None

            # Store remaining leaves for iteration
            for leaf in leaf_nodes:
                # We'll collect them during annotation
                pass

            scene_trees.append((root, leaf_nodes))

    return scene_trees


def main():
    """Test VLM annotation on existing clips"""

    print("="*70)
    print("VLM ANNOTATION TEST (Qwen2-VL)")
    print("="*70)

    # Configuration
    clips_dir = "out_clips"
    fps = 30.0
    vlm_model = "Qwen/Qwen2-VL-2B-Instruct"

    if not os.path.exists(clips_dir):
        print(f"[ERROR] Clips directory not found: {clips_dir}")
        print("Run the OP-HTD pipeline first to generate clips")
        return

    # Create mock tree from existing clips
    print("\n" + "="*70)
    print("CREATING MOCK TREE FROM EXISTING CLIPS")
    print("="*70)

    scene_data = create_mock_tree_from_clips(clips_dir, fps)

    if not scene_data:
        print("[ERROR] No scene clips found")
        return

    # Initialize VLM annotator
    print("\n" + "="*70)
    print("INITIALIZING QWEN2-VL MODEL")
    print("="*70)

    try:
        annotator = VLMAnnotator(model_name=vlm_model, device="cuda")
    except Exception as e:
        print(f"[ERROR] Failed to load VLM model: {e}")
        return

    # Annotate clips
    print("\n" + "="*70)
    print("ANNOTATING VIDEO CLIPS")
    print("="*70)

    all_annotations = {}

    for scene_idx, (root, leaf_nodes) in enumerate(scene_data):
        scene_num = scene_idx + 1
        print(f"\n[SCENE {scene_num}] Annotating {len(leaf_nodes)} clips...")

        for leaf in leaf_nodes:
            # Find clip path
            clip_path = annotator._find_clip_path(clips_dir, scene_num, leaf)

            if not clip_path:
                print(f"  -> WARNING: Could not find clip for {leaf.node_id}")
                continue

            print(f"  -> Annotating {leaf.node_id}...")

            # Get VLM annotation
            description = annotator.annotate_video_clip(clip_path, leaf, fps)
            all_annotations[leaf.node_id] = description

            # Store in node
            leaf.vlm_labels = {"description": description}

            # Print preview
            preview = description[:200] + "..." if len(description) > 200 else description
            print(f"     {preview}")

    # Save annotations
    output_file = os.path.join(clips_dir, "vlm_annotations_all.json")
    with open(output_file, 'w') as f:
        json.dump(all_annotations, f, indent=2)

    print("\n" + "="*70)
    print("ANNOTATION COMPLETE")
    print("="*70)
    print(f"Total clips annotated: {len(all_annotations)}")
    print(f"Saved to: {output_file}")

    # Print some sample annotations
    print("\n" + "="*70)
    print("SAMPLE ANNOTATIONS")
    print("="*70)

    for i, (node_id, description) in enumerate(list(all_annotations.items())[:3]):
        print(f"\n{node_id}:")
        print(f"{description}\n")
        if i >= 2:
            break

    # Cleanup
    annotator.cleanup()

    print("\n[INFO] Test complete!")


if __name__ == "__main__":
    main()
