#!/usr/bin/env python3
"""
OP-HTD Pipeline with Lightweight Optical Flow + VLM

This version uses classical CV optical flow (Farneback/Lucas-Kanade/Frame-Diff)
instead of RAFT to avoid GPU memory issues.

For variance-based complexity classification, these lightweight methods work
just as well as RAFT while using 100x less memory.
"""

import cv2
import torch
import os
from pathlib import Path
from lightweight_flow import LightweightFlowExtractor
from process_video import (
    find_scenes, save_scenes_to_files, create_leaf_clips_structure,
    create_detailed_report, create_embedding_visualization,
    signal_handler, setup_signal_handlers, get_memory_usage,
    check_memory_pressure, _collect_leaf_nodes, processing_interrupted
)
from _htd_tree import build_hierarchical_tree
from vlm_annotator import VLMAnnotator, generate_full_video_description


def process_leaf_node_lightweight(leaf_node, video_path, flow_extractor, fps):
    """
    Process optical flow and embeddings for a single leaf node using lightweight flow

    Args:
        leaf_node: TreeNode for the leaf
        video_path: Path to video file
        flow_extractor: LightweightFlowExtractor instance
        fps: Frames per second

    Returns:
        embeddings tensor or None
    """
    global processing_interrupted

    if processing_interrupted:
        return None

    # Extract frames for this leaf node
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None

    cap.set(cv2.CAP_PROP_POS_FRAMES, leaf_node.start_frame)

    leaf_frames = []
    for frame_num in range(leaf_node.start_frame, leaf_node.end_frame):
        if processing_interrupted:
            break
        ret, frame = cap.read()
        if not ret:
            break
        leaf_frames.append(frame)

    cap.release()

    if len(leaf_frames) < 2 or processing_interrupted:
        return None

    # Process with lightweight flow
    leaf_embeddings = flow_extractor.process_leaf_node(leaf_frames)

    return leaf_embeddings


def main(video_path: str,
         d_min: float = 3.0,
         threshold_tau: float = 100.0,
         flow_method: str = 'farneback',
         vlm_model: str = "Qwen/Qwen2-VL-2B-Instruct",
         annotate_all_leaves: bool = False,
         skip_vlm: bool = False,
         output_dir: str = "out_clips"):
    """
    Run complete OP-HTD pipeline with lightweight flow and VLM

    Args:
        video_path: Path to input video
        d_min: Minimum leaf duration in seconds
        threshold_tau: Variance threshold for complexity
        flow_method: 'farneback', 'lucaskanade', or 'frame_diff'
        vlm_model: Qwen2-VL model name
        annotate_all_leaves: If True, annotate all; if False, only complex
        skip_vlm: Skip VLM annotation (for faster testing)
        output_dir: Output directory
    """
    # Setup signal handlers
    setup_signal_handlers()
    global processing_interrupted

    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("\n" + "="*70)
    print("OP-HTD PIPELINE (Lightweight Flow + VLM)")
    print("="*70)
    print(f"Video: {video_path}")
    print(f"d_min: {d_min}s")
    print(f"Threshold τ: {threshold_tau}")
    print(f"Flow method: {flow_method}")
    print(f"VLM Model: {vlm_model}")
    print(f"Device: {device}")
    print("="*70)

    # Get video properties
    cap_temp = cv2.VideoCapture(video_path)
    fps = cap_temp.get(cv2.CAP_PROP_FPS)
    cap_temp.release()
    print(f"[INFO] Video FPS: {fps}")

    # Step 1: Scene Detection
    if processing_interrupted:
        return None, None, None

    scene_list = find_scenes(video_path)
    if not scene_list:
        print("[ERROR] No scenes detected. Exiting.")
        return None, None, None

    save_scenes_to_files(video_path, scene_list, output_dir)

    print("\n" + "="*60)
    print("LIGHTWEIGHT OP-HTD PIPELINE")
    print(f"SBD → Tree → {flow_method.upper()} Flow → ResNet → Variance")
    print("="*60)

    # Initialize lightweight flow extractor
    print(f"\n[INFO] Loading lightweight flow extractor: {flow_method}")
    flow_extractor = LightweightFlowExtractor(method=flow_method, device=device)

    # Process each scene
    all_scene_trees = []
    all_variance_results = []
    all_complex_nodes = []

    for i, (start_time, end_time) in enumerate(scene_list):
        if processing_interrupted:
            break

        print(f"\n{'='*40}")
        print(f"PROCESSING SCENE {i+1}/{len(scene_list)}")
        print(f"{'='*40}")

        scene_start_frame = start_time.get_frames()
        scene_end_frame = end_time.get_frames()
        total_frames = scene_end_frame - scene_start_frame

        print(f"[INFO] Scene {i+1}: {total_frames} frames ({total_frames/fps:.2f}s)")

        # Build tree
        print(f"\n[STEP 1] Building hierarchical tree...")
        dummy_embeddings = torch.zeros(max(1, total_frames-1), 2048)

        tree_root = build_hierarchical_tree(
            scene_start_frame, scene_end_frame, dummy_embeddings,
            fps, d_min_frames=int(d_min * fps), scene_id=i+1
        )

        # Get leaf nodes
        leaf_nodes = []
        _collect_leaf_nodes(tree_root, leaf_nodes)
        print(f"[STEP 2] Found {len(leaf_nodes)} leaf nodes")

        # Process each leaf with lightweight flow
        print(f"\n[STEP 3] Processing leaves with {flow_method} flow...")

        for j, leaf in enumerate(leaf_nodes):
            leaf_frames = leaf.end_frame - leaf.start_frame
            leaf_duration = leaf_frames / fps
            print(f"  -> Leaf {j+1}/{len(leaf_nodes)}: {leaf.node_id} ({leaf_frames} frames, {leaf_duration:.2f}s)")

            leaf_embeddings = process_leaf_node_lightweight(
                leaf, video_path, flow_extractor, fps
            )

            if processing_interrupted:
                break

            if leaf_embeddings is not None and len(leaf_embeddings) > 1:
                # Calculate variance (same as RAFT version in process_video.py)
                covariance_matrix = torch.cov(leaf_embeddings.T)
                variance_score = torch.trace(covariance_matrix).item()

                leaf.variance_score = variance_score
                leaf.is_complex = variance_score > threshold_tau

                complexity = "COMPLEX" if leaf.is_complex else "simple"
                print(f"    -> Variance: {variance_score:.2f} ({complexity})")
            else:
                leaf.variance_score = 0.0
                leaf.is_complex = False
                print(f"    -> No embeddings (variance=0.0, simple)")

        # Collect results
        variance_results = {
            leaf.node_id: leaf.variance_score
            for leaf in leaf_nodes if leaf.variance_score is not None
        }

        complex_leaves = [leaf for leaf in leaf_nodes if leaf.is_complex]

        all_scene_trees.append(tree_root)
        all_variance_results.append(variance_results)
        all_complex_nodes.extend(complex_leaves)

        # Summary
        complex_count = len(complex_leaves)
        simple_count = len(leaf_nodes) - complex_count
        print(f"\n[SCENE {i+1} SUMMARY] {len(leaf_nodes)} leaves: {complex_count} complex, {simple_count} simple")

    # Final summary
    print("\n" + "="*60)
    print("OP-HTD PROCESSING COMPLETE")
    print("="*60)

    total_leaf_nodes = sum(len(vr) for vr in all_variance_results)
    total_complex = len(all_complex_nodes)
    total_simple = total_leaf_nodes - total_complex

    print(f"Total scenes: {len(scene_list)}")
    print(f"Total leaf nodes: {total_leaf_nodes}")
    print(f"Complex nodes: {total_complex} ({total_complex/total_leaf_nodes*100:.1f}%)")
    print(f"Simple nodes: {total_simple} ({total_simple/total_leaf_nodes*100:.1f}%)")

    # Create outputs
    print("\n" + "="*60)
    print("CREATING OUTPUTS")
    print("="*60)

    create_leaf_clips_structure(video_path, scene_list, all_scene_trees, fps, output_dir)
    create_detailed_report(all_scene_trees, scene_list, fps, output_dir)
    create_embedding_visualization(all_scene_trees, all_variance_results, fps, output_dir)

    # VLM Annotation
    if not skip_vlm:
        print("\n" + "="*60)
        print("VLM ANNOTATION")
        print("="*60)

        try:
            annotator = VLMAnnotator(model_name=vlm_model, device=device)

            annotations = annotator.annotate_leaf_nodes(
                scene_trees=all_scene_trees,
                clips_dir=output_dir,
                fps=fps,
                output_file=f"{output_dir}/vlm_annotations.json",
                annotate_all=annotate_all_leaves
            )

            annotator.cleanup()

            # Generate hierarchical description
            full_description = generate_full_video_description(
                all_scene_trees, fps,
                output_file=f"{output_dir}/hierarchical_description.txt"
            )

        except Exception as e:
            print(f"[ERROR] VLM annotation failed: {e}")

    print("\n" + "="*60)
    print("PIPELINE COMPLETE!")
    print("="*60)
    print(f"Outputs: {output_dir}/")

    return all_scene_trees, all_variance_results, all_complex_nodes


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="OP-HTD with Lightweight Flow + VLM")
    parser.add_argument("video", help="Input video file")
    parser.add_argument("--d-min", type=float, default=3.0,
                       help="Minimum leaf duration (seconds)")
    parser.add_argument("--threshold", type=float, default=100.0,
                       help="Variance threshold for complexity")
    parser.add_argument("--flow-method", type=str, default="farneback",
                       choices=["farneback", "lucaskanade", "frame_diff"],
                       help="Optical flow method")
    parser.add_argument("--vlm-model", type=str, default="Qwen/Qwen2-VL-2B-Instruct",
                       help="Qwen2-VL model")
    parser.add_argument("--annotate-all", action="store_true",
                       help="Annotate all leaves (not just complex)")
    parser.add_argument("--skip-vlm", action="store_true",
                       help="Skip VLM annotation (faster testing)")
    parser.add_argument("--output-dir", type=str, default="out_clips",
                       help="Output directory")

    args = parser.parse_args()

    main(
        video_path=args.video,
        d_min=args.d_min,
        threshold_tau=args.threshold,
        flow_method=args.flow_method,
        vlm_model=args.vlm_model,
        annotate_all_leaves=args.annotate_all,
        skip_vlm=args.skip_vlm,
        output_dir=args.output_dir
    )
