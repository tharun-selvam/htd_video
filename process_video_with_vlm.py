#!/usr/bin/env python3
"""
Complete OP-HTD Pipeline with VLM Annotation

This script extends process_video.py to include VLM annotation and
bottom-up hierarchical description generation.

Pipeline:
1. SBD (Scene detection)
2. Tree building
3. RAFT + ResNet on leaf nodes
4. Variance analysis
5. VLM annotation of complex leaves
6. Bottom-up concatenation
"""

import torch
from pathlib import Path
from process_video import main as ophtd_main
from vlm_annotator import VLMAnnotator, generate_full_video_description


def main_with_vlm(video_path: str,
                  d_min: float = 3.0,
                  threshold_tau: float = 100.0,
                  vlm_model: str = "Qwen/Qwen2-VL-2B-Instruct",
                  annotate_all_leaves: bool = False,
                  output_dir: str = "out_clips"):
    """
    Run complete OP-HTD pipeline with VLM annotation

    Args:
        video_path: Path to input video
        d_min: Minimum leaf duration in seconds
        threshold_tau: Variance threshold for complexity
        vlm_model: Qwen2-VL model to use (2B or 7B)
        annotate_all_leaves: If True, annotate all leaves; if False, only complex ones
        output_dir: Output directory for results
    """

    print("\n" + "="*70)
    print("OP-HTD PIPELINE WITH VLM ANNOTATION")
    print("="*70)
    print(f"Video: {video_path}")
    print(f"d_min: {d_min}s")
    print(f"Threshold τ: {threshold_tau}")
    print(f"VLM Model: {vlm_model}")
    print(f"Annotate all leaves: {annotate_all_leaves}")
    print("="*70)

    # --- PHASE 1: Run OP-HTD Pipeline (SBD → Tree → RAFT → ResNet → Variance) ---
    print("\n" + "="*70)
    print("PHASE 1: OP-HTD PROCESSING")
    print("="*70)

    scene_trees, variance_results, complex_nodes = ophtd_main(
        video_path=video_path,
        d_min=d_min,
        threshold_tau=threshold_tau
    )

    if not scene_trees:
        print("[ERROR] OP-HTD pipeline failed. Exiting.")
        return

    # Get video FPS
    import cv2
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()

    # --- PHASE 2: VLM Annotation ---
    print("\n" + "="*70)
    print("PHASE 2: VLM ANNOTATION")
    print("="*70)

    try:
        # Initialize VLM annotator
        annotator = VLMAnnotator(
            model_name=vlm_model,
            device="cuda" if torch.cuda.is_available() else "cpu"
        )

        # Annotate leaf nodes
        annotations = annotator.annotate_leaf_nodes(
            scene_trees=scene_trees,
            clips_dir=output_dir,
            fps=fps,
            output_file=f"{output_dir}/vlm_annotations.json",
            annotate_all=annotate_all_leaves
        )

        print(f"\n[INFO] Annotated {len(annotations)} leaf nodes")

        # Clean up VLM model to free GPU memory
        annotator.cleanup()

    except Exception as e:
        print(f"[ERROR] VLM annotation failed: {e}")
        print("Continuing without VLM annotations...")

    # --- PHASE 3: Generate Hierarchical Description ---
    print("\n" + "="*70)
    print("PHASE 3: HIERARCHICAL DESCRIPTION GENERATION")
    print("="*70)

    full_description = generate_full_video_description(
        scene_trees=scene_trees,
        fps=fps,
        output_file=f"{output_dir}/hierarchical_description.txt"
    )

    # Print a preview
    print("\n" + "="*70)
    print("DESCRIPTION PREVIEW (first 1000 chars)")
    print("="*70)
    print(full_description[:1000])
    if len(full_description) > 1000:
        print(f"\n... ({len(full_description) - 1000} more characters)")

    print("\n" + "="*70)
    print("PIPELINE COMPLETE!")
    print("="*70)
    print(f"Outputs saved to: {output_dir}/")
    print(f"  - Video clips: {output_dir}/scene_XXX/")
    print(f"  - VLM annotations: {output_dir}/vlm_annotations.json")
    print(f"  - Full description: {output_dir}/hierarchical_description.txt")
    print(f"  - Visualizations: {output_dir}/*.png")
    print(f"  - Reports: {output_dir}/*.csv, *.txt")

    return scene_trees, annotations, full_description


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="OP-HTD Pipeline with VLM Annotation")
    parser.add_argument("video", help="Path to input video file")
    parser.add_argument("--d-min", type=float, default=3.0,
                       help="Minimum leaf duration in seconds (default: 3.0)")
    parser.add_argument("--threshold", type=float, default=100.0,
                       help="Variance threshold for complexity (default: 100.0)")
    parser.add_argument("--vlm-model", type=str, default="Qwen/Qwen2-VL-2B-Instruct",
                       choices=["Qwen/Qwen2-VL-2B-Instruct", "Qwen/Qwen2-VL-7B-Instruct"],
                       help="Qwen2-VL model to use (default: 2B)")
    parser.add_argument("--annotate-all", action="store_true",
                       help="Annotate all leaves (not just complex ones)")
    parser.add_argument("--output-dir", type=str, default="out_clips",
                       help="Output directory (default: out_clips)")

    args = parser.parse_args()

    main_with_vlm(
        video_path=args.video,
        d_min=args.d_min,
        threshold_tau=args.threshold,
        vlm_model=args.vlm_model,
        annotate_all_leaves=args.annotate_all,
        output_dir=args.output_dir
    )
