#!/usr/bin/env python3
"""
VLM Annotation Module for OP-HTD Pipeline using Qwen2-VL

This module handles VLM (Vision Language Model) annotation of leaf nodes
and bottom-up concatenation of descriptions through the tree hierarchy.

Uses Qwen2-VL open source model for video understanding.
"""

import os
import json
import torch
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from _htd_tree import TreeNode
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info


class VLMAnnotator:
    """Handles VLM annotation of video clips using Qwen2-VL"""

    def __init__(self, model_name: str = "Qwen/Qwen2-VL-2B-Instruct", device: str = "cuda"):
        """
        Initialize VLM annotator with Qwen2-VL

        Args:
            model_name: HuggingFace model name (default: 2B model for 6GB VRAM)
                       Options: "Qwen/Qwen2-VL-2B-Instruct" (lighter, ~4GB)
                               "Qwen/Qwen2-VL-7B-Instruct" (better quality, ~14GB)
            device: Device to run on ('cuda' or 'cpu')
        """
        self.device = device if torch.cuda.is_available() else "cpu"
        self.model_name = model_name

        print(f"[INFO] Loading Qwen2-VL model: {model_name}")
        print(f"[INFO] Device: {self.device}")

        if self.device == "cuda":
            # Check available VRAM
            gpu_mem = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            print(f"[INFO] Available GPU memory: {gpu_mem:.2f} GB")

            if "7B" in model_name and gpu_mem < 12:
                print("[WARNING] 7B model may require more VRAM. Consider using 2B model.")

        # Load model with appropriate settings for 6GB VRAM
        self.model = Qwen2VLForConditionalGeneration.from_pretrained(
            model_name,
            torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
            device_map="auto" if self.device == "cuda" else "cpu",
            low_cpu_mem_usage=True,
        )

        self.processor = AutoProcessor.from_pretrained(model_name)

        print(f"[INFO] Qwen2-VL model loaded successfully")

    def annotate_video_clip(self, video_path: str, leaf_node: TreeNode, fps: float) -> str:
        """
        Annotate a single video clip using Qwen2-VL

        Args:
            video_path: Path to the video clip file
            leaf_node: TreeNode representing the leaf
            fps: Frames per second

        Returns:
            Detailed description of the video clip
        """
        if not os.path.exists(video_path):
            return f"[ERROR: Video file not found: {video_path}]"

        try:
            duration = leaf_node.get_duration_seconds(fps)

            # Create prompt for detailed annotation
            prompt = f"""Describe this {duration:.2f} second egocentric video clip in detail.

This is from a cooking/kitchen activity. Describe:
1. The main action(s) being performed
2. Objects being manipulated or interacted with
3. The spatial context (what's visible)
4. Any state changes that occur
5. Fine-grained details about how actions are performed

Be specific and detailed. Focus on observable actions and objects."""

            # Prepare messages for Qwen2-VL
            messages = [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "video",
                            "video": video_path,
                            "fps": 1.0,  # Sample 1 frame per second for efficiency
                        },
                        {"type": "text", "text": prompt},
                    ],
                }
            ]

            # Process inputs
            text = self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )

            image_inputs, video_inputs = process_vision_info(messages)

            inputs = self.processor(
                text=[text],
                images=image_inputs,
                videos=video_inputs,
                padding=True,
                return_tensors="pt",
            )

            inputs = inputs.to(self.device)

            # Generate description
            with torch.no_grad():
                generated_ids = self.model.generate(
                    **inputs,
                    max_new_tokens=512,
                    do_sample=False,  # Deterministic for consistency
                )

            generated_ids_trimmed = [
                out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
            ]

            description = self.processor.batch_decode(
                generated_ids_trimmed,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False
            )[0]

            print(f"    -> VLM annotation completed for {leaf_node.node_id}")

            # Clear GPU cache after each annotation
            if self.device == "cuda":
                torch.cuda.empty_cache()

            return description.strip()

        except Exception as e:
            error_msg = f"[ERROR during VLM annotation: {str(e)}]"
            print(f"    -> {error_msg}")

            # Clear GPU cache on error
            if self.device == "cuda":
                torch.cuda.empty_cache()

            return error_msg

    def annotate_leaf_nodes(self,
                           scene_trees: List[TreeNode],
                           clips_dir: str,
                           fps: float,
                           output_file: Optional[str] = None,
                           annotate_all: bool = False) -> Dict[str, str]:
        """
        Annotate leaf nodes across all scenes

        Args:
            scene_trees: List of tree root nodes for each scene
            clips_dir: Directory containing the video clips
            fps: Frames per second
            output_file: Optional JSON file to save annotations
            annotate_all: If True, annotate all leaves. If False, only complex ones.

        Returns:
            Dict mapping node_id -> description
        """
        print("\n" + "="*70)
        if annotate_all:
            print("VLM ANNOTATION PHASE: Annotating ALL Leaf Nodes")
        else:
            print("VLM ANNOTATION PHASE: Annotating Complex Leaf Nodes Only")
        print("="*70)

        annotations = {}
        total_leaves = 0
        target_leaves = 0
        annotated_count = 0

        for scene_idx, tree_root in enumerate(scene_trees):
            if tree_root is None:
                continue

            scene_num = scene_idx + 1
            print(f"\n[SCENE {scene_num}] Processing leaf nodes...")

            # Collect all leaf nodes
            leaf_nodes = []
            self._collect_leaf_nodes(tree_root, leaf_nodes)
            total_leaves += len(leaf_nodes)

            for leaf in leaf_nodes:
                # Skip simple nodes unless annotate_all is True
                if not annotate_all and not leaf.is_complex:
                    continue

                target_leaves += 1

                # Find the corresponding video clip
                clip_path = self._find_clip_path(clips_dir, scene_num, leaf)

                if clip_path is None:
                    print(f"  -> WARNING: Could not find clip for {leaf.node_id}")
                    annotations[leaf.node_id] = "[ERROR: Video clip not found]"
                    continue

                variance_str = f"V={leaf.variance_score:.2f}" if leaf.variance_score else "V=?"
                complexity_str = "complex" if leaf.is_complex else "simple"
                print(f"  -> Annotating {leaf.node_id} ({complexity_str}, {variance_str})...")

                # Get VLM annotation
                description = self.annotate_video_clip(clip_path, leaf, fps)
                annotations[leaf.node_id] = description

                # Store in the tree node
                leaf.vlm_labels = {"description": description}

                annotated_count += 1

        print("\n" + "="*70)
        print(f"VLM ANNOTATION SUMMARY")
        print("="*70)
        print(f"Total leaf nodes: {total_leaves}")
        print(f"Target nodes: {target_leaves}")
        print(f"Successfully annotated: {annotated_count}")

        # Save annotations to JSON if requested
        if output_file:
            with open(output_file, 'w') as f:
                json.dump(annotations, f, indent=2)
            print(f"Saved annotations to: {output_file}")

        return annotations

    def _collect_leaf_nodes(self, node: TreeNode, leaf_list: List[TreeNode]):
        """Helper to collect all leaf nodes"""
        if node.is_leaf():
            leaf_list.append(node)
        else:
            if node.left_child:
                self._collect_leaf_nodes(node.left_child, leaf_list)
            if node.right_child:
                self._collect_leaf_nodes(node.right_child, leaf_list)

    def _find_clip_path(self, clips_dir: str, scene_num: int, leaf: TreeNode) -> Optional[str]:
        """
        Find the video clip file for a given leaf node

        Args:
            clips_dir: Base directory containing clips
            scene_num: Scene number (1-indexed)
            leaf: TreeNode for the leaf

        Returns:
            Path to the clip file, or None if not found
        """
        scene_dir = os.path.join(clips_dir, f"scene_{scene_num:03d}")

        if not os.path.exists(scene_dir):
            return None

        # Look for a file matching this leaf node
        # Format: {node_id}_frames_{start}-{end}_{complexity}_V{variance}.mp4
        for filename in os.listdir(scene_dir):
            if filename.startswith(leaf.node_id) and filename.endswith(".mp4"):
                return os.path.join(scene_dir, filename)

        return None

    def cleanup(self):
        """Clean up model from GPU memory"""
        del self.model
        del self.processor
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print("[INFO] VLM model cleaned up from memory")


def concatenate_tree_bottom_up(root: TreeNode, fps: float) -> str:
    """
    Perform bottom-up concatenation of descriptions through the tree.

    For leaf nodes: Use VLM description if available, otherwise placeholder
    For internal nodes: Concatenate left and right child descriptions

    Args:
        root: Root of the tree
        fps: Frames per second

    Returns:
        Complete hierarchical description for the entire tree
    """

    def _concatenate_recursive(node: TreeNode, depth: int = 0) -> str:
        """Recursively build descriptions bottom-up"""

        if node.is_leaf():
            # Leaf node: return VLM description or placeholder
            duration = node.get_duration_seconds(fps)

            if node.vlm_labels and "description" in node.vlm_labels:
                description = node.vlm_labels["description"]
                complexity = "complex" if node.is_complex else "simple"
                variance_str = f"V={node.variance_score:.2f}" if node.variance_score else "V=?"
                header = f"[{node.node_id} | {duration:.2f}s | {complexity} | {variance_str}]"
                return f"{header}\n{description}"
            else:
                # Node without VLM annotation
                variance_str = f"V={node.variance_score:.2f}" if node.variance_score else "V=?"
                return f"[{node.node_id} | {duration:.2f}s | simple | {variance_str}]\n(No VLM annotation - simple segment)"

        else:
            # Internal node: concatenate children
            duration = node.get_duration_seconds(fps)
            header = f"[{node.node_id} | {duration:.2f}s | internal node]"

            left_desc = ""
            right_desc = ""

            if node.left_child:
                left_desc = _concatenate_recursive(node.left_child, depth + 1)

            if node.right_child:
                right_desc = _concatenate_recursive(node.right_child, depth + 1)

            # Concatenate with clear separation
            combined = f"{header}\n\n{left_desc}\n\n{right_desc}"
            return combined

    return _concatenate_recursive(root, 0)


def generate_full_video_description(scene_trees: List[TreeNode],
                                    fps: float,
                                    output_file: Optional[str] = None) -> str:
    """
    Generate complete video description by concatenating all scene descriptions

    Args:
        scene_trees: List of tree root nodes for each scene
        fps: Frames per second
        output_file: Optional file to save the description

    Returns:
        Complete hierarchical description of the entire video
    """
    print("\n" + "="*70)
    print("GENERATING HIERARCHICAL VIDEO DESCRIPTION")
    print("="*70)

    full_description = "HIERARCHICAL VIDEO DESCRIPTION (Bottom-Up Concatenation)\n"
    full_description += "="*70 + "\n\n"

    for scene_idx, tree_root in enumerate(scene_trees):
        if tree_root is None:
            continue

        scene_num = scene_idx + 1
        print(f"Processing scene {scene_num}...")

        scene_desc = concatenate_tree_bottom_up(tree_root, fps)

        full_description += f"\n{'='*70}\n"
        full_description += f"SCENE {scene_num}\n"
        full_description += f"{'='*70}\n\n"
        full_description += scene_desc + "\n"

    # Save to file if requested
    if output_file:
        with open(output_file, 'w') as f:
            f.write(full_description)
        print(f"\nSaved full description to: {output_file}")

    return full_description


if __name__ == "__main__":
    print("VLM Annotator Module (Qwen2-VL)")
    print("This module should be imported and used from the main pipeline")
    print("\nUsage:")
    print("  from vlm_annotator import VLMAnnotator, generate_full_video_description")
    print("  annotator = VLMAnnotator(model_name='Qwen/Qwen2-VL-2B-Instruct')")
    print("  annotations = annotator.annotate_leaf_nodes(scene_trees, clips_dir, fps)")
    print("  full_desc = generate_full_video_description(scene_trees, fps)")
    print("  annotator.cleanup()  # Free GPU memory")
