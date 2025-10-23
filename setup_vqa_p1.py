#!/usr/bin/env python3
"""
Setup VQA Benchmark for Participant 1 (P01) Videos

This script extracts all VQA questions that involve Participant 1 videos
from the HD-EPIC annotations repository.
"""

import json
import os
from pathlib import Path
from collections import defaultdict

# Paths
ANNOTATIONS_DIR = Path("hd-epic-annotations/vqa-benchmark")
OUTPUT_DIR = Path("vqa_p01")
OUTPUT_DIR.mkdir(exist_ok=True)

def extract_participant_from_video_id(video_id):
    """Extract participant ID from video ID (e.g., 'P01-20240202-110250' -> 'P01')"""
    if video_id and '-' in video_id:
        return video_id.split('-')[0]
    return None

def filter_p01_questions(input_file):
    """Filter questions that involve P01 videos"""
    with open(input_file, 'r') as f:
        data = json.load(f)

    p01_questions = {}

    for q_id, question in data.items():
        # Check all video inputs
        has_p01 = False
        if 'inputs' in question:
            for input_key, input_val in question['inputs'].items():
                if isinstance(input_val, dict) and 'id' in input_val:
                    video_id = input_val['id']
                    participant = extract_participant_from_video_id(video_id)
                    if participant == 'P01':
                        has_p01 = True
                        break

        if has_p01:
            p01_questions[q_id] = question

    return p01_questions

def main():
    # Get all VQA JSON files
    vqa_files = sorted(ANNOTATIONS_DIR.glob("*.json"))

    print(f"Found {len(vqa_files)} VQA benchmark files")
    print("=" * 70)

    # Statistics
    stats = {
        'total_questions': 0,
        'p01_questions': 0,
        'by_category': defaultdict(lambda: {'total': 0, 'p01': 0})
    }

    # Process each VQA file
    for vqa_file in vqa_files:
        category = vqa_file.stem  # filename without extension

        print(f"\nProcessing: {category}")

        with open(vqa_file, 'r') as f:
            data = json.load(f)

        total_count = len(data)
        stats['total_questions'] += total_count
        stats['by_category'][category]['total'] = total_count

        # Filter P01 questions
        p01_questions = filter_p01_questions(vqa_file)
        p01_count = len(p01_questions)
        stats['p01_questions'] += p01_count
        stats['by_category'][category]['p01'] = p01_count

        # Save P01 questions
        output_file = OUTPUT_DIR / f"p01_{category}.json"
        with open(output_file, 'w') as f:
            json.dump(p01_questions, f, indent=2)

        print(f"  Total questions: {total_count}")
        print(f"  P01 questions: {p01_count} ({p01_count/total_count*100:.1f}%)")
        print(f"  Saved to: {output_file}")

    # Print summary
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"Total questions across all categories: {stats['total_questions']}")
    print(f"Total P01 questions: {stats['p01_questions']} ({stats['p01_questions']/stats['total_questions']*100:.1f}%)")
    print("\nBreakdown by category:")
    print(f"{'Category':<50} {'Total':<10} {'P01':<10} {'%':<10}")
    print("-" * 70)

    for category in sorted(stats['by_category'].keys()):
        cat_stats = stats['by_category'][category]
        total = cat_stats['total']
        p01 = cat_stats['p01']
        pct = p01/total*100 if total > 0 else 0
        print(f"{category:<50} {total:<10} {p01:<10} {pct:<10.1f}")

    # Save summary
    summary_file = OUTPUT_DIR / "summary.json"
    with open(summary_file, 'w') as f:
        json.dump({
            'total_questions': stats['total_questions'],
            'p01_questions': stats['p01_questions'],
            'by_category': dict(stats['by_category'])
        }, f, indent=2)

    print(f"\nSummary saved to: {summary_file}")

    # Create a combined P01 file
    combined_file = OUTPUT_DIR / "p01_all_questions.json"
    combined_data = {}
    for json_file in OUTPUT_DIR.glob("p01_*.json"):
        if json_file.name == "p01_all_questions.json":
            continue
        with open(json_file, 'r') as f:
            data = json.load(f)
            category = json_file.stem.replace('p01_', '')
            for q_id, question in data.items():
                question['category'] = category
                combined_data[q_id] = question

    with open(combined_file, 'w') as f:
        json.dump(combined_data, f, indent=2)

    print(f"Combined P01 questions saved to: {combined_file}")

if __name__ == "__main__":
    main()
