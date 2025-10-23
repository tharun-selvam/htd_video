#!/usr/bin/env python3
"""
VQA Benchmark Evaluation Script for HD-EPIC Dataset

This script helps evaluate VLM (Vision Language Model) performance on the
HD-EPIC VQA benchmark for Participant 1 videos.
"""

import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
import random

@dataclass
class VQAQuestion:
    """Represents a single VQA question"""
    question_id: str
    category: str
    video_ids: List[str]
    video_clips: List[Dict]
    question: str
    choices: List[str]
    correct_idx: int
    others: Optional[Dict] = None

class VQAEvaluator:
    """VQA Benchmark Evaluator"""

    def __init__(self, vqa_data_dir: str = "vqa_p01"):
        self.vqa_data_dir = Path(vqa_data_dir)
        self.questions = {}
        self.load_questions()

    def load_questions(self):
        """Load all P01 VQA questions"""
        combined_file = self.vqa_data_dir / "p01_all_questions.json"

        if combined_file.exists():
            with open(combined_file, 'r') as f:
                data = json.load(f)

            for q_id, q_data in data.items():
                # Extract video information
                video_ids = []
                video_clips = []

                if 'inputs' in q_data:
                    for input_key, input_val in q_data['inputs'].items():
                        if isinstance(input_val, dict) and 'id' in input_val:
                            video_ids.append(input_val['id'])
                            video_clips.append({
                                'video_id': input_val['id'],
                                'start_time': input_val.get('start_time'),
                                'end_time': input_val.get('end_time'),
                                'bbox': input_val.get('bbox')
                            })

                self.questions[q_id] = VQAQuestion(
                    question_id=q_id,
                    category=q_data.get('category', 'unknown'),
                    video_ids=video_ids,
                    video_clips=video_clips,
                    question=q_data['question'],
                    choices=q_data['choices'],
                    correct_idx=q_data['correct_idx'],
                    others=q_data.get('others')
                )

        print(f"Loaded {len(self.questions)} VQA questions for P01")

    def get_questions_by_category(self, category: str) -> List[VQAQuestion]:
        """Get all questions for a specific category"""
        return [q for q in self.questions.values() if q.category == category]

    def get_random_questions(self, n: int = 10, category: Optional[str] = None) -> List[VQAQuestion]:
        """Get random sample of questions"""
        if category:
            pool = self.get_questions_by_category(category)
        else:
            pool = list(self.questions.values())

        return random.sample(pool, min(n, len(pool)))

    def format_question_for_vlm(self, question: VQAQuestion, video_dir: str = "") -> Dict:
        """Format a question for VLM input"""
        return {
            'question_id': question.question_id,
            'category': question.category,
            'video_clips': [
                {
                    'video_path': os.path.join(video_dir, clip['video_id'] + '.mp4') if video_dir else clip['video_id'] + '.mp4',
                    'start_time': clip['start_time'],
                    'end_time': clip['end_time'],
                    'bbox': clip.get('bbox')
                }
                for clip in question.video_clips
            ],
            'question': question.question,
            'choices': {i: choice for i, choice in enumerate(question.choices)},
            'correct_answer': question.choices[question.correct_idx]
        }

    def evaluate_answers(self, predictions: Dict[str, int]) -> Dict:
        """
        Evaluate predictions against ground truth

        Args:
            predictions: Dict mapping question_id to predicted choice index

        Returns:
            Dict with evaluation metrics
        """
        correct = 0
        total = 0
        category_stats = {}

        for q_id, pred_idx in predictions.items():
            if q_id not in self.questions:
                continue

            question = self.questions[q_id]
            total += 1

            # Check if correct
            is_correct = (pred_idx == question.correct_idx)
            if is_correct:
                correct += 1

            # Track by category
            cat = question.category
            if cat not in category_stats:
                category_stats[cat] = {'correct': 0, 'total': 0}
            category_stats[cat]['total'] += 1
            if is_correct:
                category_stats[cat]['correct'] += 1

        # Calculate accuracies
        overall_acc = correct / total if total > 0 else 0

        category_accs = {}
        for cat, stats in category_stats.items():
            category_accs[cat] = stats['correct'] / stats['total'] if stats['total'] > 0 else 0

        return {
            'overall_accuracy': overall_acc,
            'correct': correct,
            'total': total,
            'category_accuracies': category_accs,
            'category_stats': category_stats
        }

    def export_for_annotation(self, output_file: str, sample_size: Optional[int] = None,
                             category: Optional[str] = None):
        """Export questions in a format suitable for VLM annotation"""
        if sample_size:
            questions = self.get_random_questions(sample_size, category)
        elif category:
            questions = self.get_questions_by_category(category)
        else:
            questions = list(self.questions.values())

        export_data = []
        for q in questions:
            export_data.append({
                'question_id': q.question_id,
                'category': q.category,
                'video_clips': q.video_clips,
                'question': q.question,
                'choices': q.choices,
                'correct_idx': q.correct_idx
            })

        with open(output_file, 'w') as f:
            json.dump(export_data, f, indent=2)

        print(f"Exported {len(export_data)} questions to {output_file}")

    def get_statistics(self) -> Dict:
        """Get overall statistics about the benchmark"""
        category_counts = {}
        for q in self.questions.values():
            cat = q.category
            category_counts[cat] = category_counts.get(cat, 0) + 1

        return {
            'total_questions': len(self.questions),
            'categories': list(category_counts.keys()),
            'questions_per_category': category_counts
        }


def main():
    """Example usage"""
    evaluator = VQAEvaluator()

    # Print statistics
    print("\n" + "=" * 70)
    print("VQA BENCHMARK STATISTICS FOR PARTICIPANT 1")
    print("=" * 70)

    stats = evaluator.get_statistics()
    print(f"\nTotal Questions: {stats['total_questions']}")
    print(f"\nQuestions per Category:")
    for cat, count in sorted(stats['questions_per_category'].items(), key=lambda x: -x[1]):
        print(f"  {cat:<50} {count:>5}")

    # Example: Export sample questions for each major category
    print("\n" + "=" * 70)
    print("EXPORTING SAMPLE QUESTIONS")
    print("=" * 70)

    major_categories = [
        'fine_grained_action_recognition',
        'fine_grained_action_localization',
        'fine_grained_how_recognition',
        'gaze_gaze_estimation',
        'object_motion_object_movement_itinerary'
    ]

    for cat in major_categories:
        questions = evaluator.get_questions_by_category(cat)
        if questions:
            output_file = f"vqa_p01/sample_{cat}.json"
            sample_size = min(10, len(questions))
            evaluator.export_for_annotation(output_file, sample_size=sample_size, category=cat)

    # Example: Show a sample question
    print("\n" + "=" * 70)
    print("SAMPLE QUESTION")
    print("=" * 70)

    sample_q = evaluator.get_random_questions(1)[0]
    print(f"\nQuestion ID: {sample_q.question_id}")
    print(f"Category: {sample_q.category}")
    print(f"Video Clips: {sample_q.video_clips[0]['video_id']}")
    print(f"  Start: {sample_q.video_clips[0]['start_time']}")
    print(f"  End: {sample_q.video_clips[0]['end_time']}")
    print(f"\nQuestion: {sample_q.question}")
    print(f"\nChoices:")
    for i, choice in enumerate(sample_q.choices):
        marker = "✓" if i == sample_q.correct_idx else " "
        print(f"  [{i}] {marker} {choice}")

    # Example evaluation (with dummy predictions)
    print("\n" + "=" * 70)
    print("EXAMPLE EVALUATION (Random Baseline)")
    print("=" * 70)

    # Simulate random predictions
    random_predictions = {
        q_id: random.randint(0, 4)
        for q_id in list(evaluator.questions.keys())[:100]
    }

    results = evaluator.evaluate_answers(random_predictions)
    print(f"\nOverall Accuracy: {results['overall_accuracy']:.2%}")
    print(f"Correct: {results['correct']}/{results['total']}")

    print("\nTop 5 Category Accuracies:")
    sorted_cats = sorted(results['category_accuracies'].items(),
                        key=lambda x: -x[1])[:5]
    for cat, acc in sorted_cats:
        count = results['category_stats'][cat]['total']
        print(f"  {cat:<50} {acc:.2%} ({count} questions)")


if __name__ == "__main__":
    main()
