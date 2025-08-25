import re
import json
from os import path
from src.dataset import Dataset
from src.models.model_base import ModelBase
from src.prompts.prompt_base import PromptBase


class QARunner:
    def __init__(
            self,
            dataset,
            max_case_count=20,
            batch_size=5,
            case_ids=None
        ):

        self.dataset = dataset
        self.batch_size = batch_size

        self.case_ids = case_ids
        if case_ids == None:
            self.case_ids = [str(case_id) for case_id in range(1, max_case_count + 1)]

    def run(self, model: ModelBase, prompt: PromptBase):
        self.generate_responses(model, prompt)
        self.evaluate(model)

    def generate_responses(self, model: ModelBase, prompt: PromptBase):
        cases = [self.dataset.get_case(case_id) for case_id in self.case_ids]

        for start_idx in range(0, len(cases), self.batch_size):
            cur_batch_cases = cases[start_idx:start_idx + self.batch_size]
            print(f'Generating {[case["id"] for case in cur_batch_cases]}')

            generated_prompts = [prompt.generate(case) for case in cur_batch_cases]
            user_prompts = [prompt[1] for prompt in generated_prompts]
            # print(user_prompts[0])

            results = model.generate_response(system_message=generated_prompts[0][0],
                                             user_prompts=user_prompts)
            
            print(results)
            
            for idx, case in enumerate(cur_batch_cases):
                case[f'{model.model_name}_answer'] = results[idx].strip()

    def evaluate(self, model: ModelBase):
        # Initialize accumulators
        total_strict_f1, total_strict_precision, total_strict_recall = 0.0, 0.0, 0.0
        total_lenient_f1, total_lenient_precision, total_lenient_recall = 0.0, 0.0, 0.0
        cases = [self.dataset.get_case(case_id) for case_id in self.case_ids]
        num_cases = len(cases)

        # Iterate over all cases
        for case in cases:
            strict_gold_citations = []
            lenient_gold_citations = []
            # Extract gold citations
            for sent in case['note_excerpt_sentences']['sentence']:
                if sent['relevance'] == 'essential':
                    strict_gold_citations.append(int(sent['id'])+1)
                    lenient_gold_citations.append(int(sent['id'])+1)
                elif sent['relevance'] == 'supplementary':
                    lenient_gold_citations.append(int(sent['id'])+1)
            
            # Extract predicted citations
            answer = case[f'{model.model_name}_answer']
            predicted_citations = re.findall(r'\|([\d,]+)\|', answer)
            predicted_citations = [int(num) for group in predicted_citations for num in group.split(',')]
            predicted_citations = list(set(predicted_citations))
            predicted_citations.sort()
            
            # Compute metrics for current case
            sf, sp, sr = self._compute_metrics(strict_gold_citations, predicted_citations)
            lf, lp, lr = self._compute_metrics(lenient_gold_citations, predicted_citations)
            
            # Accumulate values
            total_strict_f1 += sf
            total_strict_precision += sp
            total_strict_recall += sr

            total_lenient_f1 += lf
            total_lenient_precision += lp
            total_lenient_recall += lr

        # Compute average metrics
        avg_strict_f1 = total_strict_f1 / num_cases
        avg_strict_precision = total_strict_precision / num_cases
        avg_strict_recall = total_strict_recall / num_cases


        avg_lenient_f1 = total_lenient_f1 / num_cases
        avg_lenient_precision = total_lenient_precision / num_cases
        avg_leninet_recall = total_lenient_recall / num_cases

        print(f"Average Strict Precision: {avg_strict_precision:.4f}")
        print(f"Average Strict Recall: {avg_strict_recall:.4f}")
        print(f"Average Strict F1-score: {avg_strict_f1:.4f}")
        print("\n")
        print(f"Average Lenient Precision: {avg_lenient_precision:.4f}")
        print(f"Average Lenient Recall: {avg_leninet_recall:.4f}")
        print(f"Average Lenient F1-score: {avg_lenient_f1:.4f}")

    def _compute_metrics(self, gold, predicted):
        gold_set = set(gold)
        predicted_set = set(predicted)
        
        true_positives = len(gold_set & predicted_set)  # Intersection
        predicted_count = len(predicted_set)
        gold_count = len(gold_set)
        
        precision = true_positives / predicted_count if predicted_count > 0 else 0.0
        recall = true_positives / gold_count if gold_count > 0 else 0.0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
        
        return f1, precision, recall
