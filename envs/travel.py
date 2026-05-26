import re
import json
import string
import random
from .base import Env
from evaluation.travel_plan_evaluator_modular import ModularTravelPlanEvaluator


class TravelEnv(Env):
    def __init__(self, config):
        super().__init__(config)
        self.use_verify_tool = False
        self.evaluator = ModularTravelPlanEvaluator()

    # NOTE: Add your reward calculation rules here!
    def _compute_score_with_rules(self, data, tokenizer, if_val=False):
        scores = []
        non_tensor_batch = data.non_tensor_batch
        for i, data_item in enumerate(data):
            # 1. Initialize rewards and penalty
            answer_reward = 0.0
            penalty = 0.0

            # 2. Apply action penalty: -1 if any tool or memory call returned an error, 0 otherwise
            has_error = non_tensor_batch.get('has_action_error')
            if has_error is not None and has_error[i]:
                penalty = -1.0

            # 3. Extract and parse the answer
            # breakpoint()
            processed_data = self._process_data(data_item=data_item, tokenizer=tokenizer)
            response_str = processed_data['response_str']
            reward_info = processed_data['reward_info']
            persona_info = eval(reward_info['persona'])
            query_info = eval(reward_info['query_info'])
            query_info['persona'] = persona_info

            plan_data = None
            match = re.search(r'<answer>(.*?)</answer>', response_str, re.DOTALL)
            if match:
                try:
                    # The extracted content might have leading/trailing whitespaces
                    plan_data = json.loads(match.group(1).strip())
                except json.JSONDecodeError:
                    plan_data = None

            # 4. Evaluate the travel plan if successfully parsed
            if plan_data:
                # Format check acts as a gate: only if valid do we score constraints
                format_result = self.evaluator.format_validator.validate(plan_data)
                if format_result.get("是否有效"):
                    # Format passed; evaluate constraint satisfaction rate
                    full_eval_result = self.evaluator.evaluate_plan(plan_data, query_info)
                    overall_score_info = full_eval_result.get("总体评分", {})
                    answer_reward = overall_score_info.get("通过率", 0.0)

            # 5. Compute final score
            final_score = answer_reward + penalty
            scores.append([final_score])

        return scores
