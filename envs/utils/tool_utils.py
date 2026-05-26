import torch
import itertools
import numpy as np
from verl import DataProto
import torch.distributed as dist
from tensordict import TensorDict

with open("scripts/travel_agent_data_preprocess/NEXT_STEP_PROMPT.txt", "r") as f:
    NEXT_STEP_PROMPT = f.read()

class ToolUtils:
    def __init__(self, tokenizer, meta_info, config, env_object):
        self.tokenizer = tokenizer  
        self.final_str = config.stop[-1] if config.stop else ''
        self.max_prompt_length = config.prompt_length
        self.config_response_length = config.response_length
        self.full_batch_states = {}
        
        # New parameter to control history length for generation
        self.keep_history_turns = config.get("keep_history_turns", -1)

        self.pad_token_id = meta_info.get('pad_token_id')
        eos_token_id = meta_info.get('eos_token_id')
        if isinstance(eos_token_id, (list, tuple)):
            self.eos_token_id = eos_token_id[0]
        else:
            self.eos_token_id = eos_token_id
        
        self.meta_info = meta_info
        self.loop_cnt = 0

        self.env_object = env_object
        
    def postprocess_output(self, output: DataProto, step: int):
        '''output: cpu'''
        if self.loop_cnt == 0:
            self.batch_size = output.batch.batch_size[0]
            # full_history will store tuples of (role, tokens) for the entire trajectory
            self.full_history = [[] for _ in range(self.batch_size)]
            self.init_prompt_token = output.batch.get('prompts')
            prompt_length = self.init_prompt_token.shape[-1]
            self.init_attention_mask = output.batch.get('attention_mask')[:,:prompt_length]  

            if output.non_tensor_batch:
                self.full_batch_states = {k: np.copy(v) for k, v in output.non_tensor_batch.items()}

            for idx in range(self.batch_size):
                prompt_token = self.init_prompt_token[idx]
                prompt_token_list = prompt_token[prompt_token != self.pad_token_id].tolist()
                # Assuming the initial prompt contains system and user parts.
                # For simplicity in loss masking, we can treat it as one 'user' block.
                self.full_history[idx].append(('user', prompt_token_list))
        
        batch_idxs = output.meta_info.get('index', list(range(self.batch_size)))

        batch_memory_states = output.non_tensor_batch.get('memory_state')
        batch_tool_counts = output.non_tensor_batch.get('tool_count', None)
        batch_memory_counts = output.non_tensor_batch.get('memory_count', None)
        batch_has_action_error = output.non_tensor_batch.get('has_action_error', None)

        responses_tokens = output.batch.get('responses')
        for i, batch_idx in enumerate(batch_idxs):
            response_token_list = responses_tokens[i][responses_tokens[i] != self.pad_token_id].tolist()
            # Append assistant's response to full history
            self.full_history[batch_idx].append(('assistant', response_token_list))

        responses_str = self.tokenizer.batch_decode(responses_tokens, skip_special_tokens=False)
        responses_str = [response.replace(self.tokenizer.pad_token, '') for response in responses_str]
        
        infos_str, dones, _, _ = self.env_object.step(
            responses=responses_str,
            tokenizer=self.tokenizer,
            batch_memory_states=batch_memory_states,
            batch_tool_counts=batch_tool_counts,
            batch_memory_counts=batch_memory_counts,
            batch_has_action_error=batch_has_action_error,
        )

        if batch_memory_states is not None:
            for i, original_idx in enumerate(batch_idxs):
                self.full_batch_states['memory_state'][original_idx] = batch_memory_states[i]
        if batch_tool_counts is not None:
            for i, original_idx in enumerate(batch_idxs):
                self.full_batch_states['tool_count'][original_idx] = batch_tool_counts[i]
        if batch_memory_counts is not None:
            for i, original_idx in enumerate(batch_idxs):
                self.full_batch_states['memory_count'][original_idx] = batch_memory_counts[i]
        if batch_has_action_error is not None:
            for i, original_idx in enumerate(batch_idxs):
                self.full_batch_states['has_action_error'][original_idx] = batch_has_action_error[i]

        info_tokens = self.tokenizer(infos_str).input_ids
        next_prompt_token = []
        next_sample_idx = []

        for i, batch_idx in enumerate(batch_idxs):
            if not dones[i]:
                info_token_list = info_tokens[i]
                # Append tool's response to full history
                self.full_history[batch_idx].append(('tool', info_token_list))
                next_sample_idx.append(batch_idx)
                
                # Build next prompt based on history control logic
                history_for_prompt = []
                if self.keep_history_turns == -1 or self.loop_cnt < self.keep_history_turns:
                    # Keep full history
                    history_for_prompt = [item[1] for item in self.full_history[batch_idx]]
                else:
                    # Keep initial prompt and recent turns
                    # The first item is the initial user prompt.
                    history_for_prompt.append(self.full_history[batch_idx][0][1])
                    # Get last N turns (1 turn = assistant + tool)
                    turns_to_keep = self.keep_history_turns * 2
                    recent_history = self.full_history[batch_idx][-turns_to_keep:]
                    history_for_prompt.extend([item[1] for item in recent_history])

                prompt_token_list = list(itertools.chain.from_iterable(history_for_prompt))
                next_prompt_token.append(prompt_token_list)
        
        if len(next_prompt_token) == 0:
            return None
        
        max_len = max(len(p) for p in next_prompt_token)
        next_prompt_token_pad = []
        for prompt_token in next_prompt_token:
            token = [self.pad_token_id] * (max_len - len(prompt_token)) + prompt_token
            next_prompt_token_pad.append(token)

        next_input_ids = torch.tensor(next_prompt_token_pad, dtype=torch.int64)
        next_attention_mask = next_input_ids != self.pad_token_id
        position_ids = torch.clip(torch.cumsum(next_attention_mask, dim=-1) - 1, min=0, max=None) * next_attention_mask
        
        slice_len = self.max_prompt_length
        next_batch = TensorDict(
            {
                'input_ids': next_input_ids[:, -slice_len:],
                'position_ids': position_ids[:, -slice_len:],
                'attention_mask': next_attention_mask[:, -slice_len:]
            },
            batch_size=next_input_ids.shape[0]
        )
        raw_prompt_ids = np.empty(len(next_prompt_token), dtype=object)
        raw_prompt_ids[:] = [x[-slice_len:] for x in next_prompt_token]

        next_data = DataProto(batch=next_batch, non_tensor_batch={'raw_prompt_ids': raw_prompt_ids})
        next_data.meta_info.update(self.meta_info)
        next_data.meta_info['index'] = next_sample_idx
        next_data.meta_info['do_sample'] = False

        if batch_memory_states is not None:
            active_mask = [not d for d in dones]
            next_data.non_tensor_batch['memory_state'] = np.array(list(itertools.compress(batch_memory_states, active_mask)), dtype=object)
        if batch_tool_counts is not None:
            active_mask = [not d for d in dones]
            next_data.non_tensor_batch['tool_count'] = np.array(list(itertools.compress(batch_tool_counts, active_mask)))
        if batch_memory_counts is not None:
            active_mask = [not d for d in dones]
            next_data.non_tensor_batch['memory_count'] = np.array(list(itertools.compress(batch_memory_counts, active_mask)))
        if batch_has_action_error is not None:
            active_mask = [not d for d in dones]
            next_data.non_tensor_batch['has_action_error'] = np.array(list(itertools.compress(batch_has_action_error, active_mask)))

        self.loop_cnt += 1
        return next_data

    def compose_final_output(self, step) -> DataProto:
        """Compose final generation output using the full, un-truncated history."""
        
        initial_prompts = []
        responses_list = []
        loss_masks_list = []
        max_response_len = 0

        for idx in range(self.batch_size):
            history = self.full_history[idx]
            
            # The first turn is the initial prompt
            initial_prompt_tokens = history[0][1]
            initial_prompts.append(initial_prompt_tokens)
            
            # The rest is the response trajectory
            response_trajectory = history[1:]
            
            response_tokens = []
            loss_mask = []
            
            for role, tokens in response_trajectory:
                response_tokens.extend(tokens)
                if role == 'assistant':
                    loss_mask.extend([1] * len(tokens))
                else: # 'tool' or other roles
                    loss_mask.extend([0] * len(tokens))
            
            responses_list.append(response_tokens)
            loss_masks_list.append(loss_mask)
            if len(response_tokens) > max_response_len:
                max_response_len = len(response_tokens)
        
        # All-reduce to get max length across all processes
        max_len_tensor = torch.tensor([max_response_len], device=torch.cuda.current_device())
        dist.all_reduce(max_len_tensor, op=dist.ReduceOp.MAX)
        max_len = int(max_len_tensor.item())
        
        # Pad responses and loss masks (right padding)
        padded_responses = []
        padded_loss_masks = []
        for i in range(self.batch_size):
            res_len = len(responses_list[i])
            pad_len = max_len - res_len
            padded_responses.append(responses_list[i] + [self.pad_token_id] * pad_len)
            padded_loss_masks.append(loss_masks_list[i] + [0] * pad_len)

        init_prompt_tensor = self.init_prompt_token
        response_tensor = torch.tensor(padded_responses, dtype=torch.int64)
        loss_mask_tensor = torch.tensor(padded_loss_masks, dtype=torch.float32)

        # Combine for final Tensors
        input_ids = torch.cat([init_prompt_tensor, response_tensor], dim=-1)
        attention_mask = (input_ids != self.pad_token_id).long()
        position_ids = torch.clip(torch.cumsum(attention_mask, dim=-1) - 1, min=0, max=None) * attention_mask
        
        # Loss mask should not cover the initial prompt
        prompt_loss_mask = torch.zeros_like(init_prompt_tensor, dtype=torch.float32)
        final_loss_mask = torch.cat([prompt_loss_mask, loss_mask_tensor], dim=-1)

        final_batch = TensorDict(
            {
                'prompts': init_prompt_tensor,
                'responses': response_tensor,
                'input_ids': input_ids,
                'attention_mask': attention_mask,
                'position_ids': position_ids,
                'loss_mask': final_loss_mask
            },
            batch_size=self.batch_size,
        )  

        final_output = DataProto(batch=final_batch, non_tensor_batch=self.full_batch_states)
        return final_output