import re
import copy
import json
import json5
import asyncio
import traceback
import inspect
from ast import literal_eval
from omegaconf import OmegaConf
from envs.tool_manager.base_manager import ToolManager
from envs.utils.mcp_manager import MCPManager, BaseTool
from typing import Union, List, Tuple, Optional, Any, Dict
from envs.utils.util import ToolServiceError, DocParserError
from envs.utils.mcp_manager import MCPManager as SSEMCPManager
from qwen_agent.tools import TOOL_REGISTRY, MCPManager, BaseTool
from qwen_agent.llm.schema import ASSISTANT, SYSTEM, USER, FUNCTION, ContentItem


def parse_mcp_tools_config(file_path):
    try:
        with open(file_path, 'r') as f:
            content = f.read()
        data = literal_eval(content)
        return data
    except Exception as e:
        print(f"解析错误: {e}")
        return None


class InProcessMemoryTool(BaseTool):
    """In-process Memory tool.

    Bypasses MCP stdio serialization so write operations persist across
    turns via the memory_state dict reference held by the environment.
    The model sees only 'action', 'key', and 'value'; 'memory_state' is
    injected by the manager and hidden from the tool schema.
    """

    name = 'Memory'
    description = (
        "根据指定的'action'，对当前会话的隔离记忆进行操作。"
        "支持 'read'（读取指定key的值）和 'write'（写入key-value对）两种操作。"
    )
    parameters = {
        'type': 'object',
        'properties': {
            'action': {
                'type': 'string',
                'description': "要执行的操作，必须是 'read' 或 'write'。",
                'enum': ['read', 'write'],
            },
            'key': {
                'type': 'string',
                'description': '要操作的记忆键。',
            },
            'value': {
                'type': 'string',
                'description': "当 action 为 'write' 时，需要写入的值。",
            },
        },
        'required': ['action', 'key'],
    }

    def call(self, params: Union[str, dict], memory_state: dict = None, **kwargs) -> str:
        """Execute a memory read or write directly in the main process.

        memory_state is mutated in-place on write so the caller sees the
        updated state immediately without any serialization round-trip.
        """
        if isinstance(params, str):
            try:
                params = json.loads(params)
            except json.JSONDecodeError:
                return json.dumps(
                    {"status": "error", "message": "params 必须是合法的 JSON 字符串。"},
                    ensure_ascii=False, indent=4,
                )

        if memory_state is None:
            memory_state = {}

        action = params.get('action')
        key = params.get('key')
        value = params.get('value', None)

        try:
            if action == 'write':
                if value is None:
                    result = {"status": "error", "message": "写入操作需要'value'参数。"}
                else:
                    memory_state[key] = value  # in-place — persists to caller
                    result = {"status": "success", "message": f"已为键 '{key}' 保存数据。"}
            elif action == 'read':
                if key in memory_state:
                    result = {"status": "success", "key": key, "value": memory_state[key]}
                else:
                    result = {"status": "error", "message": f"错误：键 '{key}' 不存在。"}
            else:
                result = {
                    "status": "error",
                    "message": f"无效的操作 '{action}'。支持的操作有：'read', 'write'。",
                }
        except Exception as e:
            result = {"status": "error", "message": str(e)}

        return json.dumps(result, ensure_ascii=False, indent=4)


class QwenManager(ToolManager):
    def __init__(self, verl_config):
        if isinstance(verl_config, dict):
            verl_config = OmegaConf.create(verl_config)
        super().__init__(verl_config)
        self.functions = []
        self.generate_cfg = {
            'fncall_prompt_type': 'nous',
            'function_choice': 'auto',
            'parallel_function_calls': False,
            'lang': 'en',
            'max_input_tokens': 10000,
        }

    def get_tool(self, name_or_short_name: str):
        name_or_short_name = str(name_or_short_name)
        return self.tool_map.get(name_or_short_name, None)

    @property
    def all_tools(self):
        return self.tool_map

    def _build_tools(self):
        config_path = self.verl_config.config_path
        function_list = parse_mcp_tools_config(config_path)

        if function_list:
            for tool in function_list:
                self._init_tool(tool)

        # Register the in-process Memory tool, overriding any MCP-based Memory
        # entry that might have been loaded from the config.  This must run after
        # MCP tools are loaded so the in-process version always wins.
        self.tool_map['Memory'] = InProcessMemoryTool()

        self.functions = [func.function for func in self.tool_map.values()]

    async def execute_all_tools(
        self,
        actions,
        tool_list,
        batch_memory_states=None,
        batch_tool_counts=None,
        batch_memory_counts=None,
        batch_has_action_error=None,
    ):
        tasks = []
        if batch_memory_states is None:
            batch_memory_states = [None] * len(actions)
        if batch_tool_counts is None:
            batch_tool_counts = [0] * len(actions)
        if batch_memory_counts is None:
            batch_memory_counts = [0] * len(actions)
        if batch_has_action_error is None:
            batch_has_action_error = [0] * len(actions)

        for i, (temp_action, temp_tool_list) in enumerate(zip(actions, tool_list)):
            tasks.append(self._execute_tool_batch(
                temp_action,
                temp_tool_list,
                batch_memory_states[i],
                batch_tool_counts,
                batch_memory_counts,
                batch_has_action_error,
                i,
            ))

        results = await asyncio.gather(*tasks)
        return results

    async def _execute_tool_batch(
        self,
        action,
        tools,
        memory_state_for_sample=None,
        batch_tool_counts=None,
        batch_memory_counts=None,
        batch_has_action_error=None,
        sample_index=None,
    ):
        async def execute_single_tool(tool):
            tool_instance = self.get_tool(tool["name"])
            args = tool["args"]
            call_succeeded = False

            if tool_instance is not None:
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except Exception:
                        pass

                if type(args) is dict:
                    try:
                        if isinstance(tool_instance, InProcessMemoryTool):
                            # Call directly — memory_state is mutated by reference.
                            tool_result = tool_instance.call(
                                args, memory_state=memory_state_for_sample
                            )
                            # Flag error if the Memory tool itself reports failure.
                            try:
                                resp = json.loads(tool_result)
                                if resp.get('status') == 'error':
                                    if batch_has_action_error is not None and sample_index is not None:
                                        batch_has_action_error[sample_index] = 1
                            except Exception:
                                pass
                        else:
                            # All other tools go through the MCP path.
                            tool_result = await asyncio.to_thread(
                                self._call_tool,
                                tool["name"], json.dumps(args, ensure_ascii=False, indent=4),
                            )

                        result = (
                            f"# Execute the tool {tool['name']} successed\n"
                            f"  - The args are: {args}\n"
                            f"  - The result is:\n{tool_result}"
                        )
                        call_succeeded = True
                    except Exception as e:
                        result = (
                            f"# Execute the tool {tool['name']} failed\n"
                            f"  - The original args are: {args}\n"
                            f"  - Error message:\n{e}"
                        )
                        if batch_has_action_error is not None and sample_index is not None:
                            batch_has_action_error[sample_index] = 1
                elif type(args) is str:
                    result = args
                    if batch_has_action_error is not None and sample_index is not None:
                        batch_has_action_error[sample_index] = 1
                else:
                    result = f'Unexpected type of args: {type(args)} (args: {args})'
                    if batch_has_action_error is not None and sample_index is not None:
                        batch_has_action_error[sample_index] = 1
            else:
                if tool['name'] == '<empty>':
                    result = args
                else:
                    result = f"# Failed to find the tool {tool['name']} in the tool map"
                    if batch_has_action_error is not None and sample_index is not None:
                        batch_has_action_error[sample_index] = 1

            # Update per-sample success counters
            if call_succeeded:
                if isinstance(tool_instance, InProcessMemoryTool):
                    if batch_memory_counts is not None and sample_index is not None:
                        batch_memory_counts[sample_index] += 1
                else:
                    if batch_tool_counts is not None and sample_index is not None:
                        batch_tool_counts[sample_index] += 1
            return result

        if action == 'answer':
            results = {'role': 'assitant', 'content': tools}
        elif action == 'error':
            results = {
                'role': 'assitant',
                'content': f"# Extract the tools failed due to: {tools}",
            }
        elif action == 'actions':
            tasks = [execute_single_tool(temp_tool) for temp_tool in tools]
            tool_results = await asyncio.gather(*tasks)
            results = [{'role': 'tool', 'content': r} for r in tool_results]
        else:
            raise ValueError(f'Unexpected action: {action}')

        return results

    def _call_tool(self, tool_name: str, tool_args: Union[str, dict] = '{}', **kwargs) -> Union[str, List[ContentItem]]:
        if tool_name not in self.tool_map:
            return f'Tool {tool_name} does not exists.'
        tool = self.get_tool(tool_name)
        try:
            tool_result = tool.call(tool_args, **kwargs)
        except (ToolServiceError, DocParserError) as ex:
            raise ex
        except Exception as ex:
            exception_type = type(ex).__name__
            exception_message = str(ex)
            traceback_info = ''.join(traceback.format_tb(ex.__traceback__))
            error_message = (
                f'An error occurred when calling tool `{tool_name}`:\n'
                f'{exception_type}: {exception_message}\n'
                f'Traceback:\n{traceback_info}'
            )
            return error_message

        if isinstance(tool_result, str):
            return tool_result
        else:
            return json.dumps(tool_result, ensure_ascii=False, indent=4)

    def _init_tool(self, tool: Union[str, BaseTool]):
        if isinstance(tool, BaseTool):
            tool_name = tool.name
            self.tool_map[tool_name] = tool
        elif isinstance(tool, dict) and 'mcpServers' in tool:
            print(f'MCP is using {self.verl_config.mcp_mode} mode')
            if self.verl_config.mcp_mode == 'sse':
                tools = SSEMCPManager().initConfig(tool)
            elif self.verl_config.mcp_mode == 'stdio':
                tools = MCPManager().initConfig(tool)
            else:
                raise ValueError(f"Unexpected mcp mode: {self.verl_config.mcp_mode}")

            for tool in tools:
                tool_name = tool.name
                self.tool_map[tool_name] = tool
        else:
            if isinstance(tool, dict):
                tool_name = tool['name']
                tool_cfg = tool
            else:
                tool_name = tool
                tool_cfg = None
            if tool_name not in TOOL_REGISTRY:
                raise ValueError(f'Tool {tool_name} is not registered.')
            self.tool_map[tool_name] = TOOL_REGISTRY[tool_name](tool_cfg)

    def execute_actions(
        self,
        responses: List[str],
        batch_memory_states=None,
        batch_tool_counts=None,
        batch_memory_counts=None,
        batch_has_action_error=None,
    ):
        actions, tools = [], []
        for response in responses:
            temp_action, temp_tool_list = self.parse_response(response_content=response)
            actions.append(temp_action)
            tools.append(temp_tool_list)

        try:
            tool_results = asyncio.run(self.execute_all_tools(
                actions, tools,
                batch_memory_states, batch_tool_counts, batch_memory_counts, batch_has_action_error,
            ))
        except RuntimeError:
            loop = asyncio.get_event_loop()
            tool_results = loop.run_until_complete(self.execute_all_tools(
                actions, tools,
                batch_memory_states, batch_tool_counts, batch_memory_counts, batch_has_action_error,
            ))

        return actions, tools, tool_results

    def parse_response(self, response_content: str) -> Optional[Dict[str, Any]]:
        # B5 fix: check for tool_call FIRST.  A response containing both
        # <tool_call> and <answer> is treated as a tool call so the tool
        # actually executes rather than being silently skipped.
        tools = self.parse_tools(response_content)
        if type(tools) == list:
            return 'actions', tools

        # No tool call — check for the final answer tag.
        if_answer, answer = self.parse_end_flag(response_content)
        if if_answer:
            return 'answer', answer

        # Neither: return the raw response as the answer.
        return 'answer', tools

    def parse_end_flag(self, response_content: str):
        answer = None
        answer_section = re.findall(r'(<answer>.*?</answer>)', response_content, re.DOTALL)
        if len(answer_section) > 0:
            answer = answer_section[-1]
            return True, answer
        else:
            return False, None

    def parse_tools(self, response: str):
        parsed_tools = []
        i = response.find('<tool_call>')
        if i < 0:
            return response

        tool_call_list = response.split('<tool_call>')
        for txt in tool_call_list[1:]:
            if not txt.strip():
                continue

            if '</tool_call>' not in txt:
                parsed_tools.append({"name": '<empty>', "args": "# Extract the tool name failed"})
            else:
                one_tool_call_txt = txt.split('</tool_call>')
                try:
                    if not one_tool_call_txt[0].strip():
                        raise ValueError("Empty tool call content")

                    fn = json5.loads(one_tool_call_txt[0].strip())

                    if type(fn) is not dict or 'name' not in fn or 'arguments' not in fn:
                        raise KeyError("Missing required fields")

                    parsed_tools.append({
                        "name": fn['name'],
                        "args": json.dumps(fn['arguments'], ensure_ascii=False, indent=4),
                    })
                except (IndexError, KeyError, ValueError):
                    parsed_tools.append({"name": "<empty>", "args": "# Extract the tool name failed"})

        return parsed_tools

    def get_prompt(self, input_data, tokenizer, mode='initial', add_generation_prompt=True):
        assert mode in ['initial', 'tool_call', 'assistant_response'], f'Invalid mode: {mode}'
        base_chat = [
            {'role': SYSTEM, 'content': 'base'},
            {'role': USER, 'content': 'base'},
        ]
        base_prompt = tokenizer.apply_chat_template(
            conversation=base_chat,
            tools=[func.function for func in self.tool_map.values()],
            tokenize=False, add_generation_prompt=False,
        )

        if mode == 'initial':
            chat = input_data
            prompt_with_chat_template = tokenizer.apply_chat_template(
                conversation=chat, tokenize=False,
                tools=[func.function for func in self.tool_map.values()],
                add_generation_prompt=add_generation_prompt,
                enable_thinking=self.verl_config.enable_thinking,
            )
        elif mode in ['tool_call', 'assistant_response']:
            role = 'tool' if mode == 'tool_call' else ASSISTANT
            if type(input_data) == str:
                chat = {'role': role, 'content': input_data}
            elif type(input_data) == list:
                chat = input_data
            else:
                raise ValueError(f'Unexpected type of input_data {type(input_data)} ({input_data})')

            temp_prompt_with_chat_template = tokenizer.apply_chat_template(
                conversation=base_chat + chat,
                tools=[func.function for func in self.tool_map.values()],
                tokenize=False, add_generation_prompt=add_generation_prompt,
                enable_thinking=self.verl_config.enable_thinking,
            )
            prompt_with_chat_template = temp_prompt_with_chat_template.replace(base_prompt, '')
        else:
            raise ValueError(f'Invalid mode: {mode}')

        return prompt_with_chat_template
