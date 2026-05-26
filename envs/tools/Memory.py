import json
from typing import Any, Dict, Literal

from mcp.server.fastmcp import FastMCP

MemoryAction = Literal["read", "write"]

mcp = FastMCP("LocalServer")

@mcp.tool()
def Memory(action: MemoryAction, key: str, value: Any = None, memory_state: Dict[str, Any] = None) -> str:
    """
    根据指定的'action'，对当前会话的隔离记忆进行操作。

    Args:
        action (MemoryAction): 要执行的操作，必须是 'read' 或 'write'。
        key (str): 要操作的记忆键。
        value (Any, optional): 当 action 为 'write' 时，需要写入的值。Defaults to None.

    Returns:
        str: 操作结果的JSON字符串。
    """
    if memory_state is None:
        memory_state = {}
    try:
        result = None
        if action == "write":
            if value is None:
                result = {"status": "error", "message": "写入操作需要'value'参数。"}
            else:
                memory_state[key] = value
                result = {"status": "success", "message": f"已为键 '{key}' 保存数据。"}

        elif action == "read":
            if key in memory_state:
                result = {"status": "success", "key": key, "value": memory_state[key]}
            else:
                result = {"status": "error", "message": f"错误：键 '{key}' 不存在。"}

        else:
            result = {"status": "error", "message": f"无效的操作 '{action}'。支持的操作有：'read', 'write'。"}

        return json.dumps(result, ensure_ascii=False, indent=4)

    except Exception as e:
        return json.dumps(
            {"status": "error", "message": str(e)}, ensure_ascii=False, indent=4
        )

if __name__ == "__main__":
    mcp.run(transport='stdio') 