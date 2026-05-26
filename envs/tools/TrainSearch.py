import sys
import os

# 添加项目根目录到 Python 路径
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(os.path.dirname(current_dir))
sys.path.insert(0, project_root)
sys.path.insert(0, os.path.join(project_root, 'tools'))

from tools.trains.apis import Trains
from mcp.server.fastmcp import FastMCP
import pandas as pd
from format_utils import format_dataframe_to_readable_string

mcp = FastMCP("LocalServer")
train_tool = Trains()

@mcp.tool()
def TrainSearch(origin: str, destination: str, n: int = 5) -> str:
    """
    火车信息检索工具。

    Args:
        origin: 出发城市 - 您要从哪个城市出发
        destination: 目的城市 - 您要到达的城市
        n: 返回结果的最大数量（可选，默认值：5）

    Returns:
        str: 格式化的火车票搜索结果表格
        
    Examples:
        search_train("北京", "上海", 3) 将获取从北京到上海的最多3个火车选项
    """
    results = train_tool.run(origin=origin, destination=destination, n=n)
    return format_dataframe_to_readable_string(results, f"{origin} → {destination} 火车搜索结果")

if __name__ == "__main__":
    print("\n启动MCP服务:")
    mcp.run(transport='stdio')
