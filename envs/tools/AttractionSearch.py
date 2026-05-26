import sys
import os

# 添加项目根目录到 Python 路径
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(os.path.dirname(current_dir))
sys.path.insert(0, project_root)
sys.path.insert(0, os.path.join(project_root, 'tools'))

from tools.attractions.apis import Attractions
from mcp.server.fastmcp import FastMCP
import pandas as pd
from format_utils import format_dataframe_to_readable_string

mcp = FastMCP("LocalServer")
attraction_tool = Attractions()

@mcp.tool()
def AttractionSearch(city: str, n: int = 5, preferences: dict = None) -> str:
    """
    查找您选择城市的景点，支持偏好过滤。

    Args:
        city: 城市 - 您寻找景点的城市名称
        n: 返回结果的最大数量（可选，默认值：5）
        preferences: 景点偏好设置（可选），格式为 {"偏好类型": ["选项1", "选项2"]}
            - 偏好景点类型：["人文古迹", "公园/广场", "其他旅游", "城市观光", "展览馆", "度假景区", "温泉", "游乐园", "滑雪场馆", "现代建筑", "自然景观"]
            - 步行耐受度：["中（3-5公里）", "低（1-3公里）", "高（5公里以上）"]

    Returns:
        str: 格式化的景点搜索结果表格
        
    Examples:
        search_attraction("北京", 3) 将返回北京的最多3个景点
        search_attraction("北京", 3, {"偏好景点类型": ["人文古迹"], "步行耐受度": ["低（1-3公里）"]}) 将获取步行距离短的人文古迹
    """
    results = attraction_tool.run(city=city, n=n, preferences=preferences)
    return format_dataframe_to_readable_string(results, f"{city} 景点搜索结果")

if __name__ == "__main__":
    print("\n启动MCP服务:")
    mcp.run(transport='stdio') 