import sys
import os

# 添加项目根目录到 Python 路径
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(os.path.dirname(current_dir))
sys.path.insert(0, project_root)
sys.path.insert(0, os.path.join(project_root, 'tools'))

from tools.accommodations.apis import Accommodations
from mcp.server.fastmcp import FastMCP
import pandas as pd
from format_utils import format_dataframe_to_readable_string

mcp = FastMCP("LocalServer")
accommodation_tool = Accommodations()

@mcp.tool()
def AccommodationSearch(city: str, n: int = 5, preferences: dict = None) -> str:
    """
    在您想要的城市发现住宿选择，支持偏好过滤。

    Args:
        city: 城市 - 您寻找住宿的城市名称
        n: 返回结果的最大数量（可选，默认值：5）
        preferences: 酒店偏好设置（可选），格式为 {"偏好类型": ["选项1", "选项2"]}
            - 星级要求：["三星级/舒适", "二星级及以下/经济", "五星级/豪华", "四星级/高档", "城市民宿"]
            - 必备设施：["停车场", "健身房", "免费WiFi", "游泳池", "独立卫浴", "餐厅"]

    Returns:
        str: 格式化的住宿搜索结果表格
        
    Examples:
        search_accommodation("北京", 3) 将在北京提供最多3个酒店选项
        search_accommodation("北京", 3, {"星级要求": ["五星级/豪华"], "必备设施": ["免费WiFi", "停车场"]}) 将获取五星级且有WiFi和停车场的酒店
    """
    results = accommodation_tool.run(city=city, n=n, preferences=preferences)
    return format_dataframe_to_readable_string(results, f"{city} 住宿搜索结果")

if __name__ == "__main__":
    print("\n启动MCP服务:")
    mcp.run(transport='stdio')
