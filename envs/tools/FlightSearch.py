import sys
import os

# 添加项目根目录到 Python 路径
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(os.path.dirname(current_dir))
sys.path.insert(0, project_root)
sys.path.insert(0, os.path.join(project_root, 'tools'))

from tools.flights.apis import Flights
from mcp.server.fastmcp import FastMCP
import pandas as pd
from format_utils import format_dataframe_to_readable_string

mcp = FastMCP("LocalServer")
flight_tool = Flights()

@mcp.tool()
def FlightSearch(origin: str, destination: str, departure_date: str, n: int = 5, preferences: dict = None) -> str:
    """
    航班信息检索工具，支持偏好过滤。

    Args:
        origin: 出发城市 - 您要从哪个城市出发
        destination: 目的城市 - 您要到达的城市
        departure_date: 日期 - 您的旅行日期，格式为YYYY-MM-DD
        n: 返回结果的最大数量（可选，默认值：5）
        preferences: 航班偏好设置（可选），格式为 {"偏好类型": ["选项1", "选项2"]}
            - 座位等级：["经济舱", "商务舱", "头等舱"]

    Returns:
        str: 格式化的航班搜索结果表格
        
    Examples:
        search_flight("北京", "上海", "2022-10-01", 3) 将获取2022年10月1日从北京到上海的最多3个航班
        search_flight("北京", "上海", "2022-10-01", 3, {"座位等级": ["商务舱"]}) 将获取商务舱航班
    """
    results = flight_tool.run(origin=origin, destination=destination, departure_date=departure_date, n=n, preferences=preferences)
    return format_dataframe_to_readable_string(results, f"{origin} → {destination} 航班搜索结果 ({departure_date})")

if __name__ == "__main__":
    print("\n启动MCP服务:")
    mcp.run(transport='stdio')
