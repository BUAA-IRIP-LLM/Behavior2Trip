import sys
import os

# 添加项目根目录到 Python 路径
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(os.path.dirname(current_dir))
sys.path.insert(0, project_root)
sys.path.insert(0, os.path.join(project_root, 'tools'))

from tools.weather.apis import Weather
from mcp.server.fastmcp import FastMCP
import pandas as pd
from format_utils import format_dataframe_to_readable_string

mcp = FastMCP("LocalServer")
weather_tool = Weather()

@mcp.tool()
def WeatherSearch(city: str, date: str = None, n: int = 5) -> str:
    """
    天气信息检索工具，提供特定城市和日期的天气状况。

    Args:
        city: 城市 - 您要查看天气状况的城市名称
        date: 日期 - 天气查询的日期，格式为YYYY-MM-DD（可选）
        n: 返回结果的最大数量（可选，默认值：5）

    Returns:
        str: 格式化的天气信息表格
        
    Examples:
        get_weather("北京", "2022-10-01", 3) 将获取2022年10月1日北京的最多3条天气记录
        get_weather("北京") 将获取北京的天气信息
    """
    results = weather_tool.run(city=city, date=date, n=n)
    title = f"{city} 天气信息" + (f" ({date})" if date else "")
    return format_dataframe_to_readable_string(results, title)

if __name__ == "__main__":
    print("\n启动MCP服务:")
    mcp.run(transport='stdio')
