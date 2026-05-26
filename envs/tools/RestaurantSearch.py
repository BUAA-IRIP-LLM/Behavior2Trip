import sys
import os

# 添加项目根目录到 Python 路径
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(os.path.dirname(current_dir))
sys.path.insert(0, project_root)
sys.path.insert(0, os.path.join(project_root, 'tools'))

from tools.restaurants.apis import Restaurants
from mcp.server.fastmcp import FastMCP
import pandas as pd
from format_utils import format_dataframe_to_readable_string

mcp = FastMCP("LocalServer")
restaurant_tool = Restaurants()

@mcp.tool()
def RestaurantSearch(city: str, n: int = 5, preferences: dict = None) -> str:
    """
    探索您选择城市的餐饮选择，支持偏好过滤。

    Args:
        city: 城市 - 您寻找餐厅的城市名称
        n: 返回结果的最大数量（可选，默认值：5）
        preferences: 餐厅偏好设置（可选），格式为 {"偏好类型": ["选项1", "选项2"]}
            - 偏好菜系：["东北菜", "东南亚菜", "其他餐饮", "北京菜", "小吃快餐", "川菜", "新疆菜", "日本菜", "本帮江浙菜", "湘菜", "火锅", "烧烤", "特色菜", "粤菜", "自助餐", "西餐", "面包甜点", "韩国菜", "饮品店", "鱼鲜海鲜"]
            - 价格水平：["节约 (人均30-80元)", "适中 (人均80-150元)", "丰富 (人均150-300元)", "奢华 (人均300-500元)", "超奢华 (人均500元以上)"]
            - 用餐环境：["安静", "家庭友好", "热闹", "特色装修", "观景"]

    Returns:
        str: 格式化的餐厅搜索结果表格
        
    Examples:
        search_restaurant("北京", 3) 将显示北京的最多3家餐厅
        search_restaurant("北京", 3, {"偏好菜系": ["川菜"], "价格水平": ["适中 (人均80-150元)"]}) 将获取价格适中的川菜餐厅
    """
    results = restaurant_tool.run(city=city, n=n, preferences=preferences)
    return format_dataframe_to_readable_string(results, f"{city} 餐厅搜索结果")

if __name__ == "__main__":
    print("\n启动MCP服务:")
    mcp.run(transport='stdio')
