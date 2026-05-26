#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
娱乐搜索工具

这个工具用于搜索城市中的娱乐场所，包括电影院、KTV、游戏厅、酒吧等娱乐设施。

参数:
- city (str): 城市名称，如"北京"、"上海"等
- n (int): 返回结果数量，默认为5

偏好选项:
- 不支持偏好过滤

使用示例:
- 搜索北京的娱乐场所: {"city": "北京", "n": 5}

返回值:
- 包含娱乐场所信息的DataFrame，包括名称、类型、地址、评分等
"""

import sys
import os
import pandas as pd
from mcp.server.fastmcp import FastMCP

# 添加项目根目录到 Python 路径
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(os.path.dirname(current_dir))
sys.path.insert(0, project_root)

from tools.entertainment.apis import Entertainment
from envs.tools.format_utils import format_dataframe_to_readable_string

mcp = FastMCP("LocalServer")
entertainment_tool = Entertainment()

@mcp.tool()
def EntertainmentSearch(city: str, n: int = 5, preferences: dict = None) -> str:
    """
    在您想要的城市发现娱乐选择，支持偏好过滤。

    Args:
        city: 城市 - 您寻找娱乐场所的城市名称
        n: 返回结果的最大数量（可选，默认值：5）
        preferences: 偏好设置（可选），格式为 {"偏好类型": ["选项1", "选项2"]}
            - 类型: ["KTV", "电影院", "酒吧", "游戏厅"]
            
    Returns:
        str: 格式化的娱乐场所搜索结果表格
        
    Examples:
        search_entertainment("北京", 3)
        search_entertainment("上海", 5, {"类型": ["电影院"]})
    """
    # 注意：原始API不支持偏好，这里的preferences参数是为未来扩展保留的
    results = entertainment_tool.run(city=city, n=n)
    
    if isinstance(results, str):
        return results
    return format_dataframe_to_readable_string(results, f"{city} 娱乐场所搜索结果")

if __name__ == "__main__":
    mcp.run(transport='stdio') 