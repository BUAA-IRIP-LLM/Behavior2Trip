"""
格式化工具模块 - 将DataFrame转换为易读的字符串格式
"""

import pandas as pd
from typing import Union


def format_dataframe_to_readable_string(df: Union[pd.DataFrame, str], title: str = "搜索结果") -> str:
    """
    将DataFrame格式化为易读的字符串表格
    
    Args:
        df: DataFrame或字符串结果
        title: 表格标题
        
    Returns:
        str: 格式化后的易读字符串
    """
    if isinstance(df, str):
        return df
        
    if not isinstance(df, pd.DataFrame):
        return str(df)
        
    if df.empty:
        return "暂无搜索结果"
    
    # 设置显示选项
    pd.set_option('display.max_columns', None)
    pd.set_option('display.width', None)
    pd.set_option('display.max_colwidth', 30)
    pd.set_option('display.unicode.east_asian_width', True)
    
    # 创建格式化的字符串
    result_lines = []
    result_lines.append("=" * 80)
    result_lines.append(f"{title} (共找到 {len(df)} 条记录)")
    result_lines.append("=" * 80)
    
    # 将DataFrame转换为字符串，使用更好的格式
    df_string = df.to_string(
        index=True,
        index_names=False,
        max_cols=None,
        max_colwidth=30,
        justify='left'
    )
    
    result_lines.append(df_string)
    result_lines.append("=" * 80)
    
    return "\n".join(result_lines)


def format_simple_dataframe(df: Union[pd.DataFrame, str]) -> str:
    """
    简单格式化DataFrame，不添加标题和边框
    
    Args:
        df: DataFrame或字符串结果
        
    Returns:
        str: 格式化后的字符串
    """
    if isinstance(df, str):
        return df
        
    if not isinstance(df, pd.DataFrame):
        return str(df)
        
    if df.empty:
        return "暂无搜索结果"
    
    # 设置显示选项
    pd.set_option('display.max_columns', None)
    pd.set_option('display.width', None)
    pd.set_option('display.max_colwidth', 25)
    pd.set_option('display.unicode.east_asian_width', True)
    
    return df.to_string(
        index=True,
        index_names=False,
        max_cols=None,
        max_colwidth=25,
        justify='left'
    ) 