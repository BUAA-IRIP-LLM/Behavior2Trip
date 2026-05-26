import pandas as pd
import json
import ast
import os
from typing import List, Dict, Any, Optional


class PreferenceFilter:
    def __init__(self, mapping_file_path=None):
        if mapping_file_path is None:
            # 获取项目根目录的绝对路径
            current_dir = os.path.dirname(os.path.abspath(__file__))
            project_root = os.path.dirname(current_dir)
            mapping_file_path = os.path.join(project_root, "database", "category_mapping.json")
        
        with open(mapping_file_path, 'r', encoding='utf-8') as f:
            self.category_mapping = json.load(f)
    
    def filter_by_preferences(self, data: pd.DataFrame, category: str, preferences: Dict[str, Any]) -> pd.DataFrame:
        """
        根据用户偏好过滤数据
        
        Args:
            data: 要过滤的DataFrame
            category: 类别名称（如"酒店"、"餐饮"、"景点"、"交通"）
            preferences: 用户偏好字典
        
        Returns:
            过滤后的DataFrame
        """
        if category not in self.category_mapping:
            return data
        
        filtered_data = data.copy()
        category_config = self.category_mapping[category]
        
        for pref_key, pref_values in preferences.items():
            if pref_key not in category_config:
                continue
                
            config = category_config[pref_key]
            mapping_type = config.get("type")
            
            if mapping_type == "value_mapping":
                filtered_data = self._filter_by_value_mapping(filtered_data, config, pref_values)
            elif mapping_type == "keyword_search":
                filtered_data = self._filter_by_keyword_search(filtered_data, config, pref_values)
            elif mapping_type == "numerical_binning":
                filtered_data = self._filter_by_numerical_binning(filtered_data, config, pref_values)
        
        return filtered_data
    
    def _filter_by_value_mapping(self, data: pd.DataFrame, config: Dict[str, Any], pref_values: List[str]) -> pd.DataFrame:
        """根据值映射过滤数据"""
        source_column = config["source_column"]
        mapping = config["mapping"]
        default_value = config.get("default")
        
        if source_column not in data.columns:
            return data
        
        # 创建反向映射，从用户偏好到数据库值
        reverse_mapping = {}
        for db_value, user_pref in mapping.items():
            if user_pref not in reverse_mapping:
                reverse_mapping[user_pref] = []
            reverse_mapping[user_pref].append(db_value)
        
        # 收集所有匹配的数据库值
        matching_db_values = []
        for pref_value in pref_values:
            if pref_value in reverse_mapping:
                matching_db_values.extend(reverse_mapping[pref_value])
        
        if matching_db_values:
            return data[data[source_column].isin(matching_db_values)]
        else:
            return data
    
    def _filter_by_keyword_search(self, data: pd.DataFrame, config: Dict[str, Any], pref_values: List[str]) -> pd.DataFrame:
        """根据关键词搜索过滤数据"""
        sources = config["sources"]
        
        # 为每个偏好值创建掩码
        preference_masks = []
        
        for pref_value in pref_values:
            pref_mask = pd.Series([False] * len(data), index=data.index)
            
            for source in sources:
                column = source["column"]
                if column not in data.columns:
                    continue
                
                # 处理value_mappings
                if "value_mappings" in source:
                    value_mappings = source["value_mappings"]
                    for db_value, mapped_pref in value_mappings.items():
                        if mapped_pref == pref_value:
                            pref_mask |= (data[column] == db_value)
                
                # 处理presence_keyword
                if "presence_keyword" in source and source["presence_keyword"] == pref_value:
                    pref_mask |= data[column].notna() & (data[column] != "") & (data[column] != "无")
                
                # 处理keyword_mappings
                if "keyword_mappings" in source:
                    keyword_mappings = source["keyword_mappings"]
                    for keyword, mapped_pref in keyword_mappings.items():
                        if mapped_pref == pref_value:
                            pref_mask |= data[column].astype(str).str.contains(keyword, na=False, case=False)
            
            preference_masks.append(pref_mask)
        
        # 合并所有偏好的掩码（OR操作）
        if preference_masks:
            final_mask = preference_masks[0]
            for mask in preference_masks[1:]:
                final_mask |= mask
            return data[final_mask]
        else:
            return data
    
    def _filter_by_numerical_binning(self, data: pd.DataFrame, config: Dict[str, Any], pref_values: List[str]) -> pd.DataFrame:
        """根据数值分箱过滤数据"""
        source_column = config["source_column"]
        bins = config["bins"]
        labels = config["labels"]
        
        if source_column not in data.columns:
            return data
        
        # 转换价格列为数值
        price_column = pd.to_numeric(data[source_column], errors='coerce')
        
        # 手动实现分箱逻辑，避免pandas.cut的bins/labels长度限制
        mask = pd.Series([False] * len(data), index=data.index)
        
        for pref_value in pref_values:
            if pref_value in labels:
                bin_index = labels.index(pref_value)
                
                if bin_index == 0:
                    # 第一个区间：小于第一个bins值 
                    max_price = bins[0]
                    price_mask = price_column < max_price
                elif bin_index < len(bins) - 1:
                    # 中间区间
                    min_price = bins[bin_index - 1]
                    max_price = bins[bin_index]
                    price_mask = (price_column >= min_price) & (price_column < max_price)
                else:
                    # 最后一个区间：大于等于最后一个有效bins值
                    min_price = bins[bin_index - 1] if bin_index > 0 else 0
                    price_mask = price_column >= min_price
                
                # 过滤掉NaN值
                price_mask = price_mask.fillna(False)
                mask |= price_mask
        
        return data[mask]
    
    def get_available_preferences(self, category: str) -> Dict[str, List[str]]:
        """获取某个类别的所有可用偏好选项"""
        if category not in self.category_mapping:
            return {}
        
        preferences = {}
        category_config = self.category_mapping[category]
        
        for pref_key, config in category_config.items():
            mapping_type = config.get("type")
            
            if mapping_type == "value_mapping":
                # 获取所有用户偏好值
                user_prefs = set(config["mapping"].values())
                if config.get("default"):
                    user_prefs.add(config["default"])
                preferences[pref_key] = sorted(list(user_prefs))
            
            elif mapping_type == "keyword_search":
                # 从sources中提取所有可能的偏好值
                user_prefs = set()
                for source in config["sources"]:
                    if "value_mappings" in source:
                        user_prefs.update(source["value_mappings"].values())
                    if "presence_keyword" in source:
                        user_prefs.add(source["presence_keyword"])
                    if "keyword_mappings" in source:
                        user_prefs.update(source["keyword_mappings"].values())
                preferences[pref_key] = sorted(list(user_prefs))
            
            elif mapping_type == "numerical_binning":
                preferences[pref_key] = config["labels"]
        
        return preferences 