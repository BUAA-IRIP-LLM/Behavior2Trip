#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
测试MCP配置是否正确
"""

import ast
import sys
import os

# 添加项目根目录到 Python 路径
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(os.path.dirname(current_dir))
sys.path.insert(0, project_root)

def test_mcp_config():
    """测试MCP配置"""
    print("=" * 60)
    print("🧪 测试MCP配置")
    print("=" * 60)
    
    try:
        # 1. 测试配置文件加载
        print("1. 测试配置文件加载...")
        with open('envs/configs/mcp_tools.pydata', 'r') as f:
            content = f.read()
        
        config = ast.literal_eval(content)
        print(f"✅ 配置文件加载成功，共 {len(config)} 个工具配置")
        
        # 2. 显示工具配置
        print("\n2. 工具配置详情:")
        for i, tool_config in enumerate(config, 1):
            server_name = list(tool_config['mcpServers'].keys())[0]
            server_config = tool_config['mcpServers'][server_name]
            print(f"   工具 {i}: {server_name}")
            print(f"     命令: {server_config['command']}")
            print(f"     参数: {server_config['args']}")
        
        # 3. 测试MCPManager导入
        print("\n3. 测试MCPManager导入...")
        try:
            from envs.utils.mcp_manager import MCPManager
            print("✅ MCPManager导入成功")
        except ImportError as e:
            print(f"❌ MCPManager导入失败: {e}")
            return False
        
        # 4. 测试MCPManager初始化
        print("\n4. 测试MCPManager初始化...")
        try:
            mm = MCPManager()
            print("✅ MCPManager初始化成功")
        except Exception as e:
            print(f"❌ MCPManager初始化失败: {e}")
            return False
        
        # 5. 测试工具配置初始化（逐个测试）
        print("\n5. 测试工具配置初始化...")
        success_count = 0
        
        for i, tool_config in enumerate(config, 1):
            server_name = list(tool_config['mcpServers'].keys())[0]
            print(f"   测试工具 {i}: {server_name}")
            
            try:
                tools = mm.initConfig(tool_config)
                print(f"   ✅ {server_name} 初始化成功，获得 {len(tools)} 个工具")
                success_count += 1
            except Exception as e:
                print(f"   ❌ {server_name} 初始化失败: {e}")
        
        # 输出总结
        print("\n" + "=" * 60)
        print("📊 测试结果总结")
        print("=" * 60)
        
        print(f"总工具配置数: {len(config)}")
        print(f"成功初始化: {success_count}")
        print(f"失败: {len(config) - success_count}")
        print(f"成功率: {success_count/len(config)*100:.1f}%")
        
        if success_count == len(config):
            print(f"\n🎉 所有 {len(config)} 个MCP工具配置都正确！")
            return True
        else:
            print(f"\n⚠️ 有 {len(config) - success_count} 个工具配置需要修复")
            return False
            
    except Exception as e:
        print(f"❌ 测试过程中发生异常: {e}")
        return False

if __name__ == "__main__":
    success = test_mcp_config()
    print("\n" + "=" * 60)
    print("✅ MCP配置测试完成")
    print("=" * 60)
    sys.exit(0 if success else 1) 