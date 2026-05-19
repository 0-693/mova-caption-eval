#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
API 连通性测试 - 验证 INF_API_KEY / INF_API_BASE 是否可用
用法: cd omni-eval-pipeline && python3 scripts/test_api.py
"""

import os
import sys
import asyncio

# 确保能导入 core
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.api_client import (
    API_KEY,
    API_BASE,
    BASE_URLS,
    _get_chat_url,
    call_api,
    safe_json_loads,
)
import aiohttp


async def _test():
    print("=" * 50)
    print("API 配置:")
    print(f"  INF_API_KEY: {'已设置' if API_KEY else '未设置'} ({len(API_KEY)} 字符)")
    print(f"  INF_API_BASE: {API_BASE or '多端点负载均衡'}")
    if not API_BASE:
        print(f"  可用端点: {len(BASE_URLS)} 个")
    print("=" * 50)

    if not API_KEY:
        print("❌ 错误: 请设置 INF_API_KEY 环境变量")
        return 1

    msg = [
        {"role": "system", "content": "你是一个助手，只回复 JSON。"},
        {"role": "user", "content": "请回复 {\"ok\": true, \"msg\": \"test\"}"},
    ]

    try:
        async with aiohttp.ClientSession() as session:
            content = await call_api(msg, session, retries=2, max_tokens=64)
        data = safe_json_loads(content)
        if data and data.get("ok"):
            print("✅ API 调用成功")
            return 0
        print(f"⚠️ API 返回非常规格式: {content[:200]}")
        return 0
    except Exception as e:
        print(f"❌ API 调用失败: {e}")
        if "401" in str(e) or "403" in str(e):
            print("  提示: 认证失败，请检查 INF_API_KEY 是否有效、是否过期")
            print("  可尝试: export INF_API_BASE=https://dckhjkhmh59ecakqkjjpjdge9mbadbbe.openapi-qb-ai.sii.edu.cn/v1")
        return 1


if __name__ == "__main__":
    sys.exit(asyncio.run(_test()))
