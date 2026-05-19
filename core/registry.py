#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
评测指标注册表 - 支持可插拔的指标注册与获取
"""

from typing import Dict, Type, List

METRICS_REGISTRY: Dict[str, Type] = {}


def register_metric(name: str):
    """装饰器：将指标类注册到 METRICS_REGISTRY"""
    def decorator(cls):
        METRICS_REGISTRY[name] = cls
        return cls
    return decorator


def get_metric(name: str, **init_kwargs):
    """
    根据名称获取指标实例
    
    Args:
        name: 指标注册名
        **init_kwargs: 传递给指标类 __init__ 的参数
        
    Returns:
        指标实例
        
    Raises:
        KeyError: 指标未注册
    """
    if name not in METRICS_REGISTRY:
        raise KeyError(f"未知指标: {name}，已注册: {list(METRICS_REGISTRY.keys())}")
    cls = METRICS_REGISTRY[name]
    return cls(**init_kwargs)


def list_metrics() -> List[str]:
    """返回所有已注册的指标名称"""
    return list(METRICS_REGISTRY.keys())
