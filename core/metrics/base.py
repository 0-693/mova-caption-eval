#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
评测指标基类

新增 metric 只需:
1. 继承 EvalMetric
2. 实现 eval_single(self, completion, solution, session, **kwargs) -> float | dict
3. 用 @register_metric("name") 装饰

eval_single 返回值:
  - float: reward 分数 [0, 1]
  - dict:  必须含 "reward" 键，其余为详细数据（如 cpPER, miss_rate 等）
"""

import asyncio
import logging
from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional, Union

import aiohttp

from ..api_client import API_TIMEOUT, MAX_WORKERS

logger = logging.getLogger("eval_metric")


class EvalMetric(ABC):
    """
    评测指标基类

    子类只需实现 eval_single():
        async def eval_single(self, completion, solution, session, **kwargs)
            -> float | dict

    框架自动处理: async 并发、session 管理、异常捕获、结果收集
    __call__ 完成后可通过 self.sample_details 获取每个样本的详细数据
    """

    def __init__(self):
        self.sample_details: List[Dict[str, Any]] = []

    @abstractmethod
    async def eval_single(
        self,
        completion: str,
        solution: str,
        session: aiohttp.ClientSession,
        **kwargs,
    ) -> Union[float, Dict[str, Any]]:
        """
        评测单个样本

        Returns:
            float: reward 分数 [0, 1]
            dict:  {"reward": float, ...其余为详细指标}
        """
        ...

    def required_fields(self) -> List[str]:
        return []

    def metric_name(self) -> str:
        return self.__class__.__name__

    def max_workers(self) -> int:
        return MAX_WORKERS

    # ===================== 框架自动调度 =====================

    def __call__(
        self,
        completions: List[str],
        solution: List[str],
        **kwargs,
    ) -> List[float]:
        n = len(completions)
        if n != len(solution):
            logger.warning(f"{self.metric_name()}: completions({n}) 与 solution({len(solution)}) 长度不一致")
            self.sample_details = [{} for _ in range(n)]
            return [0.0] * n

        async def _run():
            sem = asyncio.Semaphore(self.max_workers())
            connector = aiohttp.TCPConnector(limit=min(self.max_workers() * 4, 64))
            timeout = aiohttp.ClientTimeout(total=API_TIMEOUT)

            async with aiohttp.ClientSession(connector=connector, timeout=timeout) as session:
                async def _eval_with_sem(i: int):
                    async with sem:
                        sample_kwargs = {k: v[i] if isinstance(v, list) and i < len(v) else v
                                         for k, v in kwargs.items()}
                        return await self.eval_single(
                            completions[i], solution[i], session, **sample_kwargs
                        )

                tasks = [_eval_with_sem(i) for i in range(n)]
                return await asyncio.gather(*tasks, return_exceptions=True)

        raw = asyncio.run(_run())
        rewards = []
        details = []
        for i, r in enumerate(raw):
            if isinstance(r, Exception):
                logger.warning(f"{self.metric_name()} 样本 {i} 失败: {r}")
                rewards.append(0.0)
                details.append({"error": str(r)})
            elif isinstance(r, dict):
                rewards.append(float(r.get("reward", 0.0)))
                details.append(r)
            else:
                rewards.append(float(r))
                details.append({"reward": float(r)})
        self.sample_details = details
        return rewards
