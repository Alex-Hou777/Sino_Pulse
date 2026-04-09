"""
Engine 1：事件理解引擎（Event Understanding Engine）。

负责解析用户输入的事件名称，识别主体/时间/国家，
并生成面向中文社交平台的搜索词条列表。
对外暴露 EventUnderstandingEngine 类。
"""

from sinopulse.engines.event_understanding.engine import EventUnderstandingEngine

__all__ = ["EventUnderstandingEngine"]
