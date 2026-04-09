"""
政治分析引擎 Agent 子包。

包含：
- BaseAgent：Agent 基类，统一 run() 接口
- SentimentAgent：情感五分类（strong_positive/positive/neutral/negative/strong_negative）
- StanceAgent：立场五分类（support/lean_support/neutral/lean_oppose/oppose），按 target 粒度
- TopicAgent：议题识别（P1）
- FrameAgent：叙事框架识别（P2-C）
- JudgeAgent：低置信/分歧裁决，按 (record_id, label_type, target) 粒度
"""
