"""
通用工具层（Utils）。

提供与业务无关的通用基础能力：
- logger：Loguru 日志配置，输出到文件和控制台
- huggingface：本地 snapshot 路径解析
- retry：基于 Tenacity 的重试装饰器
- text_processing：中文文本清洗工具函数
"""
