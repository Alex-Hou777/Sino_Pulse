"""
数据处理引擎清洗器子包。

包含确定性清洗工具：
- Deduplicator：内容哈希 + SimHash 去重
- Normalizer：文本归一化（编码修复、特殊字符、表情处理）
- NoiseFilter：规则过滤（广告、机器人、短文本）
"""
