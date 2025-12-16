"""
基于大型语言模型(LLM)的命名实体识别模块
"""

from typing import Dict, Any


def llm_ner(text: str) -> Dict[str, Any]:
    """
    基于大型语言模型的命名实体识别

    Args:
        text: 待识别的文本

    Returns:
        识别出的实体字典，格式示例:
        {
            "persons": ["张三", "李四"],
            "locations": ["北京", "上海"],
            "organizations": ["公司A", "公司B"],
            "other_entities": [...]
        }
    """
    # TODO: 实现LLM NER逻辑
    # 1. 调用LLM API或本地模型
    # 2. 构造合适的prompt
    # 3. 解析LLM响应
    # 4. 格式化返回结果

    # 临时返回空结果
    return {
        "persons": [],
        "locations": [],
        "organizations": [],
        "other_entities": []
    }


if __name__ == "__main__":
    """方便调试的入口点"""

    # 测试文本
    test_text = "张三在北京的ABC公司工作，他经常去上海出差。"

    print("测试LLM NER模块...")
    print(f"测试文本: {test_text}")
    print()

    # 测试LLM NER
    print("测试LLM NER:")
    result = llm_ner(test_text)
    print(f"   结果: {result}")
    print()

    print("测试完成!")
