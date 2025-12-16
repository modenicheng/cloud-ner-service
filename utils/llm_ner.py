"""
基于大型语言模型(LLM)的命名实体识别模块
"""

import json
import aiohttp
from typing import Dict, Any
from config import get_config


async def llm_ner(text: str) -> Dict[str, Any]:
    """
    基于大型语言模型的命名实体识别

    Args:
        text: 待识别的文本

    Returns:
        识别出的实体字典，格式示例:
        {
            "person": ["张三", "李四"],
            "location": ["北京", "上海"],
            "organization": ["公司A", "公司B"],
            "other_entitie": [...]
        }
    """
    # 1. 从config模块获取配置
    try:
        config = get_config()
        llm_config = config.llm
    except Exception as e:
        print(f"配置加载失败，错误信息：{str(e)}")
        return {
            "person": [],
            "location": [],
            "organization": [],
            "other_entitie": [],
            "special_term": []
        }

    # 2. 构造实体识别的提示词
    prompt = f"请识别以下文本中的实体，包括人物、地点、时间、组织等，严格按照JSON格式返回结果，不要额外描述：{text}"

    # 3. 异步调用DeepSeek API进行实体识别
    headers = {
        "Authorization": f"Bearer {llm_config.api_key}",
        "Content-Type": "application/json"
    }
    data = {
        "model":
        llm_config.model,
        "messages": [{
            "role":
            "system",
            "content":
            """你是一个精通NER的专家，下面请对用户给出的文本执行NER任务。要求如下：
- 实体类别有：person location organization other_entity special_term，分别对应 人名 地名 组织名 其他实体 和 其他专有名词；
- 如果某个命名实体还可以再拆分，如`某某大人` `某某长官` 那么你应该去掉这些可拆分部分，直接输出 `某某` 即可；
- 如果某个实体中间具有符号，则直接从符号处将实体切分成两个独立命名实体，并分别归类；
- 输出格式用JSON，数据结构为：`{"person": [], "location": [], "organization": [], "other_entity": [], "special_term": []}`；
- 如果结果中不存在某个类型的命名实体，把字段设置成空列表即可;
- 除了JSON输出以外，不要再输出其他的内容；"""
        }, {
            "role": "user",
            "content": text
        }],
        "temperature":
        0.05
    }

    try:
        # 使用aiohttp进行异步HTTP请求
        async with aiohttp.ClientSession() as session:
            async with session.post(
                    url=f"{llm_config.base_url}/chat/completions",
                    headers=headers,
                    json=data,
                    timeout=aiohttp.ClientTimeout(
                        total=llm_config.timeout)) as response:
                response.raise_for_status()
                api_result = await response.json()
    except Exception as e:
        print(f"API调用失败，错误信息：{str(e)}")
        return {
            "person": [],
            "location": [],
            "organization": [],
            "other_entitie": [],
            "special_term": []
        }

    # 4. 解析API返回的实体识别结果
    if not api_result:
        return {
            "person": [],
            "location": [],
            "organization": [],
            "other_entitie": [],
            "special_term": []
        }

    try:
        # 提取AI的回答内容
        content = api_result["choices"][0]["message"]["content"]
        # 尝试将内容转为JSON格式
        ner_result = json.loads(content)

        # 5. 格式化返回结果，适配现有接口格式
        # 假设LLM返回的JSON格式为: {"person": [...], "location": [...], ...}
        # 如果格式不同，需要转换
        result = {
            "person": ner_result.get("person", []),
            "location": ner_result.get("location", []),
            "organization": ner_result.get("organization", []),
            "other_entitie": ner_result.get("other_entitie", []),
            "special_term": ner_result.get("special_term", [])
        }
        return result
    except Exception as e:
        print(f"结果解析失败，错误信息：{str(e)}")
        # 返回原始内容供调试
        if 'api_result' in locals():
            print(
                f"原始响应内容：{api_result.get('choices', [{}])[0].get('message', {}).get('content', '')}"
            )
        return {
            "person": [],
            "location": [],
            "organization": [],
            "other_entitie": []
        }


if __name__ == "__main__":
    """方便调试的入口点"""
    import asyncio

    async def main():
        # 测试文本
        test_text = "张三在北京的ABC公司工作，他经常去上海出差。"

        print("测试LLM NER模块...")
        print(f"测试文本: {test_text}")
        print()

        # 测试LLM NER
        print("测试LLM NER:")
        result = await llm_ner(test_text)
        print(f"   结果: {result}")
        print()

        print("测试完成!")

    asyncio.run(main())
