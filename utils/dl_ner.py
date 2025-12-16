"""
基于深度学习(DL)的命名实体识别模块
"""

from typing import Dict, Any, List, Tuple, Optional
import time
import logging
from fastapi import HTTPException
import numpy as np

# 配置日志
logger = logging.getLogger(__name__)

# 尝试导入深度学习相关库
try:
    import torch
    from transformers import AutoTokenizer, AutoModelForTokenClassification
    DL_AVAILABLE = True
except ImportError:
    DL_AVAILABLE = False
    torch = None
    AutoTokenizer = None
    AutoModelForTokenClassification = None
    logger.warning("深度学习库未安装，dl_ner将无法使用")


def load_dl_model(
) -> Tuple[Optional[Any], Optional[Any], Optional[Dict[int, str]]]:
    """
    加载预训练的深度学习NER模型
    """
    if not DL_AVAILABLE:
        return None, None, None

    try:
        # 使用轻量级的中文NER模型
        model_name = "uer/roberta-base-finetuned-cluener2020-chinese"
        tokenizer = AutoTokenizer.from_pretrained(
            model_name) if AutoTokenizer else None
        model = AutoModelForTokenClassification.from_pretrained(
            model_name) if AutoModelForTokenClassification else None

        # 实体标签映射（基于CLUENER2020数据集）
        label_map = {
            0: "O",
            1: "B-address",
            2: "I-address",
            3: "B-book",
            4: "I-book",
            5: "B-company",
            6: "I-company",
            7: "B-game",
            8: "I-game",
            9: "B-government",
            10: "I-government",
            11: "B-movie",
            12: "I-movie",
            13: "B-name",
            14: "I-name",
            15: "B-organization",
            16: "I-organization",
            17: "B-position",
            18: "I-position",
            19: "B-scene",
            20: "I-scene"
        }

        return tokenizer, model, label_map
    except Exception as e:
        logger.error(f"加载深度学习模型失败: {e}")
        return None, None, None


# 全局模型变量（延迟加载）
_tokenizer, _model, _label_map = None, None, None


def _get_dl_model(
) -> Tuple[Optional[Any], Optional[Any], Optional[Dict[int, str]]]:
    """
    获取或初始化深度学习模型（延迟加载）
    """
    global _tokenizer, _model, _label_map
    if _tokenizer is None or _model is None:
        _tokenizer, _model, _label_map = load_dl_model()
    return _tokenizer, _model, _label_map


def dl_ner(text: str) -> Dict[str, Any]:
    """
    基于深度学习的命名实体识别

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
    start_time = time.time()

    # 1. 检查文本有效性
    if not text or len(text.strip()) == 0:
        logger.warning("输入文本为空")
        raise HTTPException(status_code=400, detail="请输入文本")

    # 2. 检查深度学习模型是否可用
    if not DL_AVAILABLE:
        logger.error("深度学习库未安装，无法使用dl_ner功能")
        raise HTTPException(status_code=500, detail="深度学习库未安装")

    # 3. 尝试使用深度学习模型
    tokenizer, model, label_map = _get_dl_model()

    if tokenizer is None or model is None or label_map is None:
        logger.error("深度学习模型加载失败")
        raise HTTPException(status_code=500, detail="深度学习模型加载失败")

    try:
        # 4. 文本预处理和分词
        inputs = tokenizer(text,
                           return_tensors="pt",
                           truncation=True,
                           max_length=512)

        # 5. 模型推理
        with torch.no_grad():  # type: ignore
            outputs = model(**inputs)
            predictions = torch.argmax(outputs.logits, dim=2)  # type: ignore

        # 6. 后处理：提取实体
        tokens = tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])
        labels = predictions[0].numpy()

        entities = _extract_entities_from_labels(tokens, labels, label_map,
                                                 text)

        # 7. 格式化结果
        result = _format_entities(entities)
        result["method"] = "deep_learning"
        result["processing_time"] = time.time() - start_time

        logger.info(f"DL NER处理完成，耗时: {result['processing_time']:.3f}s")
        return result

    except Exception as e:
        logger.error(f"深度学习NER处理失败: {e}")
        raise HTTPException(status_code=500, detail="深度学习NER处理失败")


def _extract_entities_from_labels(tokens: List[str], labels: np.ndarray,
                                  label_map: Dict[int, str],
                                  original_text: str) -> List[Dict]:
    """
    从模型预测的标签中提取实体
    """
    entities = []
    current_entity = None

    for i, (token, label_idx) in enumerate(zip(tokens, labels)):
        if label_idx >= len(label_map):
            continue

        label = label_map[label_idx]

        # 跳过特殊token
        if token in ["[CLS]", "[SEP]", "[PAD]"]:
            continue

        # 处理实体标签
        if label.startswith("B-"):
            # 开始新实体
            if current_entity:
                entities.append(current_entity)
            entity_type = label[2:]
            current_entity = {
                "type": entity_type,
                "text": token.replace("##", ""),
                "start": i,
                "end": i
            }
        elif label.startswith("I-") and current_entity:
            # 继续当前实体
            current_entity["text"] += token.replace("##", "")
            current_entity["end"] = i
        elif label == "O" and current_entity:
            # 实体结束
            entities.append(current_entity)
            current_entity = None

    # 添加最后一个实体
    if current_entity:
        entities.append(current_entity)

    return entities


def _format_entities(entities: List[Dict]) -> Dict[str, Any]:
    """
    格式化实体结果为标准格式
    """
    result = {
        "person": [],
        "location": [],
        "organization": [],
        "other_entity": []
    }

    # 实体类型映射
    type_mapping = {
        "name": "person",
        "address": "location",
        "company": "organization",
        "organization": "organization",
        "government": "organization",
        "position": "other_entity",
        "scene": "other_entity",
        "movie": "other_entity",
        "book": "other_entity",
        "game": "other_entity"
    }

    for entity in entities:
        entity_type = entity["type"]
        entity_text = entity["text"]

        # 映射到标准类别
        category = type_mapping.get(entity_type, "other_entity")

        # 去重并添加
        if entity_text not in result[category]:
            result[category].append(entity_text)

    return result


if __name__ == "__main__":
    """方便调试的入口点"""

    # 测试文本
    test_text = "张三在北京的ABC公司工作，他经常去上海出差。"

    print("测试DL NER模块...")
    print(f"测试文本: {test_text}")
    print()

    # 测试DL NER
    print("测试DL NER:")
    result = dl_ner(test_text)
    print(f"   结果: {result}")
    print()

    print("测试完成!")
