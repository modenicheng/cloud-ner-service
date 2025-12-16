"""
NER工具类
提供深度学习(DL)和大型语言模型(LLM)两种命名实体识别方法的实现
"""

from typing import Dict, Any, List, Tuple
import time
import logging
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
    logger.warning("深度学习库未安装，dl_ner将无法使用")

def load_dl_model():
    """
    加载预训练的深度学习NER模型
    """
    if not DL_AVAILABLE:
        return None, None, None
    
    try:
        # 使用轻量级的中文NER模型
        model_name = "uer/roberta-base-finetuned-cluener2020-chinese"
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForTokenClassification.from_pretrained(model_name)
        
        # 实体标签映射（基于CLUENER2020数据集）
        label_map = {
            0: "O", 1: "B-address", 2: "I-address", 3: "B-book", 4: "I-book",
            5: "B-company", 6: "I-company", 7: "B-game", 8: "I-game",
            9: "B-government", 10: "I-government", 11: "B-movie", 12: "I-movie",
            13: "B-name", 14: "I-name", 15: "B-organization", 16: "I-organization",
            17: "B-position", 18: "I-position", 19: "B-scene", 20: "I-scene"
        }
        
        return tokenizer, model, label_map
    except Exception as e:
        logger.error(f"加载深度学习模型失败: {e}")
        return None, None, None

# 全局模型变量（延迟加载）
_tokenizer, _model, _label_map = None, None, None

def _get_dl_model():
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
            "persons": ["张三", "李四"],
            "locations": ["北京", "上海"],
            "organizations": ["公司A", "公司B"],
            "other_entities": [...]
        }
    """
    start_time = time.time()
    
    # 1. 检查文本有效性
    if not text or len(text.strip()) == 0:
        logger.warning("输入文本为空")
        return {
            "persons": [],
            "locations": [],
            "organizations": [],
            "other_entities": []
        }
    
    # 2. 检查深度学习模型是否可用
    if not DL_AVAILABLE:
        logger.error("深度学习库未安装，无法使用dl_ner功能")
        return {
            "persons": [],
            "locations": [],
            "organizations": [],
            "other_entities": [],
            "error": "深度学习库未安装",
            "method": "unavailable"
        }
    
    # 3. 尝试使用深度学习模型
    tokenizer, model, label_map = _get_dl_model()
    
    if tokenizer is None or model is None:
        logger.error("深度学习模型加载失败")
        return {
            "persons": [],
            "locations": [],
            "organizations": [],
            "other_entities": [],
            "error": "模型加载失败",
            "method": "failed"
        }
    
    try:
        # 4. 文本预处理和分词
        inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
        
        # 5. 模型推理
        with torch.no_grad():
            outputs = model(**inputs)
            predictions = torch.argmax(outputs.logits, dim=2)
        
        # 6. 后处理：提取实体
        tokens = tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])
        labels = predictions[0].numpy()
        
        entities = _extract_entities_from_labels(tokens, labels, label_map, text)
        
        # 7. 格式化结果
        result = _format_entities(entities)
        result["method"] = "deep_learning"
        result["processing_time"] = time.time() - start_time
        
        logger.info(f"DL NER处理完成，耗时: {result['processing_time']:.3f}s")
        return result
        
    except Exception as e:
        logger.error(f"深度学习NER处理失败: {e}")
        return {
            "persons": [],
            "locations": [],
            "organizations": [],
            "other_entities": [],
            "error": str(e),
            "method": "error",
            "processing_time": time.time() - start_time
        }

def _extract_entities_from_labels(tokens: List[str], labels: np.ndarray, 
                                 label_map: Dict[int, str], original_text: str) -> List[Dict]:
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
        "persons": [],
        "locations": [],
        "organizations": [],
        "other_entities": []
    }
    
    # 实体类型映射
    type_mapping = {
        "name": "persons",
        "address": "locations",
        "company": "organizations",
        "organization": "organizations",
        "government": "organizations",
        "position": "other_entities",
        "scene": "other_entities",
        "movie": "other_entities",
        "book": "other_entities",
        "game": "other_entities"
    }
    
    for entity in entities:
        entity_type = entity["type"]
        entity_text = entity["text"]
        
        # 映射到标准类别
        category = type_mapping.get(entity_type, "other_entities")
        
        # 去重并添加
        if entity_text not in result[category]:
            result[category].append(entity_text)
    
    return result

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
    test_text = "北京理工大学（Beijing Institute of Technology，简称北理工）是一所位于北京市的著名公立大学，成立于1940年，是中国共产党创办的第一所理工科大学。\t北京理工大学的前身是1940年在延安成立的自然科学院，1946年更名为晋察冀边区工业专门学校，经过多次更名和发展，最终于1988年更名为北京理工大学。学校在新中国成立以来，历经多次重点建设，成为国家“211工程”和“985工程”重点支持的高校之一，并入选“双一流”建设高校A类。"
    
    print("测试NER工具类...")
    print(f"测试文本: {test_text}")
    print()
    
    # 测试DL NER
    print("1. 测试深度学习NER:")
    dl_result = dl_ner(test_text)
    print(f"   结果: {dl_result}")
    print()
    
    # 测试LLM NER
    print("2. 测试LLM NER:")
    llm_result = llm_ner(test_text)
    print(f"   结果: {llm_result}")
    print()
    
    print()
    
    print("测试完成!")