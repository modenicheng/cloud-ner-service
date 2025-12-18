"""
基于GLiNER的命名实体识别模块
GLiNER: Generalist and Lightweight Named Entity Recognition
"""

import time
import logging
import re
from typing import Dict, Any, List, Optional, cast
from fastapi import HTTPException
from fast_langdetect import LangDetectConfig, LangDetector

# 配置日志
logger = logging.getLogger(__name__)

# 尝试导入GLiNER库
try:
    from gliner import GLiNER
    GLINER_AVAILABLE = True
except ImportError:
    GLINER_AVAILABLE = False
    GLiNER = None
    logger.warning("GLiNER库未安装，gliner_ner将无法使用")

from gliner.model import BiEncoderSpanGLiNER, BiEncoderTokenGLiNER, UniEncoderSpanDecoderGLiNER, UniEncoderSpanGLiNER, UniEncoderSpanRelexGLiNER, UniEncoderTokenGLiNER


def load_lang_detector() -> LangDetector:
    """
    加载语言检测模型
    """
    lang_detect_config = LangDetectConfig(model="auto")
    detector = LangDetector(lang_detect_config)
    return detector


def split_sentences(text: str, language: Optional[str]) -> List[str]:
    """
    根据语言将文本分割成句子

    Args:
        text: 输入文本
        language: 语言代码 ('zh' 中文, 'en' 英文, 其他)

    Returns:
        句子列表
    """
    if not text.strip():
        return []

    # 处理language为None的情况
    if language is None:
        language = "en"

    # 中文句子分割：按句号、感叹号、问号、换行符分割
    if language == 'zh':
        # 分割符号：。！？\n\r
        pattern = r'[。！？\n\r]+'
        sentences = re.split(pattern, text)
        # 去掉空字符串
        sentences = [s.strip() for s in sentences if s.strip()]
        return sentences
    else:
        # 英文句子分割：只按换行符分割，不按句号分割（避免缩写问题）
        sentences = text.splitlines()
        # 去掉空字符串
        sentences = [s.strip() for s in sentences if s.strip()]
        # 如果分割后为空，则返回原文本作为单个句子
        if not sentences:
            return [text.strip()]
        return sentences


def load_gliner_model(
) -> Optional[BiEncoderSpanGLiNER | BiEncoderTokenGLiNER
              | UniEncoderSpanDecoderGLiNER | UniEncoderSpanGLiNER
              | UniEncoderSpanRelexGLiNER | UniEncoderTokenGLiNER]:
    """
    加载预训练的GLiNER模型
    """
    if not GLINER_AVAILABLE:
        return None

    try:
        # 使用预训练的GLiNER模型
        # "knowledgator/gliner-x-large-v0.5" 或 "knowledgator/gliner-base-v0.5"
        # model_name = "urchade/gliner_medium-v2.1"
        model_name = "models/checkpoint-13000"
        if GLiNER is None:
            logger.error("GLiNER类未定义")
            raise HTTPException(status_code=500, detail="GLiNER类未定义")

        model = GLiNER.from_pretrained(model_name)
        logger.info(f"GLiNER模型加载成功: {model_name}")
        return model
    except Exception as e:
        logger.error(f"加载GLiNER模型失败: {e}")
        return None


# 全局模型变量（延迟加载）
_model = None


def _get_gliner_model(
) -> Optional[BiEncoderSpanGLiNER | BiEncoderTokenGLiNER
              | UniEncoderSpanDecoderGLiNER | UniEncoderSpanGLiNER
              | UniEncoderSpanRelexGLiNER | UniEncoderTokenGLiNER]:
    """
    获取或初始化GLiNER模型（延迟加载）
    """
    global _model
    if _model is None:
        _model = load_gliner_model()
    return _model


_lang_detector = None


def _get_lang_detector() -> LangDetector:
    """
    获取或初始化语言检测模型（延迟加载）
    """
    global _lang_detector
    if _lang_detector is None:
        _lang_detector = load_lang_detector()
    return _lang_detector


def gliner_ner(text: str,
               labels: Optional[List[str]] = None) -> Dict[str, Any]:
    """
    基于GLiNER的命名实体识别

    Args:
        text: 待识别的文本
        labels: 可选的实体标签列表，如 ["Person", "Location", "Organization", "Date"]
                如果未提供，使用默认标签

    Returns:
        识别出的实体字典，格式示例:
        {
            "person": ["张三", "李四"],
            "location": ["北京", "上海"],
            "organization": ["公司A", "公司B"],
            "other_entity": [...]
        }
    """
    start_time = time.time()

    # 1. 检查文本有效性
    if not text or len(text.strip()) == 0:
        logger.warning("输入文本为空")
        raise HTTPException(status_code=400, detail="请输入文本")
    # 2. 检测文本语言
    detector = _get_lang_detector()
    lang = detector.detect(text)
    logger.info(f"检测到文本语言: {lang}")

    origin_text = text
    if (lang[0].get("lang", "") == "zh"):
        text = " ".join(text)

    # 3. 检查GLiNER模型是否可用
    if not GLINER_AVAILABLE:
        logger.error("GLiNER库未安装，无法使用gliner_ner功能")
        raise HTTPException(status_code=500, detail="GLiNER库未安装")

    # 4. 获取或加载模型
    model = _get_gliner_model()
    if model is None:
        logger.error("GLiNER模型加载失败")
        raise HTTPException(status_code=500, detail="GLiNER模型加载失败")

    # 5. 设置默认标签（如果未提供）
    if labels is None or len(labels) == 0:
        labels = [
            "address", "book", "company", "game", "gorverment", "movie",
            "name", "org", "award", "teams", "date", "competitions"
        ]

        logger.info(f"使用默认标签: {labels}")
    else:
        logger.info(f"使用自定义标签: {labels}")

    try:
        # 5. 执行实体识别
        # GLiNER的predict_entities方法返回实体列表
        entities = model.predict_entities(text, labels, threshold=0.5)

        # 6. 格式化结果
        result = _format_entities(entities, lang[0].get("lang", None),
                                  origin_text)
        result["method"] = "gliner"
        result["processing_time"] = time.time() - start_time
        result["labels_used"] = labels  # 返回使用的标签信息

        logger.info(
            f"GLiNER NER处理完成，耗时: {result['processing_time']:.3f}s, 识别到 {sum(len(v) for v in result.values() if isinstance(v, list))} 个实体"
        )
        if lang[0].get("lang", "") == "zh":
            for entity in entities:
                entity["text"] = remove_spaces(entity["text"])
        result["original_result"] = entities
        return result

    except Exception as e:
        logger.error(f"GLiNER NER处理失败: {e}")
        raise HTTPException(status_code=500, detail="GLiNER NER处理失败")


def remove_spaces(text: str) -> str:
    """
    移除文本中的所有空格

    Args:
        text: 输入文本

    Returns:
        移除空格后的文本
    """
    return text.replace(" ", "")


def add_spaces_for_chinese(text: str) -> str:
    """
    为中文文本添加空格（每个字符间加空格），用于GLiNER输入
    """
    return " ".join(text)


def adjust_entities_for_sentence(entities: List[Dict[str, Any]],
                                 sentence_start: int,
                                 language: str) -> List[Dict[str, Any]]:
    """
    将句子级别的实体位置调整到原始文本级别

    Args:
        entities: 实体列表，每个实体包含start、end字段
        sentence_start: 句子在原始文本中的起始位置（字符数）
        language: 语言 ('zh' 或其它)

    Returns:
        调整位置后的实体列表
    """
    adjusted = []
    for entity in entities:
        # 创建副本避免修改原实体
        entity_copy = entity.copy()
        start = entity.get("start", 0)
        end = entity.get("end", 0)

        if language == "zh":
            # 中文：实体位置基于空格分隔的文本，需要除以2得到原始句子中的位置
            # 然后加上句子起始位置得到在原始文本中的位置
            orig_start = sentence_start + start // 2
            orig_end = sentence_start + end // 2
            # 注意：GLiNER返回的end可能是最后一个字符的下一个位置？
            # 保持原样，后续_format_entities会处理
            entity_copy["start"] = orig_start * 2  # 转换为假设整个文本添加空格后的位置
            entity_copy["end"] = orig_end * 2
        else:
            # 英文：实体位置直接基于原始句子，只需加上句子起始位置
            entity_copy["start"] = sentence_start + start
            entity_copy["end"] = sentence_start + end
        adjusted.append(entity_copy)
    return adjusted


def _format_entities(entities: List[Dict],
                     lang: Optional[str] = None,
                     origin_text: str = "") -> Dict[str, Any]:
    """
    格式化GLiNER实体结果为标准格式

    Args:
        entities: GLiNER返回的实体列表，每个实体包含:
                  {"text": "实体文本", "label": "实体标签", "score": 置信度, ...}

    Returns:
        标准格式的实体字典
    """
    result = {
        "person": [],
        "location": [],
        "organization": [],
        "other_entity": []
    }

    # GLiNER标签到标准类别的映射
    label_mapping = {
        # 人物相关
        "name": "person",
        "person": "person",
        "Person": "person",
        "PERSON": "person",
        "人物": "person",
        "人名": "person",
        "姓名": "person",

        # 地点相关
        "location": "location",
        "Location": "location",
        "LOCATION": "location",
        "地点": "location",
        "位置": "location",
        "address": "location",
        "country": "location",
        "Country": "location",
        "city": "location",
        "City": "location",

        # 组织相关
        "organization": "organization",
        "Organization": "organization",
        "ORGANIZATION": "organization",
        "组织": "organization",
        "org": "organization",
        "company": "organization",
        "Company": "organization",
        "teams": "organization",
        "gorverment": "organization",

        # 其他实体默认到other_entity
    }

    for entity in entities:
        if lang == 'zh':
            try:
                start = int(entity.get("start", 0) / 2)
                end = int((entity.get("end", 0) + 1) / 2)
                print(start, end)
                entity_text = origin_text[start:end]
            except Exception as e:
                raise HTTPException(status_code=500,
                                    detail=f"GLiNER NER处理失败: {e}")
        else:
            entity_text = entity.get("text", "").strip()
        entity_label = entity.get("label", "").strip()

        if not entity_text:
            continue

        # 映射到标准类别
        category = label_mapping.get(entity_label, "other_entity")

        # 去重并添加
        if entity_text not in result[category]:
            result[category].append(entity_text)
    return result


if __name__ == "__main__":
    """方便调试的入口点"""

    # 测试文本
    test_text = "张三在北京的ABC公司工作，他经常去上海出差。"

    print("测试GLiNER NER模块...")
    print(f"测试文本: {test_text}")
    print()

    # 测试默认标签
    print("测试GLiNER NER (默认标签):")
    try:
        result = gliner_ner(test_text)
        print(f"   结果: {result}")
    except Exception as e:
        print(f"   错误: {e}")
    print()

    # 测试自定义标签
    print("测试GLiNER NER (自定义标签):")
    custom_labels = ["Person", "Location", "Organization"]
    try:
        result = gliner_ner(test_text, custom_labels)
        print(f"   结果: {result}")
    except Exception as e:
        print(f"   错误: {e}")
    print()

    print("测试完成!")
