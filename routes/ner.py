import time
import json
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import Optional, Dict, Any, List
from utils import dl_ner, llm_ner, diffusion_ner, gliner_ner
from enum import Enum

router = APIRouter(prefix="/api/ner", tags=["ner"])


class NERMethod(str, Enum):
    """NER方法枚举"""
    DL = "dl"
    LLM = "llm"
    DIFFUSION = "diffusion"
    GLINER = "gliner"


def _extract_labels_from_entities(entities: Optional[Dict[str, Any]]) -> Optional[List[str]]:
    """从entities字典中提取标签列表"""
    if not entities or not isinstance(entities, dict):
        return None

    labels = entities.get("labels")
    if not labels:
        return None

    if isinstance(labels, list):
        return labels

    # 尝试转换字符串为列表
    if isinstance(labels, str):
        try:
            return json.loads(labels)
        except:
            return [label.strip() for label in labels.split(",")]

    return None


# 异步包装器函数，提供一致的接口 (text, entities=None)
async def _handle_dl(text: str, entities: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """处理DL NER"""
    return dl_ner(text)


async def _handle_llm(text: str, entities: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """处理LLM NER"""
    return await llm_ner(text)


async def _handle_diffusion(text: str, entities: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """处理Diffusion NER"""
    return diffusion_ner(text)


async def _handle_gliner(text: str, entities: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """处理GLiNER NER"""
    labels = _extract_labels_from_entities(entities)
    return gliner_ner(text, labels)


# NER方法处理器注册表
NER_HANDLERS = {
    NERMethod.DL: _handle_dl,
    NERMethod.LLM: _handle_llm,
    # NERMethod.DIFFUSION: _handle_diffusion,
    NERMethod.GLINER: _handle_gliner,
}


# Request models
class NERRequest(BaseModel):
    """NER请求数据模型"""
    text: str
    entities: Optional[Dict[str, Any]] = None


class NERResponse(BaseModel):
    """NER响应数据模型"""
    method: str
    text: str
    entities: Dict[str, Any]
    processing_time: float


@router.post("/", response_model=NERResponse)
async def extract_entities(request: NERRequest, method: NERMethod = NERMethod.DL):
    """
    命名实体识别接口

    Args:
        method: 识别方法，可选 'dl' (深度学习), 'llm' (大语言模型), 'diffusion' (扩散模型) 或 'gliner' (GLiNER)，默认 'dl'
        request: NER请求数据

    Returns:
        NER识别结果
    """
    # 验证method参数 (由FastAPI自动通过枚举验证)

    # 从注册表中获取处理器
    if method not in NER_HANDLERS:
        raise HTTPException(status_code=400, detail=f"不支持的method: {method}")

    handler = NER_HANDLERS[method]

    # 执行NER处理并测量时间
    start_time = time.time()
    entities = await handler(request.text, request.entities)
    end_time = time.time()
    processing_time = end_time - start_time

    return NERResponse(method=method,
                       text=request.text,
                       entities=entities,
                       processing_time=processing_time)


@router.get("/")
async def get_available_methods():
    """
    获取可用的NER方法列表
    """
    return {
        "available_methods": [method.value for method in NERMethod],
        "description": {
            NERMethod.DL.value: "基于深度学习的命名实体识别，速度快，准确率高",
            NERMethod.LLM.value: "基于大语言模型的命名实体识别，支持更复杂的实体类型",
            NERMethod.DIFFUSION.value: "基于扩散模型的命名实体识别，具有更强的泛化能力",
            NERMethod.GLINER.value: "基于GLiNER的零样本命名实体识别，支持自定义实体类型"
        }
    }
