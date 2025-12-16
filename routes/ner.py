import time
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import Optional, Dict, Any
from utils import dl_ner, llm_ner, diffusion_ner

router = APIRouter(prefix="/api/ner", tags=["ner"])


# Request models
class NERRequest(BaseModel):
    """NER请求数据模型"""
    text: str
    entities: Optional[Dict[str, Any]] = None
    metadata: Optional[Dict[str, Any]] = None


class NERResponse(BaseModel):
    """NER响应数据模型"""
    method: str
    text: str
    entities: Dict[str, Any]
    processing_time: float


@router.post("/", response_model=NERResponse)
async def extract_entities(request: NERRequest, method: str = "dl"):
    """
    命名实体识别接口

    Args:
        method: 识别方法，可选 'dl' (深度学习), 'llm' (大语言模型) 或 'diffusion' (扩散模型)，默认 'dl'
        request: NER请求数据

    Returns:
        NER识别结果
    """
    # 验证method参数
    if method not in ["dl", "llm", "diffusion"]:
        raise HTTPException(status_code=400, detail="method参数必须是 'dl', 'llm' 或 'diffusion'")

    # 实现实际的NER逻辑和时间测量
    entities = {}
    if method == "dl":
        # 深度学习模型处理
        start_time = time.time()
        entities = dl_ner(request.text)
        end_time = time.time()
        processing_time = end_time - start_time
    elif method == "llm":
        # LLM模型处理
        start_time = time.time()
        entities = await llm_ner(request.text)
        end_time = time.time()
        processing_time = end_time - start_time
    else:
        # 扩散模型处理
        start_time = time.time()
        entities = diffusion_ner(request.text)
        end_time = time.time()
        processing_time = end_time - start_time

    return NERResponse(method=method,
                       text=request.text,
                       entities=entities,
                       processing_time=processing_time)


@router.get("/methods")
async def get_available_methods():
    """
    获取可用的NER方法列表
    """
    return {
        "available_methods": ["dl", "llm", "diffusion"],
        "description": {
            "dl": "基于深度学习的命名实体识别，速度快，准确率高",
            "llm": "基于大语言模型的命名实体识别，支持更复杂的实体类型",
            "diffusion": "基于扩散模型的命名实体识别，具有更强的泛化能力"
        }
    }
