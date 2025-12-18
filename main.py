"""
FastAPI服务主入口
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
import uvicorn
from contextlib import asynccontextmanager
from pathlib import Path

from config import get_config
from routes import ner

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    应用生命周期管理
    
    Args:
        app: FastAPI应用实例
    """
    # 启动时执行
    print("🚀 NER服务启动中...")
    
    # 加载配置
    config = get_config()
    print(f"📋 配置加载完成:")
    print(f"   服务器: {config.server.host}:{config.server.port}")
    print(f"   LLM端点: {config.llm.base_url}")
    print(f"   调试模式: {config.debug}")
    
    yield
    
    # 关闭时执行
    print("👋 NER服务关闭中...")

def create_app() -> FastAPI:
    """
    创建FastAPI应用实例
    
    Returns:
        FastAPI应用实例
    """
    # 获取配置
    config = get_config()
    
    # 创建FastAPI应用
    app = FastAPI(
        title="Cloud NER Service",
        description="基于深度学习和LLM的命名实体识别服务",
        version="0.1.0",
        lifespan=lifespan,
        docs_url="/docs" if config.debug else None,
        redoc_url="/redoc" if config.debug else None,
    )
    
    # 添加CORS中间件
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],  # 生产环境应限制来源
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    
    # 注册路由
    app.include_router(ner.router)
    
    # 添加健康检查端点
    @app.get("/status")
    async def status():
        return {
            "service": "Cloud NER Service",
            "version": "0.1.0",
            "status": "running",
            "docs": "/docs" if config.debug else "disabled in production"
        }

    @app.get("/health")
    async def health_check():
        return {"status": "healthy"}

    # 前端页面
    @app.get("/", response_class=HTMLResponse)
    async def root():
        # 读取前端HTML文件
        html_file = Path(__file__).parent / "frontend" / "index.html"
        try:
            html_content = html_file.read_text(encoding="utf-8")
            return HTMLResponse(content=html_content, status_code=200)
        except Exception as e:
            return HTMLResponse(content=f"<h1>Error loading frontend</h1><p>{str(e)}</p>", status_code=500)
    
    return app

def main():
    """
    主函数，启动服务
    """
    global app
    try:
        # 获取配置
        config = get_config()

        # 启动服务
        print(f"🌐 启动服务在 {config.server.host}:{config.server.port}")
        print(f"📚 API文档: http://{config.server.host}:{config.server.port}/docs")

        uvicorn.run(
            app,
            host=config.server.host,
            port=config.server.port,
            log_level=config.log_level.lower(),
            reload=config.debug,
        )
    except Exception as e:
        print(f"❌ 启动服务时发生错误: {e}")
        import traceback
        traceback.print_exc()
        raise

# 导出app实例供uvicorn使用
app = create_app()

if __name__ == "__main__":
    main()
