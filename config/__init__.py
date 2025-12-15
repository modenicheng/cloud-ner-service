"""
配置模块
从根目录的YAML配置文件读取应用配置
"""

import os
import yaml
from typing import Dict, Any, Optional
from dataclasses import dataclass
from rich import print

@dataclass
class ServerConfig:
    """服务器配置"""
    host: str = "0.0.0.0"
    port: int = 23014

@dataclass
class LLMConfig:
    """LLM配置"""
    base_url: str = "https://api.openai.com/v1"
    api_key: str = ""
    model: str = "gpt-3.5-turbo"
    timeout: int = 30

@dataclass
class AppConfig:
    """应用配置"""
    server: ServerConfig
    llm: LLMConfig
    debug: bool = False
    log_level: str = "INFO"

class ConfigManager:
    """配置管理器"""
    
    def __init__(self, config_path: Optional[str] = None):
        """
        初始化配置管理器
        
        Args:
            config_path: 配置文件路径，默认为项目根目录下的config.yaml
        """
        if config_path is None:
            # 默认使用项目根目录下的config.yaml
            self.config_path = os.path.join(
                os.path.dirname(os.path.dirname(__file__)), 
                "config.yaml"
            )
        else:
            self.config_path = config_path
        
        self._config: Optional[AppConfig] = None
    
    def load_config(self) -> AppConfig:
        """
        加载配置文件
        
        Returns:
            AppConfig: 应用配置对象
            
        Raises:
            FileNotFoundError: 配置文件不存在
            yaml.YAMLError: YAML解析错误
        """
        if not os.path.exists(self.config_path):
            # 如果配置文件不存在，使用默认配置
            print(f"警告: 配置文件 {self.config_path} 不存在，使用默认配置")
            return self._create_default_config()
        
        with open(self.config_path, 'r', encoding='utf-8') as f:
            config_data = yaml.safe_load(f)
        
        # 解析服务器配置
        server_data = config_data.get('server', {})
        server_config = ServerConfig(
            host=server_data.get('host', '0.0.0.0'),
            port=server_data.get('port', 23014)
        )
        
        # 解析LLM配置
        llm_data = config_data.get('llm', {})
        llm_config = LLMConfig(
            base_url=llm_data.get('base_url', 'https://api.openai.com/v1'),
            api_key=llm_data.get('api_key', ''),
            model=llm_data.get('model', 'gpt-3.5-turbo'),
            timeout=llm_data.get('timeout', 30)
        )
        
        # 创建应用配置
        app_config = AppConfig(
            server=server_config,
            llm=llm_config,
            debug=config_data.get('debug', False),
            log_level=config_data.get('log_level', 'INFO')
        )
        
        self._config = app_config
        return app_config
    
    def _create_default_config(self) -> AppConfig:
        """创建默认配置"""
        server_config = ServerConfig()
        llm_config = LLMConfig()
        app_config = AppConfig(
            server=server_config,
            llm=llm_config
        )
        self._config = app_config
        return app_config
    
    def get_config(self) -> AppConfig:
        """获取配置（如果未加载则先加载）"""
        if self._config is None:
            return self.load_config()
        return self._config
    
    def save_default_config(self) -> None:
        """保存默认配置到文件"""
        default_config = {
            'server': {
                'host': '0.0.0.0',
                'port': 23014
            },
            'llm': {
                'base_url': 'https://api.openai.com/v1',
                'api_key': 'your-api-key-here',
                'model': 'gpt-3.5-turbo',
                'timeout': 30
            },
            'debug': False,
            'log_level': 'INFO'
        }
        
        # 确保目录存在
        os.makedirs(os.path.dirname(self.config_path), exist_ok=True)
        
        with open(self.config_path, 'w', encoding='utf-8') as f:
            yaml.dump(default_config, f, default_flow_style=False, allow_unicode=True)
        
        print(f"默认配置文件已保存到: {self.config_path}")

# 创建全局配置管理器实例
config_manager = ConfigManager()

# 导出便捷函数
def get_config() -> AppConfig:
    """获取应用配置"""
    return config_manager.get_config()

def load_config() -> AppConfig:
    """加载配置"""
    return config_manager.load_config()

def save_default_config() -> None:
    """保存默认配置"""
    config_manager.save_default_config()
