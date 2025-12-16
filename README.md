# cloud-ner-service

## 项目介绍

一个基于多种方式进行的云拼音词库生成服务。主要包括深度学习方法和基于 LLM API 的大模型暴力方式。

## How to use

1. 配置环境

    使用 `uv` 创建环境。本项目已经完成初始化，只需运行以下命令即可：

    ```bash
    uv sync
    ```

    这行命令会自动创建虚拟环境，安装所有依赖项，并切换合适的 Python 版本。

2. 运行服务

    ```bash
    uv run main.py
    ```

3. 开发安装新的包

    如果在开发过程中需要安装新的包，例如 `requests`，可以使用以下命令：

    ```bash
    uv add requests
    ```

    这行命令会将 `requests` 包添加到 `pyproject.toml` 文件中，并安装到虚拟环境中。

    **不要**直接用 `pip` 安装包，因为这会导致依赖项不能被同步的问题。

## 项目结构

```text
cloud-ner-service/
│  .gitignore
│  .python-version
│  config.yaml
│  main.py
│  pyproject.toml
│  README.md
│  uv.lock
|
├─.clinerules/
│  └─python-rules.md
├─.venv/
├─config/
│  └─__init__.py
├─routes/
│  ├─__init__.py
│  └─ner.py
├─utils/
│  ├─__init__.py
│  ├─dl_ner.py
│  ├─llm_ner.py
│  └─diffusion_ner.py
```

## 文件说明

**NER 相关功能应该主要在 `utils/ner_utils.py` 中实现**！！！不要再 `routes/ner.py` 中实现。这个文件应该主要负责请求处理，
而不是核心的NER模型实现。

### 根目录文件

| 文件/目录 | 作用说明 |
|-----------|----------|
| **`.gitignore`** | Git版本控制忽略规则文件，排除Python生成的缓存文件、构建产物和虚拟环境目录（如`__pycache__/`、`.venv`等） |
| **`.python-version`** | 指定项目所需的Python版本（`3.13`），通常由`uv`等工具使用以自动切换正确的Python版本 |
| **`config.yaml`** | 应用的主配置文件，采用YAML格式，包含服务器设置、LLM API配置、调试模式等运行时参数 |
| **`main.py`** | FastAPI服务的入口文件，负责初始化应用、配置中间件、注册路由，并启动Uvicorn服务器 |
| **`pyproject.toml`** | Python项目的元数据和依赖管理文件（PEP 621），定义项目名称、版本、Python版本要求以及依赖包列表 |
| **`README.md`** | 项目说明文档，包含项目介绍、使用方法、环境配置指南和项目结构说明 |
| **`uv.lock`** | `uv`包管理器的锁文件，精确记录所有依赖包及其版本，确保在不同环境下的依赖一致性 |

### 目录结构

#### `.clinerules/`

- **`python-rules.md`**：项目特定的开发规则和指南，包含环境配置、服务运行和依赖管理的操作说明，用于规范开发流程。

#### `.venv/`

- Python虚拟环境目录，由`uv sync`命令自动创建，隔离项目依赖，避免系统Python环境被污染。

#### `config/`

配置管理模块，负责加载和解析YAML配置文件。

- **`__init__.py`**：配置模块的主文件，定义配置数据结构类（`AppConfig`、`ServerConfig`、`LLMConfig`）和配置管理器（`ConfigManager`），提供便捷的配置获取函数（`get_config()`）。

#### `routes/`

API路由模块，组织FastAPI的路由端点。

- **`__init__.py`**：路由模块的初始化文件，使`routes`成为一个可导入的Python包。
- **`ner.py`**：命名实体识别（NER）的API路由实现，定义`/api/ner/`相关端点，包括实体提取接口和可用方法查询接口。

#### `utils/`

工具函数模块，包含核心的业务逻辑实现。

- **`__init__.py`**：工具模块的初始化文件，使`utils`成为一个可导入的Python包。
- **`dl_ner.py`**：基于深度学习的命名实体识别模块，提供DL方法实现（当前为待实现状态）。
- **`llm_ner.py`**：基于大型语言模型的命名实体识别模块，提供LLM方法实现（当前为待实现状态）。
- **`diffusion_ner.py`**：基于扩散模型的命名实体识别模块，提供Diffusion方法实现（当前为待实现状态）。

### 功能模块关系

1. **启动流程**：`main.py` → 调用`config.get_config()`加载配置 → 注册`routes.ner.router` → 启动Uvicorn服务器。
2. **API请求流程**：客户端请求 → `routes/ner.py`中的端点处理 → 调用相应模块函数（`utils/dl_ner.py`、`utils/llm_ner.py`或`utils/diffusion_ner.py`） → 返回识别结果。
3. **配置管理**：`config.yaml` → `config/__init__.py`中的`ConfigManager`解析 → 全局配置对象供整个应用使用。

### 技术栈摘要

- **Web框架**：FastAPI（提供API服务和自动文档生成）
- **配置管理**：PyYAML（YAML解析）、dataclasses（配置数据结构）
- **服务器**：Uvicorn（ASGI服务器）
- **依赖管理**：uv（现代Python包管理工具）
- **开发工具**：rich（终端输出美化）

### 注意事项

- 项目使用`uv`而非`pip`进行依赖管理，确保依赖一致性。
- 配置文件`config.yaml`中的LLM API密钥需要用户自行填写。
- NER的核心实现（深度学习和LLM方法）目前在`utils/ner_utils.py`中尚未完成，需要后续开发。
