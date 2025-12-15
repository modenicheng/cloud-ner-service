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
