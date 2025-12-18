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

## NER Example Texts

```text
时钟的指针拨回匹诺康尼之旅起点：星穹列车应「钟表匠」邀请，前往银河度假胜地「白日梦」酒店赴宴，却在美梦乐园意外被卷入两起离奇的「杀人案件」。
声势浩大的遗产争夺战拉开序幕。众多派系先后入场，因势而动，家族东道主也意图借机将「钟表匠」捉拿归案，令谐乐大典如期召开。
「虚无」令使黄泉与公司使节砂金的对决成为整起事件的转折点：后者借一场「盛大的死亡」粉碎了家族的谎言，也揭示了原初梦境「流梦礁」的存在。
列车组由此深入事件核心。在这里，加拉赫向众人讲述了梦境、星核以及米哈伊尔等无名客的真相。众人终于寻得「开拓」的遗产，更因此蒙受「同谐」瞥视。
为实现前人的遗愿，众人向匹诺康尼大剧院进发，意图封印星核，却不得不与心向「秩序」的橡木家主星期日决一死战，而这场大战以「秩序」的再度陨落作结。
匹诺康尼的未来依旧悬而未决。可喜的是，经列车组斡旋，家族与公司同意让渡部分权益，达成一致。匹诺康尼重新获得了决定自己命运的权利。
最后的最后，花火隆重返场，上演了一出触目惊心的炸弹秀。这场「危机」最终在盛大的烟火中落幕，每个人都收获了各自最好的结局，美梦的悲喜剧落下帷幕。
```

```text
上海 —— 2025年12月15日 —— 科技巨头云流科技（CloudStream）今日在上海国际会议中心举办了年度“未来视界”峰会。会上，云流科技创始人兼首席执行官****张伟与上海市发展和改革委员会正式签署了关于推进“智慧城市”建设的《战略合作协议》。
据蓝鲸资本亚太区总裁李娜透露，该项目由亚洲基础设施投资银行提供部分信贷支持，将重点引入5G-A技术与物联网（IoT）传感器，旨在解决长三角生态绿色一体化发展示范区内的交通拥堵与能源分配问题。
张伟在接受采访时表示：“我们计划在明年第一季度向浦东新区投入专项资金，用于建立首个城市级‘碳中和’数据监测中心，这将为落实国家的双碳目标提供重要的数据支撑。”
```

```text
SAN FRANCISCO – October 14, 2025 – Helios Dynamics, a frontrunner in decentralized finance infrastructure, today announced a strategic merger with the Zurich-based firm Quantum Ledger Solutions.
According to Dr. Elena Vance, the newly appointed Chief Technology Officer at Helios, the partnership will focus on integrating zero-knowledge rollups to solve scalability issues currently plaguing the Ethereum mainnet.
"By reducing algorithmic latency and optimizing gas fees, we are creating a seamless ecosystem for institutional investors," Vance stated during a press conference at the Moscone Center.
Marcus Thorne, the Director of European Operations for Quantum Ledger, confirmed that the joint venture has already passed preliminary review by the Securities and Exchange Commission (SEC). The merger follows a successful Series B funding round that raised $120 million, aimed specifically at developing proprietary smart contract architecture.
```

```text
BOSTON – November 12, 2025 – The Apex Heart Institute, in collaboration with BioVantis Therapeutics, today released groundbreaking data from their Phase III clinical trial regarding the treatment of acute myocardial infarction.
Dr. Aris Thorne, the Chief of Interventional Cardiology at Apex, presented the findings at the annual summit held at Massachusetts General Hospital. The study focused on a novel monoclonal antibody designed to mitigate ischemia-reperfusion injury following emergency surgery.
"Our data indicates a significant preservation of the Left Ventricular Ejection Fraction (LVEF) in patients who received the therapy within an hour of symptom onset," Dr. Thorne explained. "Crucially, the treatment appears to suppress the cytokine storm often responsible for long-term tissue damage."
The double-blind randomized control trial, overseen by the Food and Drug Administration (FDA), involved 2,500 participants. Based on these results, Sarah Jenkins, the VP of Clinical Operations at BioVantis, confirmed the company will file for an expedited New Drug Application (NDA) early next month.
```

### Text 1: Financial Technology (FinTech)

- **Organization Names:**
  - Helios Dynamics
  - Quantum Ledger Solutions
  - Securities and Exchange Commission (SEC)
- **Person Names:**
  - Dr. Elena Vance
  - Marcus Thorne
- **Position / Location:**
  - San Francisco
  - Zurich (implied location of firm)
  - Chief Technology Officer
  - Moscone Center
  - Director of European Operations
- **Date:**
  - October 14, 2025
- **Special Terms:**
  - Decentralized finance
  - Zero-knowledge rollups
  - Ethereum mainnet
  - Algorithmic latency
  - Gas fees
  - Series B funding
  - Smart contract

### Text 2: Medical Field

- **Organization Names:**
  - Apex Heart Institute
  - BioVantis Therapeutics
  - Food and Drug Administration (FDA)
- **Person Names:**
  - Dr. Aris Thorne
  - Sarah Jenkins
- **Position / Location:**
  - Boston
  - Chief of Interventional Cardiology
  - Massachusetts General Hospital
  - VP of Clinical Operations
- **Date:**
  - November 12, 2025
- **Special Terms:**
  - Phase III clinical trial
  - Myocardial infarction
  - Monoclonal antibody
  - Ischemia-reperfusion injury
  - Left Ventricular Ejection Fraction (LVEF)
  - Cytokine storm
  - Double-blind randomized control trial
  - New Drug Application (NDA)
