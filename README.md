# ModelCaliper

ModelCaliper 面向已部署的大模型。先独立测模型能力或推理服务性能，再从历史结果中对比模型、量化方式、设备或部署配置。

- [通用测评平台方案](docs/platform-plan.md)
- [本地工作台](http://127.0.0.1:5173)
- [本地 API](http://127.0.0.1:8000/docs)

## 本地启动

以下命令在项目根目录运行。Windows 运行官方题库时推荐 Python 3.12。前端需要 Node.js 22.12+。

终端一安装后端并启动 API。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e './backend[evalscope]'
.\.venv\Scripts\python.exe -m uvicorn model_caliper.api:create_app --factory --host 127.0.0.1 --port 8000
```

默认数据库为 `.modelcaliper/modelcaliper.sqlite3`。可在启动前设置 `MODELCALIPER_DB_PATH` 选择其他数据库。只使用自有题库时可安装 `./backend`。

终端二启动工作台。

```powershell
cd frontend
npm.cmd ci
npm.cmd run dev
```

## Windows 与 Linux 部署

在装有 Node.js 的电脑上，在 `frontend` 目录执行 `npm ci` 和 `npm run build`。部署时只需复制生成的 `frontend/dist` 和 `backend`，运行机器无需 Node.js。前端、API 在同一个 HTTP 地址提供服务。

Linux 在项目根目录执行以下命令。

```bash
python3 -m venv .venv
.venv/bin/python -m pip install './backend[evalscope]'
MODELCALIPER_WEB_DIR=frontend/dist .venv/bin/python -m uvicorn model_caliper.api:create_app --factory --host 127.0.0.1 --port 8000
```

Windows PowerShell 在项目根目录执行以下命令。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install './backend[evalscope]'
$env:MODELCALIPER_WEB_DIR = 'frontend/dist'
.\.venv\Scripts\python.exe -m uvicorn model_caliper.api:create_app --factory --host 127.0.0.1 --port 8000
```

两种系统都可通过 `MODELCALIPER_DB_PATH` 和 `MODELCALIPER_DATASET_CACHE_DIR` 指定持久化位置。需要在内网访问时，可让服务监听指定的内网地址。

## 工作台

1. 「模型评估」和「性能测试」都在同一页从上到下显示模型配置、测试方案和测试记录。在「模型配置」直接选用已保存的模型，或填写配置名称、OpenAI 兼容 API 地址和接口接受的模型 ID。地址可用 `http://host:port/v1` 或完整的 `/v1/chat/completions` 地址。接口要求鉴权时，直接填写 API Key。模型与设备信息均为选填，保存的配置可在两种测试中复用。
2. 在模型评估中填任务名称并选择题库。新建方案默认每个子集取 5 题、并发 8、每题评估 1 次，非流式，最大输出由服务端决定。清空样本上限可运行所有可用样本，另设的单库上限仍生效。高级推理参数可以改成合计限题。已有方案按各自配置载入。
3. 在性能测试的「测试方案」中选择测试数据集，再配置并发档位、每档正式请求和预热请求。内置 OpenQA、LongAlpaca 和 ShareGPT 在首次运行时按当前数据源下载，也可使用固定文本、自定义逐行文本或随机 Token。正式计时从预热结束后开始。两种测试共用已保存的模型配置，历史报告保留执行时的配置快照。
4. 启动任务后，页面会跳到「测试记录」。点「查看进度」或「查看报告」打开详情，也可勾选两次已结束的任务进行对比。模型评估按同一题库、样本及生成设置逐题对齐。需要复测时可从报告点「复用配置」，沿用原参数和选题条件。性能测试要求相同的输入、请求数、预热、输出上限和超时，并对齐共有的并发档位。单次结果可导出 HTML、CSV、JSON，对比可导出 HTML、JSON。

带红星的字段必填。在「测试方案」的「方案选择」中，可载入平台提供的[内置测试方案](docs/builtin-test-plans.md)或「我的方案」。内置方案只读，可修改载入的参数后另存。个人方案以任务名称保存在工作台数据库，启动时使用页面上当前选中的模型。

性能测试新建方案默认为 OpenQA，并发 1，正式请求 10，预热 0，输出上限 512。并发 `1, 2, 4` 与请求数 `10, 20, 40` 会依次执行三个档位。默认不限速，填写目标速率后可选泊松到达或固定间隔。最小输出 Token 通过 `min_tokens` 传给模型接口，仅在推理服务支持时填写。

两页的「配置说明与示例」可随时展开。详见[测试配置手册与上游对照](docs/evaluation-reference.md)，含版本依据、统计公式、适用范围和对照测试。

输入长度可按字符筛选，填写服务器上的本地 Tokenizer 目录后改为按输入正文 Token 筛选。随机 Token 模式需要该目录，可通过种子重现输入。新报告按档位记录实际请求输入的哈希，进行对比时会核对各档位的正式请求数和输入。

编辑模型配置时，API Key 留空会保留现有凭据，可以输入新值替换或勾选清除。密钥以加密形式保存在数据库中，解密文件为数据库旁的 `<数据库文件名>.credentials.key`。迁移工作台时保留这两个文件，已保存的密钥不会随测试报告导出。

在「模型配置」选中已保存的模型后可点「删除配置」。删除会清理该配置和保存的密钥，已有报告仍可打开。

## 题库目录

工作台从 EvalScope 安装包的注册索引和官方元数据发现条目。题库列表支持搜索名称、标识、标签和指标，也可按类别、评测能力和下载状态筛选。点题库所在行打开详情，查看官方介绍、主要指标、默认示例和数据子集。点「选用」会打开模型评估并填好题库。顶部可切换中文、英文和浅色、深色，设置保存在当前浏览器。

目录按已安装的 EvalScope 版本展示，通过官方 `load_benchmark_data()` 读取同一发布包的题库信息和中英文介绍。日后升级时一起更新 `backend/pyproject.toml` 的依赖锁定和 `EVALSCOPE_VERSION`，重新安装扩展并重启后端。新条目、标签和介绍随安装包加载。升级时运行目录、缓存和评分回归，再用至少一个新题库验证自动下载、推理和逐题评分。工作台在题库版本中保留 EvalScope 版本，报告保留当时使用的数据快照。

「评测条件」说明当前工作台具备的运行能力。「下载状态」显示这个版本在本机的缓存状态。点「下载」只准备数据，点「选用」只填表，在模型评估页启动任务后才调用模型。「已下载」筛选按本地缓存文件核验，适用于预先下载和首次运行后自动缓存的题库。待接入条目有公开来源时也可缓存源文件。

题库页顶部显示 ModelCaliper 管理的本机题库缓存大小，共用的文件只计一次。在「已下载」中可以单项移除，也可以勾选多项或全选当前筛选结果后批量移除。结果显示已移除的文件大小和未移除的题库。正在评测或下载的题库会被跳过。下次需用时会按需重新准备题库，历史报告和本地导入题库保留。新版 ModelScope 源文件只在准备阶段暂存，外部 SDK 的旧缓存由其原来的工具管理。

可直接运行的条目使用 OpenAI 兼容 Chat Completions 的单轮文本请求，由 EvalScope 适配器提供规则评分。部分题库保留逐题数值指标，报告给出实际获得分数的平均值和可配对样本。超大题库可以按子集抽样，最多取 20,000 道。需要裁判、工具、代码沙盒、多模态或其他指标流程的条目会展示对应评测条件。官方目录的统计题量用于浏览，任务从实际加载的样本确定请求数。

全部官方条目的详情均可下载原生任务配置。原生入口使用同一份官方注册表、适配器和评估器，输出保存到 `.modelcaliper/official-runs`。本地任务 JSON 可以按官方文档配置裁判模型、工具或沙盒等该题库需要的运行条件。传入已保存的模型配置 ID 时，模型地址和 API Key 由 ModelCaliper 读取，下载的配置里没有密钥。原生结果保存在上游报告目录中。

```powershell
.\.venv\Scripts\python.exe -m model_caliper.official_tasks ./benchmark-task.json --deployment-id <模型配置ID>
```

打开目录无需联网。题库页顶部的「题库设置」可选择数据源和导入自定义题库。数据源默认为 ModelScope，可切换到 Hugging Face，选择保存在当前浏览器。手动下载和首次评测都使用所选来源。切换时，所选来源有对应版本的题库会更新到该版本。未声明 Hugging Face 来源的题库需切回 ModelScope。两侧缓存分别保存，切换来源无需重新下载已有缓存。本地导入题库也可继续使用。

默认缓存根目录为 `.modelcaliper/evalscope-cache`，可用 `MODELCALIPER_DATASET_CACHE_DIR` 修改。ModelScope 使用适配器指定的版本，未指定时使用其默认版本。可直接运行的 Hugging Face 题库会在准备时固定上游提交。未显式传 `hub` 的 API 调用仍可使用后端的 `MODELCALIPER_DATASET_HUB` 默认设置。评测报告保存实际使用的来源、版本、样本和数据哈希，两次结果按实际数据校验可比性。

SQLite 保存本次选择的样本、题库版本及内容哈希，并记录每道题的回答和评分。即使后来清理题库文件缓存，已完成的报告仍可查看和比较。样本上限控制本次发送给模型的题数，首次下载仍可能获取整个数据分集。

[EvalScope 基础测试](https://evalscope.readthedocs.io/zh-cn/latest/get_started/basic_usage.html#开始第一次评测) · [EvalScope 官方 LLM 评测集目录](https://evalscope.readthedocs.io/zh-cn/latest/get_started/supported_dataset/llm.html)

「题库」也可导入业务题。需要调整题目或答案时使用新版本。

```json
{
  "id": "business",
  "revision": "v1",
  "cases": [
    {"id": "q1", "prompt": "9 加 8 等于多少？只输出数字。", "expected": "17"},
    {"id": "q2", "prompt": "返回 count 为 2 的 JSON 对象。", "expected": "{\"count\":2}", "scorer": "json"}
  ]
}
```

## 思考模型

在模型的接口选项中声明控制方式。只有确认服务支持对应字段时才选择聊天模板或顶层开关。性能测试页可用 6 次短请求核对开关。模型评估页可从已完成报告的「思考预算试测」重用冻结样本，逐档确认输出预算。默认不增加请求，不更改内置方案。详见[测试配置手册](docs/evaluation-reference.md)。

## 测量口径

- 使用单调时钟，首输出计入思考增量，首正文从第一个可见内容开始。角色、空块和用量帧不启动计时。
- 逐请求保存终止原因和收到的正文。截断、断流、无正文和协议错误单独记录，未完整答题的样本保持未评分。
- Token 统计取端点返回的用量。用量缺失或矛盾时记为未知，成功请求的用量覆盖不全时输出吞吐留空。
- 前端目前每次执行一个任务。服务端记录每次运行的独立 ID、设置快照和逐请求证据。设备遥测、缓存隔离和长时稳定性采集属于后续范围。

## 模拟验证

本地夹具模拟两个部署。可用自带 `starter-qa / v1` 检查评分和报告。

```powershell
.\.venv\Scripts\python.exe backend/tests/fixture_server.py --port 18008
.\.venv\Scripts\python.exe -m unittest discover -s backend/tests -v
```

在「模型配置」添加 `http://127.0.0.1:18008/v1`，模型 ID 分别填 `fixture-bf16` 和 `fixture-int4`，勾选「模拟模型接口」。性能和能力结果均由模拟场景产生。
