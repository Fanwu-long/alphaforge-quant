# AlphaForge Quant

**独立全栈 A 股多因子量化投研与模拟交易系统**  
*GPU-Accelerated A-Share Multi-Factor Research, Point-in-Time Fundamental Engine, Purged Walk-Forward ML & Paper Trading Workstation*

AlphaForge 是一套面向中国 A 股市场、完全本地独立运行的端到端量化研究与交易系统，涵盖 **中证 1800 核心股票池与 Point-in-Time（PIT）财报/分红/事件数据引擎、AST 安全向量化 Alpha DSL、CUDA GPU 批量因子挖掘与自动化 Champion/Challenger 迭代、Purged Walk-Forward 三核集成建模、高仿真 A 股组合回测、事前风控门禁（Pre-Trade Risk Guard）以及 SQLite 持久化模拟盘与定时调度**。

---

## 系统架构

```mermaid
flowchart LR
    A["多源数据采集<br/>Sina / EastMoney / AKShare"] --> B["2D 矩阵数据仓<br/>1,584 股 · PIT 财报/分红/预告"]
    B --> C["AST 安全 Alpha DSL<br/>行业+市值中性化 · HAC t-stat"]
    C --> D["RTX CUDA GPU 挖掘机<br/>三重门禁正交入库"]
    D --> E["Purged Walk-Forward<br/>AlphaNet + LightGBM + Ridge"]
    E --> F["高仿真 A 股回测引擎<br/>T+1开盘 · 涨跌停 · 税费滑点"]
    E --> G["模拟盘与事前风控<br/>SQLite · 9条门禁 · 黑天鹅雷达 · QMT CSV"]
    F --> H["FastAPI + React/ECharts<br/>Web 投研终端 & CLI"]
    G --> H
```

---

## 核心方法论与防过拟合设计

| 维度 | 工程实现细节 | 防范偏差 |
| :--- | :--- | :--- |
| **Point-in-Time 财报与分红** | 27 期连续季报 (`2020Q1–2026Q3`)、7 年现金分红 (`2019–2025`)、31 期业绩预告 (`2019Q1–2026Q3`) 全部严格按 **`公告日 + 1 交易日`** 生效；估值字段严格 T-1 滞后 | 杜绝财报前视偏差 (Look-Ahead Bias) |
| **严格样本内外切分** | 因子挖掘与参数寻优严格限定在 `≤ 2023-12-31`，样本外验真固定在 `2024-01-01` 之后 | 防止数据窥探 (Data Snooping) |
| **Purged Walk-Forward** | 5 折时间序列滚动训练，折间强制保留 **12 个交易日 Embargo 隔离带** | 消除 10D 远期收益标签跨日重叠导致的未来信息泄漏 |
| **Newey-West HAC 检验** | 对重叠持仓期的日度 RankIC 序列计算自相关稳健的 HAC t-statistic 与 p-value | 避免普通 t 检验对重叠收益显著性的 2–3× 虚高 |
| **高仿真 A 股撮合** | 默认 **`T+1 次日开盘价`** 成交，严格执行 A 股 T+1 锁定、100 股整数倍、主板 10% / 创业板 20% / ST 5% 涨跌停不可成交拦截、双边佣金 + 卖出印花税 + 滑点 | 消除收盘价撮合幻觉与不可成交涨跌停失真 |
| **执行 Alpha 优化** | 对模型原始打分引入因果 `EMA(10)` 平滑并配合月度调仓与卖出排名缓冲，将年化换手压降至 ~7.8× | 显著降低 A 股高频换手带来的印花税与冲击成本磨损 |
| **三重门禁 + 实盘风控** | 因子自动入库需同时通过训练门禁、GPU 矩阵正交去重 (`MaxCorr ≤ 0.68`) 与 OOS 显著性门禁；模拟盘内置 9 条事前风控规则与持仓黑天鹅事件雷达 | 防止冗余因子堆砌与实盘单票/异常跌停黑天鹅风险 |

---

## 实验演进与消融对比（2022–2026 · 严格 T+1 开盘 · 全额税费 ON）

所有回测均在相同交易成本设定（佣金 0.03% 最低 ¥5、印花税 0.05%、双边滑点 0.10%、Top-12、单票上限 12%、行业上限 25%）下客观实测：

| 研究阶段 | 股票池规模 | 模型 / 执行机制 | OOS Mean RankIC | OOS 年化 ICIR | 净年化收益 (CAGR) | 相对沪深300超额 | 夏普比率 |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| Baseline | 280 股 (CSI300) | 传统双均线 / 原始量价 | +0.012 | 1.45 | +3.1% | +7.4% | 0.24 |
| Stage 1 | 708 股 (CSI800) | 20 因子 + 20 季 PIT 财报 · Purged LightGBM | +0.034 | 4.60 | +7.33% | +11.61% | 0.49 |
| Stage 2 | 708 股 (CSI800) | 三核集成 (GPU AlphaNet + LGB + Ridge) · 双周调仓 | +0.038 | 5.22 | +9.42% | +13.71% | 0.70 |
| **Stage 3 (Current)** | **1,584 股 (CSI1800)** | **三核集成 (22F 含 PIT 股息率 + GPU 新因子) · 月度 EMA(10)** | **+0.0601** | **8.01** | **+12.39%** | **+16.68%** | **0.79** |

> 注：在 1,584 股全池上，新增的 PIT 现金股息率因子 (`val_div_yield_pit`) 在 2024–2026 样本外实测 RankIC `+0.0344`（B 级）；而稀疏公告类因子 (`evt_preview_score`) 因跨截面覆盖度低在日频选股门禁中被诚实剔除，转为服务于**持仓黑天鹅事件预警雷达** (`backend/core/risk_radar.py`)。

---

## 项目结构

```text
alphaforge-quant/
├── backend/
│   ├── app.py                     # FastAPI REST 后端与 SPA 静态托管
│   ├── api/jobs.py                # 异步后台任务管理器
│   └── core/
│       ├── data_store.py          # 2D 矩阵数据仓 (OHLCV / PIT 财报 / 分红 / 业绩预告 / 市场脉搏)
│       ├── data_doctor.py         # 数据完整性与健康体检审计
│       ├── factor_dsl.py          # AST 安全向量化 Alpha DSL 引擎
│       ├── factor_eval.py         # 行业市值中性化、RankIC/ICIR、HAC t-stat、五分位归因
│       ├── factor_zoo.py          # 内置基本面/红利/量价/事件因子库
│       ├── gpu_engine.py          # PyTorch CUDA 批量因子挖掘 + 残差跨截面 AlphaNet (IC-Loss)
│       ├── ml_engine.py           # Purged Walk-Forward LightGBM / Ridge / ICIR 加权
│       ├── ensemble_engine.py     # 三核集成建模引擎
│       ├── auto_research.py       # 无人值守 GPU 挖掘 -> 三重门禁 -> Champion/Challenger 流水线
│       ├── backtest_engine.py     # 高仿真 A 股向量化回测引擎 (T+1 / 涨跌停 / EMA平滑 / 止损)
│       ├── risk_guard.py          # 9 条事前风控门禁 + QMT/PTrade 报单 CSV 导出
│       ├── risk_radar.py          # 持仓黑天鹅事件与实时舆情风险雷达
│       ├── paper_engine.py        # SQLite 持久化模拟盘引擎
│       └── scheduler.py           # 每日盘后定时同步/调仓 + 周末自动挖掘 + Webhook 推送
├── frontend/                      # React 18 + TypeScript + Vite + Tailwind + ECharts 投研终端
├── scripts/
│   ├── expand_data.py             # 中证 1800 行情 / 5大宽基 / 27期季报 / 7年分红 并发拉取脚本
│   ├── fetch_events.py            # 2019–2026 PIT 业绩预告与股东户数拉取脚本
│   └── run_daily_pipeline.bat     # Windows 计划任务每日盘后执行脚本
├── tests/test_quant_engine.py     # 端到端集成测试 (数据 / DSL / GPU / 回测 / 模拟盘 / 风控API)
├── cli.py                         # 无界面 CLI（doctor / auto-research / daily-pipeline / status）
├── run.py                         # 一键启动生产服务
└── DESIGN.md                      # 前端视觉与交互设计规范
```

---

## 快速开始

### 1. 安装依赖

```bash
python -m venv .venv
# Windows:
.\.venv\Scripts\activate
pip install -r requirements.txt
# 可选（推荐）：安装 CUDA 版 PyTorch 以启用 GPU 因子挖掘与 AlphaNet 训练
pip install torch --index-url https://download.pytorch.org/whl/cu128
```

### 2. 拉取 A 股核心行情、PIT 财报、分红与事件数据

```bash
python scripts/expand_data.py --workers 8
python scripts/fetch_events.py yjyg
```

### 3. 构建前端并启动终端

```bash
cd frontend && npm install && npm run build && cd ..
python run.py
```

访问 `http://127.0.0.1:8000`（OpenAPI 文档：`http://127.0.0.1:8000/docs`）。

### 4. CLI 自动化研究与单元测试

```bash
# 系统数据健康体检
python cli.py doctor

# 运行一轮 RTX GPU 自动因子挖掘 + 三核挑战者训练与冠军对决
python cli.py auto-research --candidates 400 --auto-bind

# 运行端到端测试套件
pytest -v tests/test_quant_engine.py
```

---

## 已知局限性 (Known Limitations)

为保持量化研究的诚实与透明，特明确说明当前版本的已知边界：

1. **幸存者偏差 (Survivorship Bias)**：免费公开数据源（Sina / EastMoney）仅提供当前最新中证指数成分股列表，历史回测未包含 2020–2025 年间已退市或被剔除的成分股。若接入商业历史成分快照与退市股票库（如 Tushare Pro / JoinQuant / Wind），底层 `DataStore` 的 2D `(Date × Code)` 架构与 `tradable` 掩码可直接无缝兼容。
2. **日频粒度与盘口冲击模型**：当前为日频 OHLCV + 次日开盘撮合 + 固定比例滑点，暂未引入分钟级 VWAP 拆单执行与动态盘口流动性冲击模型。
3. **声明**：本项目仅用于个人量化研究、学术交流与模拟盘验证，不构成任何投资建议。

## License

MIT License
