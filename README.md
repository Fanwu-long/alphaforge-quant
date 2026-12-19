<div align="center">
  <img src="frontend/public/assets/alpha-prism.jpg" alt="AlphaForge Quant" width="84" style="border-radius: 16px;" />

  <h1>AlphaForge Quant</h1>

  <p>
    <strong>全栈 A 股多因子量化投研与模拟交易终端</strong><br/>
    <em>GPU-Accelerated A-Share Multi-Factor Research, Point-in-Time Fundamentals, Purged Walk-Forward ML &amp; Paper Trading Workstation</em>
  </p>

  <p>
    <a href="tests/test_quant_rigor_offline.py">
      <img src="https://img.shields.io/badge/Quant%20Rigor%20Tests-8%2F8%20passing-0E8A5D?style=flat" alt="Offline Quant Rigor Tests" />
    </a>
    <a href="tests/test_quant_engine.py">
      <img src="https://img.shields.io/badge/CSI%201800%20E2E-5%2F5%20passing-0E8A5D?style=flat" alt="CSI 1800 E2E Tests" />
    </a>
    <a href="https://github.com/Fanwu-long/alphaforge-quant/releases/tag/v3.1.0">
      <img src="https://img.shields.io/badge/release-v3.1.0-1B4F9C?style=flat" alt="Release v3.1.0" />
    </a>
    <img src="https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white" alt="Python 3.12+" />
    <img src="https://img.shields.io/badge/PyTorch-CUDA%2012.8-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch CUDA" />
    <img src="https://img.shields.io/badge/FastAPI-React%2018%20%2B%20ECharts-0F766E" alt="FastAPI + React" />
    <a href="LICENSE">
      <img src="https://img.shields.io/badge/License-MIT-475569" alt="MIT License" />
    </a>
  </p>

  <p>
    <a href="#核心亮点">核心亮点</a> ·
    <a href="#系统架构">系统架构</a> ·
    <a href="#防未来函数与统计严谨性v310">严谨性保障</a> ·
    <a href="#实验演进与消融对比">消融实测</a> ·
    <a href="#快速开始">快速开始</a> ·
    <a href="#已知局限性-known-limitations">已知边界</a>
  </p>
</div>

<br/>

<div align="center">
  <img src="docs/images/terminal-overview.png" alt="AlphaForge Quant Terminal Overview" width="100%" style="border-radius: 8px; border: 1px solid #e2e8f0;" />
  <p><sub>AlphaForge 投研终端实拍：中证 1800 核心池（1,584 股）· 策略净值/回撤/年度归因 · 实时仓位分布 · 五大宽基风格轮动 · 持仓黑天鹅事件雷达</sub></p>
</div>

---

## 核心亮点

<table>
  <tr>
    <td width="50%" valign="top">
      <h3>1. 中证 1800 全池与严格 PIT 数据仓</h3>
      <ul>
        <li>覆盖 <b>1,584 只核心 A 股</b>（沪深300 + 中证500 + 中证1000）× <b>1,688 交易日</b>、125 个行业与五大宽基指数。</li>
        <li><b>27 期连续季报</b>（2020Q1–2026Q3）、<b>7 年现金分红</b>（<code>div_yield_pit</code>）与 <b>31 期业绩预告</b>全部按 <code>公告日 + 1 交易日</code> 严格 Point-in-Time 对齐。</li>
        <li>内置 <code>DataDoctor</code> 数据体检审计与多进程盘后全池增量同步。</li>
      </ul>
    </td>
    <td width="50%" valign="top">
      <h3>2. CUDA GPU 批量挖掘与三核集成</h3>
      <ul>
        <li>AST 安全向量化 <b>Alpha DSL</b>（杜绝 <code>eval</code> 注入），支持行业 + 市值双中性化与 Newey-West HAC 显著性检验。</li>
        <li>PyTorch CUDA 批量张量因子挖掘 + 三重防过拟合门禁正交去重自动入库（<code>MaxCorr ≤ 0.68</code>）。</li>
        <li><b>Purged Walk-Forward（5 折 + 12 日 Embargo）</b>训练 <code>Residual AlphaNet (IC-Loss) + LightGBM + Ridge</code> 三核集成。</li>
      </ul>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <h3>3. 高仿真 A 股开盘撮合与执行 Alpha</h3>
      <ul>
        <li>默认 <b><code>T+1 次日开盘价</code></b> 成交，开盘涨跌停严格按 <code>open[t] / close[t-1]</code> 判定（零收盘价前视）。</li>
        <li>完整执行 A 股 T+1 锁定、100 股整数倍、板块差异化涨跌停（10%/20%/ST 5%）及双边佣金、印花税、滑点。</li>
        <li>因果 <b><code>EMA(10)</code> 打分平滑 + 月度调仓</b>压降换手磨损，同步输出 <code>Excess IR</code>、<code>Tracking Error</code> 与 <code>Size Z-Score</code> 风格归因。</li>
      </ul>
    </td>
    <td width="50%" valign="top">
      <h3>4. 实盘级风控、模拟盘与黑天鹅雷达</h3>
      <ul>
        <li><b>9 条事前风控门禁</b>（单票/行业集中度、T+1 可卖、100 股整手、涨跌停/停牌拦截）+ <b>SQLite 持久化模拟盘</b>。</li>
        <li>一键导出 <b>QMT / PTrade 标准报单 CSV</b>，支持盘后定时调度、周末自动挖掘与飞书/企微/钉钉 Webhook 推送。</li>
        <li>纯 HTTP 并发 <b>持仓黑天鹅事件雷达</b>，实时监控持仓暴跌、跌停、业绩预亏与东财高危舆情。</li>
      </ul>
    </td>
  </tr>
</table>

---

## 系统架构

```mermaid
flowchart LR
    A["多源数据采集<br/>Sina · EastMoney · AKShare"] --> B["2D 矩阵数据仓<br/>1,584 股 · PIT 财报 / 分红 / 预告"]
    B --> C["AST 安全 Alpha DSL<br/>行业+市值中性化 · HAC 检验"]
    C --> D["RTX CUDA 因子挖掘机<br/>3-Way Lockbox · 三重门禁正交入库"]
    D --> E["Purged Walk-Forward<br/>AlphaNet + LightGBM + Ridge"]
    E --> F["高仿真 A 股回测引擎<br/>T+1开盘 · 开盘涨跌停 · EMA(10)"]
    E --> G["模拟盘与风控中心<br/>SQLite · 9条门禁 · 黑天鹅雷达 · QMT CSV"]
    F --> H["FastAPI + React/ECharts<br/>Web 投研终端 &amp; Headless CLI"]
    G --> H
```

---

## 防未来函数与统计严谨性（v3.1.0）

| 维度 | 工程实现细节 | 防范偏差 |
| :--- | :--- | :--- |
| **Point-in-Time 对齐** | 27 期季报、7 年现金分红、31 期业绩预告严格按 **`公告日 + 1 交易日`** 生效；估值字段 T-1 滞后 | 杜绝财报与分红前视偏差 (Look-Ahead Bias) |
| **三段式严格切分** | 自主研究流水线执行 `Train (≤ 2022)` → `Validation (2023，因子门禁与 Champion 晋级)` → `Lockbox OOS (2024+，封存仅作最终报告)` | 彻底杜绝因子筛选与冠军晋级对样本外的数据窥探 |
| **Purged Walk-Forward** | 5 折时间序列滚动训练，折间强制保留 **12 个交易日 Embargo 隔离带** | 消除 10D 远期收益标签跨日重叠导致的未来信息泄漏 |
| **非重叠周期年化 & HAC** | 对 10D 重叠持仓期日度 RankIC 统一采用非重叠年化 `ICIR × √(252 / horizon)` 与 Newey-West 长期方差 `ann_icir_hac` / `t_stat_hac` | 消除直接乘 `√252` 造成的 `√10 ≈ 3.16×` 膨胀与普通 t 检验虚高 |
| **开盘集合竞价涨跌停** | `next_open` 撮合严格使用 **`open[t] / close[t-1]`** (`open_limit_up` / `open_limit_down`) 拦截委托 | 消除用当日收盘涨跌停反推早盘成交的前视泄漏 |
| **零前视自动化 CI 门禁** | `tests/test_quant_rigor_offline.py` 内含逐位前缀不变性测试（修改未来任意价格/财报，历史因子矩阵零比特变化） | 每次提交自动验证零未来函数与统计口径一致性 |

---

## 实验演进与消融对比

> 统一口径：`2022-01-01 → 2026-12-18` · 严格 **`T+1 次日开盘价`** 撮合 · 佣金 `0.03%`（最低 ¥5）+ 印花税 `0.05%` + 双边滑点 `0.10%` · `Top-12` · 单票权重 `≤ 12%` · 单行业权重 `≤ 25%`。

| 研究阶段 | 股票池规模 | 模型 / 执行机制 | OOS 10D Mean RankIC | 非重叠年化 ICIR (`×√25.2`) | 净年化收益 (CAGR) | 相对沪深300超额 | 夏普比率 |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| Baseline | 280 股 (CSI300) | 传统双均线 / 原始量价 | +0.0120 | 0.46 | +3.10% | +7.40% | 0.24 |
| Stage 1 | 708 股 (CSI800) | 20 因子 + 20 季 PIT 财报 · Purged LightGBM | +0.0340 | 1.45 | +7.33% | +11.61% | 0.49 |
| Stage 2 | 708 股 (CSI800) | 三核集成 (GPU AlphaNet + LGB + Ridge) · 双周调仓 | +0.0382 | 1.65 | +9.42% | +13.71% | 0.70 |
| **Stage 3 (v3.1)** | **1,584 股 (CSI1800)** | **三核集成 (22F 含 PIT 股息率 + GPU 因子) · 月度 EMA(10)** | **+0.0601** | **2.53** | **+12.39%** | **+16.68%** | **0.79** |

> **口径说明**：10 日滚动收益相邻交易日存在 9/10 重叠，按独立日频 `×√252` 折算会导致约 `√10 ≈ 3.16×` 膨胀（如 Stage 3 原始值 `8.01`）。`v3.1.0` 起全面统一为非重叠周期年化 `ICIR × √(252 / 10)`（真实年化 **`2.53`**），并同步提供 Newey-West 长期方差 `ann_icir_hac`。此外，稀疏公告类因子 (`evt_preview_score`) 因跨截面覆盖度低在选股门禁中被诚实剔除，转为服务于**持仓黑天鹅事件预警雷达** (`backend/core/risk_radar.py`)。

---

## 项目结构

```text
alphaforge-quant/
├── backend/
│   ├── app.py                      # FastAPI REST 后端与 SPA 静态托管
│   ├── api/jobs.py                 # 异步后台任务调度器
│   └── core/
│       ├── data_store.py           # 2D 矩阵数据仓 (OHLCV / PIT 财报 / 分红 / 业绩预告 / 市场脉搏)
│       ├── data_doctor.py          # 数据完整性与健康体检审计
│       ├── factor_dsl.py           # AST 安全向量化 Alpha DSL 引擎
│       ├── factor_eval.py          # 行业市值中性化、非重叠 AnnICIR、HAC t-stat、五分位归因
│       ├── factor_zoo.py           # 基本面 / 红利 / 量价 / 事件因子库
│       ├── gpu_engine.py           # PyTorch CUDA 批量因子挖掘 + Residual AlphaNet (IC-Loss)
│       ├── ml_engine.py            # Purged Walk-Forward LightGBM / Ridge / ICIR 加权
│       ├── ensemble_engine.py      # 三核集成建模引擎
│       ├── auto_research.py        # 3-Way Lockbox 自动挖掘 -> 三重门禁 -> Champion/Challenger
│       ├── backtest_engine.py      # 高仿真 A 股向量化回测引擎 (开盘涨跌停 / EMA平滑 / 归因)
│       ├── risk_guard.py           # 9 条事前风控门禁 + QMT/PTrade 报单 CSV 导出
│       ├── risk_radar.py           # 持仓黑天鹅事件与实时舆情风险雷达
│       ├── paper_engine.py         # SQLite 持久化模拟盘引擎
│       └── scheduler.py            # 每日盘后定时同步/调仓 + 周末自动挖掘 + Webhook 推送
├── frontend/                       # React 18 + TypeScript + Vite + Tailwind + ECharts 投研终端
├── scripts/
│   ├── expand_data.py              # 中证 1800 行情 / 5大宽基 / 27期季报 / 7年分红 并发拉取脚本
│   ├── fetch_events.py             # 2019–2026 PIT 业绩预告与股东户数拉取脚本
│   ├── run_ci.py                   # 一键运行离线严谨度测试门禁
│   └── run_daily_pipeline.bat      # Windows 计划任务盘后自动执行脚本
├── tests/
│   ├── test_quant_rigor_offline.py # 8/8 离线统计严谨度与零前视证明测试 (~3.5s)
│   └── test_quant_engine.py        # 5/5 全量 CSI 1800 + RTX GPU + API 端到端集成测试
├── cli.py                          # 无界面 CLI（doctor / auto-research / daily-pipeline / status）
├── run.py                          # 一键启动生产服务
└── DESIGN.md                       # 终端视觉与交互设计规范
```

---

## 快速开始

### 1. 环境安装

```bash
git clone https://github.com/Fanwu-long/alphaforge-quant.git
cd alphaforge-quant

python -m venv .venv
# Windows: .\.venv\Scripts\activate  |  Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

# 可选（推荐）：安装 CUDA 版 PyTorch 以开启 GPU 批量因子挖掘与 AlphaNet 加速
pip install torch --index-url https://download.pytorch.org/whl/cu128
```

### 2. 一键运行离线零前视测试（无需下载行情数据，约 3.5 秒）

```bash
python scripts/run_ci.py
```

### 3. 拉取中证 1800 行情、PIT 财报、现金分红与事件数据

```bash
python scripts/expand_data.py --workers 8
python scripts/fetch_events.py yjyg
```

### 4. 构建前端并启动投研终端

```bash
cd frontend && npm install && npm run build && cd ..
python run.py
```

启动后访问 **`http://127.0.0.1:8000`**（Swagger API 文档：`http://127.0.0.1:8000/docs`）。

### 5. Headless CLI 常用命令

```bash
python cli.py doctor                                    # 全库健康度体检
python cli.py auto-research --candidates 400 --auto-bind # GPU 自动挖掘与冠军迭代
python cli.py daily-pipeline --sync-data                # 盘后增量同步 + 模拟盘自动调仓
pytest -v tests/test_quant_engine.py                    # 全量 CSI 1800 端到端集成测试
```

---

## 已知局限性 (Known Limitations)

1. **幸存者偏差 (Survivorship Bias)**：当前使用免费公开接口（Sina / EastMoney）拉取最新中证成分股，未包含 2020–2025 年间已退市或被剔除的成分股。底层 `DataStore` 的 2D `(Date × Code)` 矩阵与 `tradable` 掩码架构已预留完整接口，接入商业历史成分快照与退市股票库（如 Tushare Pro / Wind / RiceQuant）即可无缝消除。
2. **日频撮合与冲击成本**：当前采用日频 OHLCV + 次日开盘价撮合 + 固定比例滑点，暂未引入分钟级 VWAP 拆单执行与动态盘口冲击成本模型。
3. **免责声明**：本项目仅用于个人量化投研、学术交流与模拟盘验证，不构成任何投资建议。

## License

Released under the [MIT License](LICENSE).
