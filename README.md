# FIRE Plan Simulation（台灣 Lean-FIRE 回測）

模擬台灣稅務居民的提早退休計畫：在歷史行情下，用「雙門檻護欄（靈感來自 Guyton-Klinger，固定提領率門檻 + 單年砍預算）+ 3 年現金帳篷 + 通膨指數化兼職（Barista FIRE）退路」能不能撐下去，以及要準備多少資產。

> 所有結果都是歷史回測，樣本小、有後見之明，**不是投資建議**。
>
> **互動圖表與完整解讀：** [jerry0815.github.io/fire/](https://jerry0815.github.io/fire/)（由本 repo 自動同步更新）

## 專案結構

| 路徑 | 內容 |
| :--- | :--- |
| `src/`（`accumulation.py`、`decumulation.py`、`guyton_klinger.py`、`backtest.py`…） | **年度引擎**：累積期加上 50 年滾動提領期回測（cFIREsim 式），另附經典 Guyton-Klinger (2006) 對照。規格見 `spec.md` |
| `src/daily/` | **日度引擎**：給趨勢策略用。包含成本基礎追蹤、台灣 AMT、12 月獲利實現、5bp 換手成本，以及依「資產 ÷ 年開銷」倍數混合高風險和低風險子組合 |
| `config/scenarios.yaml` | 6 個生活費情境：單身、夫妻、夫妻 + 1 孩（22 年限期育兒費），各分台北／台中 |
| `data/historical_returns*.csv` | 年度報酬資料集（1970–2025，美股與 VT 代理） |
| `data/daily/raw_prices.csv` | 日度價格快取（至 2026-12-18），來自 Yahoo Finance 和月度黃金價格 |
| `research/` | 日度研究腳本，輸出在 `docs/research/results/` |
| `docs/research/` | 研究報告 |
| `tests/` | pytest 單元測試 |

## 安裝與執行

```bash
pip install -r requirements.txt

# 年度引擎
python run_analysis.py                 # 各情境的回測結果（需先填入 config/scenarios.yaml 的初始資產與月收入）
python run_wr_analysis.py              # 提領率 vs 成功率
python run_years_worked_analysis.py    # 多工作幾年能換到多少安全度
python run_required_capital.py         # 各情境需要的 FIRE 資產
python run_gk_comparison.py            # 雙門檻護欄 vs 經典 Guyton-Klinger 比較

# 日度研究（重現方式見 docs/research/FIRE_research_round2.md 第 6 節）
python research/strategy_stats.py
python research/t1_lifecycle.py
python research/t1_frontier.py
python research/t2_fire.py
python research/t2_robust.py

python -m pytest -q
```

共用的護欄與模擬參數在 `src/config.py`：
- 退休年限：`HORIZON_YEARS = 50` 年；VT 扣成本拖累 `VT_NET_DRAG = 0.7%`（內扣 0.06% + 股息預扣稅 30%）。
- tier1：提領率 ≥ 4.8% 時砍預算 30%。
- tier2：提領率 ≥ 7% 時砍預算 30%，並兼職年收入 24 萬（今日幣值，隨通膨指數化）。
- 現金帳篷：3 年開銷，提領時先用。

## 網站資料（Website data）

[jerry0815.github.io](https://jerry0815.github.io/fire/) 的 `/fire/` 頁面數字由本 repo 產生：

```bash
python scripts/export_site_data.py --out <dir>   # 只需要 numpy、pandas、pyyaml，約 40 秒
```

- `fire.json`：各情境需要的 FIRE 資產（`run_required_capital.py`）、提領率 vs 成功率（單身・台北、VT 扣成本）、敏感度分析、雙門檻 vs Guyton-Klinger（`run_gk_comparison.py`）。全部用年度引擎即時計算。
- `fire_allocation.json`：D 比重摘要（`docs/research/FIRE_research_round2.md` 中「可承受的最大回撤」那張表）和低風險策略表（`docs/research/results/` 的 CSV）。
- 格式（schema v1 envelope）見網站 repo 的 `DATA_CONTRACT.md`；網站顯示的中文標籤放在 exporter 裡。
- push 到 master 時，`.github/workflows/notify-site.yml` 會通知網站重建（需要 secret `SITE_DISPATCH_TOKEN`；沒設就跳過，網站仍每天自動更新）。

## 研究結果摘要

### 第一輪：`docs/research/FIRE_research_handoff.md`（在 trade_bot 完成）
- **累積期：** 用 trade_bot 的 D 策略（3x NDX、NDX 和 S&P 雙訊號 ATR 帶、8% 停損）。資產 1000 萬、年開銷 50 萬時，10 年內達到 3000 萬的機率約 82%。
- **退休倍數：** 30 倍是技術門檻，35–40 倍才安心。
- **達標後：** 不要全放 VT，也不要 60/40。改用趨勢訊號操作 1x 標的：A1（D 訊號 → S&P 1x）或 VTATR_bond。

### 第二輪：`docs/research/FIRE_research_round2.md`（本 repo 的日度引擎）

**主題 1：幾倍開銷可以靠 D 穩定成長**
- **25 倍是門檻，30 倍才乾淨。** 20 倍時提領率 5%，第一年就會觸發護欄砍預算。
- **30 倍以上，D 放多少取決於能承受多大的回撤，跟倍數關係不大：**

  | 可承受的最大回撤 | D 比重 | 20 年實質成長中位（原始 D / D 打折到年化約 15%） |
  | :--- | :--- | :--- |
  | −25% | 10–20% | 2.9–5.0 倍 / 2.5–3.2 倍 |
  | −35% | 約 30% | 5.8–6.9 倍 / 3.7–4.5 倍 |
  | −45% | 約 50%（CPPI，底線 25 倍） | 9–10 倍 / 4–5 倍 |

- **建議做法：30 倍以上放 30% D、70%（A1 + VTATR_bond 各半），每月再平衡。** 原始 D 和打折後的 D 都通過穩定條件，最差回撤約 −31～−34%。
- 在 20–30 倍時全放 D，實質資產跌破起始 2/3 的機率是 25–45%。

**主題 2：比全放 VT 風險更低、Sharpe 更高的策略**（1993–2026）

| 策略 | 年化 | Sharpe（超額） | 最大回撤 | 2009 年後 Sharpe |
| :--- | ---: | ---: | ---: | ---: |
| VT 買進持有（對照） | 8.1% | 0.43 | −59% | 0.58 |
| **VTATR_bond + 永久組合，各半** | 7.8% | **0.78** | −12% | **0.76** |
| A1 + VTATR_bond + GTAA4，三等分 | 7.9% | 0.72 | −11% | 0.66 |
| VTATR_bond + 20% 黃金 | 8.8% | 0.72 | −18% | 0.66 |
| SPXATR_bond | 10.0% | 0.69 | −24% | 0.72 |
| 永久組合（完全不用訊號） | 6.3% | 0.70 | −17% | 0.79 |

- **3000 萬起、20 年：** 上述策略實質資產跌破 2/3 的機率都是 0%。VT 是 65%（年開銷 50 萬）和 83%（年開銷 100 萬）。
- **不推薦：** 波動率目標、不加槓桿的風險平價、All Weather、60/40。
- **注意：** 前後兩半樣本的 Sharpe 排名幾乎不相關（相關係數 −0.14）。建議組合兩到三套獨立的方法，不要押單一策略。

### 主要限制
- NDX 這 30 年的後見之明。
- 20 年期的起點只有 1993–2006。
- VT 在 2008 年前、黃金在 2001 年前是拼接或插值的資料。
- 沒有模擬匯率、美國遺產稅，也沒有拿 AMT 跟一般所得稅比較取高者。

詳細內容見各份研究報告。
