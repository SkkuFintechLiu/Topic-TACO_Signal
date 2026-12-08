# Topic-TACO Signal：政策文本与市场反应分析

本项目将公开政策文本（政治人物推文）与美股市场数据匹配，分析政策消息发布前后的市场反应。项目把文本清洗、情绪识别、主题分类和事件检测组织成一条可复现的数据流程，并用事件研究法计算各资产在事件窗口内的累计异常收益（CAR）。

项目服务于「政策事件与市场风险重新定价」研究：将政策事件划分为威胁、正式退让前与正式退让三个阶段，比较各阶段的市场定价反应，并用历史样本与随机化检验评估收益模式能否复现。

## 方法流程

1. **文本处理**：去重、清洗推文，计算互动权重。
2. **情绪识别**：使用 FinBERT 识别正面 / 负面 / 中性情绪，结合文本嵌入构造 TACO 信号。
3. **主题分类**：标注贸易关税、利率与美联储、中国冲突、科技监管、国防安全等政策主题。
4. **事件检测**：识别信号峰值并按时间窗去重，形成事件列表。
5. **市场反应**：基于 CAPM 与 Fama–French 三因子模型计算异常收益与 CAR，按资产和行业汇总，并进行统计检验与回归分析（OLS、固定效应、Fama–MacBeth）。

## 项目结构

```
taco/
  nlp/       文本清洗、FinBERT 情绪、嵌入、主题分类
  signals/   TACO 信号与质量评分
  events/    峰值检测与事件去重
  finance/   CAPM、Fama–French 因子、行情与宏观数据
  stats/     统计检验
  cli/       命令行入口
```

## 使用方法

```bash
pip install -r requirements.txt
# 使用 WRDS 数据时设置环境变量 WRDS_USERNAME / WRDS_PASSWORD

python -m taco.cli.run_inference --tweets data/raw/tweets.csv --out data/processed/tweets_features.csv
python -m taco.cli.detect_events --features data/processed/tweets_features.csv --out data/processed/events_deduped.csv
python -m taco.cli.compute_car   --events data/processed/events_deduped.csv --assets SPY --out data/results/car_results.csv
python -m taco.cli.stats         --car data/results/car_results.csv --out data/results/stats_summary.csv
python -m taco.cli.sector_stats  --car data/results/car_results.csv --out data/results/sector_stats.csv --plots_dir data/results/plots
```

多资产示例：`--assets NVDA,AAPL,AMZN,TSLA,PFE,UNH,GOOG,META,BTC-USD`。

## 技术栈

Python · pandas · transformers（FinBERT）· sentence-transformers · statsmodels · scikit-learn · yfinance · WRDS

> 本项目用于学术研究，不构成投资建议。
