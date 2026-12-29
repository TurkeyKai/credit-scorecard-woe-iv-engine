# WoE / IV Credit Scorecard & Local LM Studio Risk Engine (`credit-scorecard-woe-iv-engine`)

> **Beginner-Friendly Bilingual Guide (English Primary + 中文详解)**  
> A **zero-dependency pure-Python** retail credit risk scorecard engine implementing **Weight of Evidence (WoE)**, **Information Value (IV)** feature screening, **IRLS Logistic Regression**, **PDO (Points-to-Double-Odds) 300–850 credit score scaling**, **ROC AUC / Gini / KS**, and native **local LM Studio (`http://localhost:1234/v1`)** Credit Committee narratives with automatic offline fallback.  
> 零依赖纯 Python 银行级信用评分卡引擎，完整实现 **WoE 证据权重、IV 信息值筛选、IRLS 逻辑回归、PDO（300–850 分）标准评分映射、AUC/Gini/KS 检验**，并原生支持连接本地 **LM Studio** 自动撰写信审委员会风险简报（离线自动回退，隐私数据绝不上云）。

---

## Step-by-Step Quickstart | 零基础分步运行指南

```bash
# 1. Clone the repository | 克隆仓库
git clone https://github.com/TurkeyKai/credit-scorecard-woe-iv-engine.git
cd credit-scorecard-woe-iv-engine

# 2. Run all 6 unit tests (including mocked LM Studio HTTP + offline fallback) | 运行单元测试
PYTHONPATH=src python3 -m unittest discover -s tests -v

# 3. Run offline & generate warm SVG HTML report | 生成暖色调评分卡报告
PYTHONPATH=src python3 -m credit_scorecard --report docs/sample_scorecard_report.html

# 4. (Optional) Connect your local LM Studio server on port 1234 | 连接本地 LM Studio
PYTHONPATH=src python3 -m credit_scorecard --lm-studio --report docs/sample_scorecard_report.html
```

---

## Author | 作者

**Kai Teng (滕凯)** — Honours B.Sc. Specialist in Actuarial Science, University of Toronto · SOA Affiliate Member · [Portfolio](https://turkeykai.github.io)
