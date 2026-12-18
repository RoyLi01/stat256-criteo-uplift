# STAT 256 · 固定广告投放名额下的个性化决策

[英文报告](report.pdf) · [演示文稿](presentation/Criteo.pdf) · [讲稿](presentation/Criteo_Speaker_Script.md) · [结果表](results/)

当广告竞价资格有限时，按条件平均处理效应（CATE）挑选用户，能比按访问概率排序多带来多少访客？报告用真实访问和转化标签，扩展了 [Diemert et al.](https://arxiv.org/abs/2111.10106) 第 5.2 节的研究设计。没有使用论文第 5.3 节的模拟标签。

## 主要结果

下表均为每 10 万名候选用户的估计新增访客。前三列各自相对全员不投放，最后一列是同一批测试用户上的策略差。结果保留一位小数，差值在舍入前计算。

| 名额 | 随机 | 按投放后访问概率 | TARNet | TARNet 减访问概率策略，配对 95% 区间 |
|---|---:|---:|---:|---:|
| 20% 主分析 | 145.4 | 651.1 | 653.6 | 2.5 [−21.9, 27.0] |
| 10% 探索分析 | 72.7 | 499.5 | 578.7 | 79.2 [50.0, 108.5] |

验证集按 20% 名额下的访问增量选择 TARNet，独立测试集上不再换模型。20% 时因果森林点估计略高，和 TARNet 的差异不明确。10% 时值得开展新的线上策略对照实验。区间为逐点区间，未对多次比较校正。用 499 次配对重抽样重新确定排序边界，两个结论均保持。

这里的预算按等成本投放资格数计算。数据没有实际竞价成本、订单金额、广告主 ID，无法确认真实 ROI 或按广告主聚类计算标准误。处理变量是随机投放资格，实际曝光不参与训练。全覆盖的原始访问率差为 1.041 个百分点，AIPW 调整后约为 0.727 个百分点。公开文件中分组与特征存在小幅关联，绝对收益应谨慎解读。调整需要特征在处理前测量、条件可交换性、重叠和无干扰等假设。

## 运行

在仓库根目录使用 Python 3.11。报告、幻灯片和汇总结果可直接查看。以下命令安装依赖并运行四项无需下载数据的估计方法测试。

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v test_project.Estimation
```

快速演示会先下载并打乱全量数据，再取 10 万行运行，结果写入独立的 `run_100000/` 目录。小样本仅用于检查流程。

```sh
python run.py --n 100000 --reps 49
```

完整复现会重建模型分数，更新 `results/` 下的分析结果并运行全部测试。此后可以用 `python run.py --evaluate-only` 复用分数重新评估，或用 `python -m unittest -v test_project` 单独运行全部测试。

```sh
python run.py --prepare
```

首次运行若缺少数据会调用 curl 从公共地址下载。macOS 如缺少 OpenMP，可安装 libomp。完整项目预留约 3 GB 磁盘。本机使用 16 GB 内存和 CPU 跑通。正式英文论文采用 LaTeX 和 BibTeX，正文在 [report.tex](report.tex)，文献在 [references.bib](references.bib)。矢量图已随附。直接编译无需训练模型。也可将 [独立源码包](latex-source.zip) 上传至 Overleaf，主文件选择 report.tex，编译器使用 pdfLaTeX。

~~~sh
latexmk -pdf -interaction=nonstopmode -halt-on-error report.tex
~~~

报告中的数值和解释对应提供的全量结果。修改数据、模型或随机种子后，需要核对正文和表格。运行 report.py 等价于执行上面的编译命令。图表由 paper_figures.py 生成，源数据见 results 中的聚合表。完整运行 run.py 也会生成事后分解和矢量图，随后可单独编译报告。

幻灯片可用 [Beamer 源文件](presentation/Criteo.tex) 和随附矢量图编译，也可以在 Overleaf 导入 [幻灯片源码包](presentation/Criteo_LaTeX.zip)。

## 对照代码阅读

1. [prepare.py](prepare.py) 校验完整压缩包，按种子 256 打乱全部 13,979,592 条记录，按 60/20/20 切分。原始文件开头都是投放组，不要直接读前若干行做实验。
2. [train.py](train.py) 用 f0–f11 训练 LightGBM T-Learner、分块诚实因果森林与 PyTorch TARNet。访问为排序目标，转化用于次要评估。按投放后访问概率排序与 T-Learner 共享同一个投放组模型。
3. [overlap.py](overlap.py) 用训练数据预测分配概率，输出测试集分组可预测性和重叠诊断。
4. [evaluate.py](evaluate.py) 验证集选模型，测试集按名额取前 k 名。先构造每人的 AIPW 分数，再乘以入选指示变量，在全部候选用户中平均。随机基线使用 k/n。固定分配概率为 0.85，同时用拟合倾向得分做敏感性分析。
5. [bootstrap.py](bootstrap.py) 对同批用户重抽样，按各自排名重新选足名额。仅评估已训练策略，区间不包含重新训练的不确定性。
6. [figures.py](figures.py) 从表格生成 6 张图。[test_project.py](test_project.py) 独立检查策略差、分组、并列排序、重抽样、端点和原始增量。
7. [disagreement.py](disagreement.py) 分解只被一种策略选中的用户，估计两个覆盖率的配对差中之差。见 [名单分解](results/disagreement.csv) 和 [覆盖率对比](results/quota_difference.csv)。这部分为事后分析。

## 结果索引

- [策略增量](results/policy.csv) 的 gain 为 AIPW，raw 为子组均值差乘入选比例。selected 为测试集真实名额。
- [配对比较](results/contrasts.csv) 的 gain_diff 为策略减基线，adjusted_diff 替换为模型估计的分配概率。[重抽样区间](results/bootstrap.csv) 对应两个重点名额。
- [平均效应](results/ate.csv) 采用概率单位。[分位组](results/deciles.csv) 和 [异质性](results/heterogeneity.csv) 采用百分点。Response 的 prediction 为访问概率，其他模型的 prediction 为访问增量，均按访问分数排序。
- [稳健性](results/sensitivity.csv)、[可不填满预算](results/positive_only.csv)、[增量曲线面积](results/area.csv) 和 [图表](results/figures/) 供扩展分析使用。面积使用覆盖比例 0–1 的梯形积分。
- [验证集结果](results/validation.csv)、[分组计数](results/groups.csv)、[特征平衡](results/balance.csv)、[倾向得分诊断](results/overlap.json) 可追溯分析。scores 缓存按验证集、测试集顺序保存。因果森林保存预测分数，重新预测新数据需重训森林。

## 数据出处

[公开发布页](https://github.com/maks-sh/scikit-uplift-data/releases/tag/criteo-v1) · [字段及版本说明](https://www.uplift-modeling.com/en/latest/tutorials/criteo-uplift-data-analysis.html) · [校验值来源](https://github.com/maks-sh/scikit-uplift/blob/master/sklift/datasets/datasets.py)

镜像标签 criteo-v1 是镜像版本号。文件 criteo.csv.gz 对应论文中的 12 特征、含 exposure 的约 1,398 万行版本，MD5 为 d2236769ef69e9be52556110102911ec。仓库不包含原始数据、虚拟环境和用户级分数缓存。
