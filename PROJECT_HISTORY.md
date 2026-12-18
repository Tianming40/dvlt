# 项目总索引：从 DVLT 循环的崩溃，到残差驱动的优化器（2026-10-09 → 2026-12-17）

**最终目标：** 基于 DVLT（Déjà View looped transformer）做流式 3D 重建。路线分三步：先弄清 K 超出训练预算后的崩溃 → 做一个由残差驱动、可以无限次调用的循环 → 新帧加入即可流式重建。

本文件是**索引**，每个阶段只列做了什么、结论是什么、细节和结果在哪里。详细记录分散在下面这些文件里（路径相对仓库根目录）：

| 文件 | 内容 |
|---|---|
| `documentation.md` | 10 月的操作记录、DVLT 架构逐张量详解、论文批判、代码阅读路径、sched 时间探针（中文） |
| `experiment.md` | P1–P5 的全部实验：扰动稳定性、grand probe 的 45 个指标、阶段 2 的机理、north star、Solv3R、阶段 3 潜空间、residual_opt、平稳循环 |
| `residual_opt/README.md` | P5：flow-matching refiner、光度 BA |
| `reproj_loop/README.md` | P6–P7：按时间顺序的完整记录（约 1500 行），所有设计讨论、用户决定和数字 |
| `reproj_loop/HISTORY.md` | P6–P7 的版本索引：token BA v1–v6、train v1–v12，每版的架构、训练、问题和结果路径 |
| `reproj_loop/residual_forms.md` | 残差形式的推导 |
| `out/README.md` | `out/` 各子目录的说明 |
| `out/reproj_train/train_configs.md` | train v1–v3 的全部开关 |

结果目录：`out/stage1_2_collapse/`、`out/stage3_latent/`、`out/solv3r/`、`out/resopt/`、`out/reproj_loop/`、`out/reproj_train/`；Slurm 日志在 `out/slurmout/`。
提交脚本在 `scriptandtool/<阶段>/`（早期的在 `scriptandtool/` 根目录）。主要的测试场景是 s10：ScanNet++ 00777c41d4，每 10 帧取 1 帧，共 27 帧，数据在 `out/data/gt_00777c41d4_s10/`。

---

## P1：理解 DVLT，以及循环的性质（10/09 – 10/27）

- **做了什么：**
  - 读代码、画架构图（`documentation.md`）；
  - 用 `dvlt_probe.py` 做时间调度探针：half / reverse / shuffle / double / frozen / skip / repeat；
  - 全局注意力消融，token 扰动，扰动稳定性；
  - grand probe：每个版本、每一步记录 45 个指标（`experiment.md`「Grand probe」）。
- **结论：**
  - 模型是"流"，不是"迭代"：时间 t 带有阶段信息，K 是一个校准过的时间范围；
  - 在训练预算之内方向收敛，超出之后崩溃：范数爆炸、少数通道失控；
  - 有效对称性约 93%，接近梯度流。
- **结果：** `out/stage1_2_collapse/`（`stepdecode_s10_K*`、早期图）；grand probe 的结果在 `out/stage1_2_collapse/experiment1/full_grand/`。脚本：`dvlt_probe.py`，`scriptandtool/plot_grand.py`、`plot_sched.py`、`plot_perturb.py`。

## P2：机理深挖，以及"注入残差"的雏形（10/27 – 11/08）

- **注意力：**
  - 单 token 追踪：`shovel/track_token.py`、`viz_attention.py`；
  - 对应关系集中在少数几个头里（h0 / h9）；
  - frame_attn 是近乎均匀的平滑器，global_attn 负责选择；
  - 崩溃时全局注意力的头失去分工。
- **崩溃干预：** renormsweep 和 refeed 都失败，说明崩溃不能从动力学内部修好。
- **north star 成形：** 用外部残差代替固定的 K（`experiment.md`「NORTH STAR」）。
  - photodiag：用 oracle 的 GT 深度残差梯度注入状态，AbsRel 改善 19%，机制成立；光度残差是退化的。
  - rescue：持续注入能救回输出，但潜状态照样崩溃；深度和相机相互拮抗，必须联合修正。
  - repel：给注意力加排斥项。softmax 只能吸引；排斥能救回 k_eff，但输出不变，说明 k_eff 和输出质量是解耦的。
- **结果：** `out/stage1_2_collapse/experiment1/`（photodiag、rescue_*、repel 等）、`attnmatch_stored`、`attentionmask`、`track_s10_*`。

## P3：Solv3R 分析（11/09）

- **做了什么：** 读 Solv3R 的代码：冻结的 DVLT 加一个 99 行的平稳块，带常数强迫项 inj(z0)。做了吸引子、雅可比、漂移实验（`shovel/solv3r_attractor.py`）。
- **结论：**
  - Solv3R 是一个以图像为条件的吸引子，不是依赖路径的优化器，收敛到 DVLT@16 的先验；
  - 潜空间存在平坦的规范自由度；
  - 要超过它，需要把强迫项 c = inj(z0) 换成 c = ∇E_data。
- **结果：** `out/solv3r/solv3rexperiment/`；`experiment.md`「SOLV3R」。

## P4：阶段 3，潜空间与崩溃机理（11/10 – 11/17）

- **做了什么：** 一系列实验，见 `experiment.md` §3.1–3.7，脚本在 `shovel/`。
  - 注意力匹配精度（softmatch：中位误差约 1 个 patch）；
  - 相机存在哪里（camswap、camflow）；
  - 768 维 token 里有什么（token768：单个 patch 可以线性解码深度、射线、中心、点）；
  - 读与写（token_rw：探针方向写不进去，雅可比方向写得进去）；
  - 崩溃动力学（latent_dyn：中性漂移，没有不稳定模）；
  - 锚定（重启 α = 0.05 训练无关地止住崩溃；channel_cap 说明失控的大通道是因果链路的一环）；
  - 引导（b4 oracle 有效但会漂移；GT-free 的一致性残差基本中性）；
  - error_predict：循环会把自己可预测的残差消耗掉，要超过先验需要新信息。
- **结论：**
  - 崩溃 = 中性漂移 + 没有恢复力；
  - 一个锚就能稳定；
  - 相机在 patch 里，cam token 只是汇总；
  - 要提高精度，必须有数据项。
- **结果：** `out/stage3_latent/<实验名>/`，每个子目录里有对应的 `*_run.log`。

## P5：residual_opt 与平稳循环（11/17 – 11/23）

- **refiner 和光度 BA：** flow-matching refiner 只会记忆、不泛化；直接光度 BA 让所有指标变差。说明 GT-free 的残差必须来自比 DVLT 更精确的观测（`residual_opt/README.md`）。
- **平稳 DVLT 循环（选项 A）：** 门控改成可学的常数，加恢复分支 R，再加固定拉力 α = 0.05。statA4_af_bptt8 到 K128 都不崩溃，精度和 Solv3R 持平（`experiment.md` §3.9）。
- **阶段 3 结束：** 稳定性靠锚（先验）解决了，精度需要数据项。下一步是做一个真正能跑的 BA 式优化，外部观测用 RoMa v2 匹配。
- **结果：** `out/resopt/`（`stationary_ksweep.png`、statA*、Solv3R 评测）。代码：`residual_opt/`。

## P6：重投影残差，以及不训练的 BA（11/23 – 12/11，`reproj_loop/`）

- **做了什么：**
  - 能量检验：重投影能量能把 GT 和 DVLT 区分开；
  - 显式 BA 的上限：s10 上 ATE .0083 → .0025，旋转 .52° → .065°；
  - token BA v1–v6：一阶梯度步，失败；
  - gn_lift：显式 GN 步 + CGLS 写回，不训练就达到显式 BA 的结果；
  - v10 的显式流水线。
- **结果：** `out/reproj_loop/`（explicit_ba*、token_ba*、gn_lift、v10_explicit、figures/）。版本细节见 `reproj_loop/HISTORY.md` 阶段 0。

## P7：学习型优化器 train v1–v12（11/27 – 12/17，`reproj_train/`）

**版本概览**（细节见 `reproj_loop/HISTORY.md` 阶段 1–5）：

| 版本 | 内容 | val 上相对 DVLT@16 的最好结果 |
|---|---|---|
| v1–v4 | 从 x0 出发的学习型更新 | 都不如 DVLT |
| v5–v9 | 从 DVLT@16 出发的 refiner | v5 ATE −45%，v8 AbsRel −19% |
| v10 / v10b | 显式 LM + 写回 + PropNet | AbsRel −41%，ATE −74%，最好 |
| v11 系列 | 微调 DVLT 块 | v11nd 在第 10 次调用时 ATE −60%，之后发散；v11s1 变差 |
| v12 | 只处理残差的侧模块 + line search | AbsRel −14%，ATE −39% |

- **对比图：** `out/reproj_train/figures/versions/`，`1_v1_v4.png` … `5_v12.png`、`6_all.png`、`7_all_curves.png`，脚本 `reproj_train/plot_versions.py`。
- **最终评测：**
  - `out/reproj_train/v10_eval/summary.txt`
  - `out/reproj_train/v12_eval/summary.txt`
  - `out/reproj_train/v11nd_eval/summary.txt`、`v11s1_eval/summary.txt`
  - `out/reproj_train/v3_res/eval_step001000.json`
- **评测脚本：** `reproj_train/eval_v{10,11,12,3}.py`、`evaluate.py`、`eval_v{4,5,7}_s10.py`；提交脚本在 `scriptandtool/reproj_train/`。

## 当前状态（12/17）：问题表述的讨论

- **起点：** 学习型方法一直达不到显式 GN（v10）的效果。
- **问题表述：**
  - 先验活在 z 里，不是能量，而且 DVLT 只在固定调度内稳定；
  - 似然活在一致流形 M（Θ）上；
  - 两者之间隔着 D（病态）和 P（不光滑）；
  - 相机在 z 里是 972 份副本。
- **Δz 的两种写法：**
  - 复合写法 J_dec⁺ J_r⁺ r（gn_lift / v10）；
  - 直接写法，在 z 空间做 GN。
  
  两者的差别在于"残差看不到的方向听谁的"，而这个问题本应由先验回答。
- **相机：** 应当是每帧一份、低维、带群结构的变量，由 patch 去读取。

讨论在 `reproj_loop/README.md` 的末尾；尚未落成任何实现。
