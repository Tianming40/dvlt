# 版本历史：重投影残差驱动的 DVLT 循环（2026-11-23 → 2026-12-17）

细节、完整数字和讨论都在 [README.md](README.md)（按时间记录）。本文件是索引：每一版的架构、训练、发现的问题、结果位置。
阶段编号与 `out/reproj_train/figures/versions/` 的对比图一致（`1_v1_v4.png` … `5_v12.png`，总对比 `6_all.png`，脚本 `reproj_train/plot_versions.py`）。
除特别注明外，结果路径相对 `out/reproj_train/`。val 指标的基线 DVLT@16：AbsRel .0160，ATE .0558，旋转 1.60°（v10 / v12 协议）。

## 阶段 0：不训练，在 token 上直接做 BA（`reproj_loop/`，11/23–11/27）

背景：s10 场景（ScanNet++ 00777c41d4，27 帧），RoMa v2 匹配，起点 DVLT@16。问题：重投影残差反馈回 token，几何会不会变好？
所有 token BA 版本的更新都是 z ← z − η‖z‖·g/‖g‖（g = 能量对 token 的梯度，穿过冻结解码器），**只改能量的形式**。

| 版本 | 做了什么 | 结果 | 结果位置（相对仓库根） |
|---|---|---|---|
| 显式 BA（参照） | 共享内参 + 每帧位姿（帧 0 固定）+ 每像素 log 深度直接优化；起点把 DVLT 点吸到拟合的针孔射线上；两两双向重投影（不共享 3D 点，点到点会让场景缩小） | ATE .0083 → .0025，旋转 .52° → .065°（上限）；从 K0 / K64 的坏起点收敛不回来 | `out/reproj_loop/explicit_ba/`，`explicit_ba_startK{0,16,64}/` |
| 用我们自己的能量做显式 BA | 起点换成相机头 + 深度头 | 和经典 BA 能量收敛到同一处；只优化深度反而有害 | `out/reproj_loop/explicit_ba_head/` |
| token BA v1 | 局部射线形式 + clamp | 被外点主导 | `out/reproj_loop/token_ba/` |
| v2 | DLT 刚体相机（detach），排除 q_z 不合法的匹配 | 能量下降，ATE 变差；用 GT 匹配也一样 | `out/reproj_loop/token_ba_v2/` |
| v3 | v2 + 射线束刚性项 | 射线更像针孔，ATE 变差 | `out/reproj_loop/token_ba_v3/` |
| v4 | 用对方帧的局部射线代替刚体相机 | 第一次 held-out 和旋转一起变好，但幅度远小于显式 BA | `out/reproj_loop/token_ba_v4/` |
| v5 | 从 x0 出发，每次调用做一次 v4 更新，替代 pull | 替代不了 pull，照样漂移、崩溃 | `out/reproj_loop/token_ba_v5/` |
| v6 | 可微地从射线提取硬刚体相机 | 残差、真实误差、旋转第一次一起改善；ATE 不改善 | `out/reproj_loop/token_ba_v6/` |

**问题：** 一阶梯度步不是 BA。token 空间里的重投影梯度不指向 GT（没有刚性约束，每个 patch 像一个独立相机），能量下降 ≠ 靠近 GT。

**转折（12/11，`reproj_loop/gn_lift.py`）：** 先算显式 GN 的 Δy，再用 CGLS（J⁺）写回 patch token，不训练就达到显式 BA 的结果（s10 ATE .0083 → .0025，旋转 .52° → .073°）。
→ token 能表示 BA 的几何；缺的是正确的 Δy 和 J⁺，不是表示能力。结果在 `out/reproj_loop/gn_lift/summary.txt`。

## 阶段 1：从 x0 跑整个循环的学习型更新（v1–v4，11/27–12/03；`reproj_train/model.py`、`train.py`、`model_v4.py`、`train_v4.py`）

### v1（LoRA；run `lora_res`，对照 `lora_nores`）
- **架构：** Solv3R 形式，z ← RMS(M_θ(z + U_θ(z, h)))。M_θ = DVLT 循环块，门控换成可学习常数（初始 depth_scale(0.5, 0.5)），全局注意力 qkv / proj 上加 LoRA（秩 8）；每次调用后整体 RMS 归一化到 DVLT@16 的 RMS。U_θ = 两个零初始化的逐 token MLP（patch / 相机）。h = 能量对几何的梯度：∂E/∂log d 送进拥有该像素的 patch token，∂E/∂pose_enc（相机头 9 维）送进 cam token。几何 = 深度头 + 相机头。
- **训练：** stage-3 缓存的 1196 个 ScanNet 片段（8 帧），每帧对 3000 条干净 GT 匹配；K ~ U{8..24}，全程反传（梯度检查点），每次调用后都算 GT loss（log 深度 L1 + 相对旋转 + 平移 + 0.5 焦距）等权平均；6000 步，lr 1e-4，无 EMA。
- **问题：** 有残差和无残差两组几乎一样 → 学到的是 ScanNet 先验，没有在用残差；s10 + RoMa 完全失败。
- **结果：** val ATE 好于 DVLT（.0508 vs .0557）。`eval/eval.json`、`eval/summary.txt`、`compare.png`、`diag_s10/`。

### v2
- **架构：** U_θ 换成"残差 token + 一层全局交叉注意力"：q 来自所有状态 token，k 来自 [状态, 残差嵌入]，**v 只来自残差**（无偏置），W_o 零初始化 → 无残差时 Δz 严格为 0。残差保留大小（梯度总和 + 带符号对数压缩），register 也接收修正。
- **训练：** 现场从 ScanNet 训练房间采样（排除 10 个验证房间），4–16 帧、帧间隔 15–45，每片段约 15 万条 GT 匹配；K ~ U{8..64}，前 K−16 次不带梯度，最后 16 次带梯度且每次算 loss；2 万步，EMA 0.999。
- **问题：** 约 1100 步发散：cam token 被改写 4–13 倍。相机头读出给了捷径——直接改 cam token 就能动相机，不必让几何一致。
- **结果：** `v2_res/log.json`、`v2_nores/log.json`（训练内评测）；诊断 `dz_trace/`、`v2_res_diag/`。

### v3
- **架构：** v2 + Δz 信赖域（tanh，|Δz| = β|z|·tanh(ρ/β)，β 按 token 类型可学习，初始 0.1）+ 输入按固定尺度归一化（未训练循环前 16 次调用的平均大小）。
- **训练：** 同 v2，U_θ 学习率 3e-5，预热 1000 步，loss > 3 倍近 50 步平均时跳过该步。
- **问题：** 第 0 步出 NaN（`v3_res_nanbug_*`、`v3_res_nangrad_*`、`v3_res_nodiag_*` 是失败的几次）；修好后在约 1210 步停掉，第一次训练内评测（每 2000 步）之前，所以一直没有评测。
- **结果：** 权重 `v3_res/last.pt`（step 1000，含 EMA）。补测（2026-12-17，`reproj_train/eval_v3.py`，与 v1 / v2 训练内评测同协议，相机头读出，作业 2092984）→ `v3_res/eval_step001000.json`。
  任何 K 都不如 DVLT K16：val 最好 K24 AbsRel .0193 / ATE .0590 / 旋转 1.74°（DVLT .0159 / .0562 / 1.59°）；ood_bf 最好 K16–24 AbsRel .0253 / ATE .1082 / 2.08°（DVLT .0217 / .0997 / 1.90°）；K ≥ 32 开始变差，K64 明显漂移。
  注意 1000 步正好是预热结束（warmup 1000），基本等于没训练，这个结果只说明"信赖域 + 归一化本身不带来收益"，不能说明 v3 的设计不行。

### v4
- **架构：** 相机改成从解码射线拟合的可微 DLT 刚体相机（共享内参，中心 = 射线起点均值），相机头和 cam token 不再起作用（v2 的捷径）。梯度按路径拆成 g_d（经深度头）+ g_r（经射线头 = 相机拟合），只更新 patch。P_θ ≈ token 空间的 H⁻¹，两个分支，对 ĝ 线性：局部（对角，对称 PSD → 下降方向）+ 耦合（帧内注意力处理 g_r "一帧共享相机"，全局注意力处理 g_d "跨帧同一 3D 点"；q/k 来自状态，v 来自梯度）；外加 LoRA，RMS 归一化。
- **训练：** GT 匹配按无序帧对分成输入（进能量梯度）和 held-out（只进 loss）；loss = GT（深度 + 射线拟合相机）+ λ·held-out 重投影，窗口内 γ^(b−i) 加权。
- **问题：** s10 上从没赢过 DVLT@16；消融显示全部下降都来自局部分支，耦合分支没学到东西。
- **结果：** `v4/log.json`、`eval_v4_s10/summary.txt`、`v4_ablate_local/summary.txt`；`figures/eval_v4_s10.png`。

## 阶段 2：在 DVLT@16 之上做 refiner（v5–v9，12/03–12/11；`model_v5.py`、`model_v7.py`、`model_v8.py`、`model_v9.py` 及对应 `train_v*.py`）

共同协议：每个样本先跑 DVLT 原调度 16 步（冻结）得到 z16，refiner 再调用 K 次；干净 GT 匹配全部作为输入；梯度窗口 b 次调用放在随机位置；评测用官方 rays_to_pose，val / ood_bf 上留出整对帧做 held-out。

### v5
- **架构：** 每次调用：解码 → DLT 刚体相机 → g_d、g_r（VJP 穿过冻结的深度 / 射线头）→ GN/Cauchy 步长 η = ‖g‖²/‖Jg‖²（Jg 用有限差分）→ FA（value = g̃_r）→ MLP_F 差分形式 → GA（value = g̃_d）→ MLP_G 差分形式 + 局部分支 → z ← z + αm。q/k / LN₁ 冻结拷贝自 DVLT 循环块；W_v、W_o、LN₂、MLP 可训练；α 初始 0.01。g = 0 ⇒ m = 0。
- **训练：** 窗口内每次调用后算 GT loss（深度 + 射线拟合相机），取平均。
- **问题：** val 单调变好；s10 上冲过头（前几次调用 E 涨 10 倍）。
- **结果：** 最好快照 step 12000。`v5/evals/`、`v5/snapshots/`、`eval_v5_s10/step00{6,8}000/`。

### v6
- **架构 / 训练：** v5 + cam token 自己的梯度也送进 refiner（`--open-cam`，自己的 GN 步长，零初始化门），从 v5 step 8000 热启动。
- **问题：** s10 不冲过头，held-out −52%，但旋转越来越差；可学习的 α 跨过 0，之后空转 3000 步。
- **结果：** 最好快照 step 14000。`v6/evals/`、`eval_v5_s10/v6_*/`。

### v7
- **架构：** 能量改用深度头 + **相机头**的相机；g_d、g_c 经两条路径回传到所有 token（cam / register / patch），乘一个全局常数 c，不再用 η；FA / GA 的 value = λ 加权的 g_c、g_d（λ 可学习）；去掉局部分支；三类 token 各一个步长 α（初始 0.01）。
- **训练：** loss = 深度 + 相机头相机 + DVLT RayLoss。
- **问题：** 相机头读出变好，官方射线读出的 ATE、旋转变差——读出口径不一致。
- **结果：** 最好快照 step 16000。`v7/evals/`、`eval_v5_s10/v7_*/`；`figures/s10_best_v5_v6_v7.png`、`train_v5_v6_v7.png`。

### v8
- **架构：** 每次调用两个半步。① 相机半步：g_c（经相机头 + 射线解码器，所有 token）→ FA → MLP_F → GA → MLP_G，每帧 × 每类 token 的步长 s = softplus(MLP(φ))，φ 是能量特征（log E_f、与上次之比、梯度 RMS）。② 深度半步：重新解码，g_d 只作用于 patch，局部分支 + FA，每个 patch 学一个步长。去掉 α 和 c。
- **训练：** 窗口内 loss 权重 0.8^(b−j) 归一化；评测 K 0/8/16/32/64/128，用 K ≥ 16 的平均选模型。
- **问题：** val 上 K16–32 最好，K ≥ 64 漂移；把步长乘 0.5 更好 → 学出来的步子偏大。
- **结果：** 最好快照 step 6000。`v8/evals/`、`s_scale_check/`；s10 在 `v10_eval/s10.json`。

### v9
- **架构：** v8 + 向 z16 的锚 γ(z16 − z)（γ = sigmoid(θ) 按 token 类型，初始 0.1），即一个真梯度的先验项，不动点 = 数据步与锚的平衡。
- **训练：** 截断 DEQ：K ~ U{32..96}，只反传最后 b 次，只在最后一次算 GT loss。
- **问题：** 2000 步时还没有收益，停掉。
- **结果：** `v9/evals/`。

## 阶段 3：显式求解器 + 小网络（v10 / v10b，12/11–12/15；`model_v10.py`、`v10_core.py`、`train_v10.py`、`eval_v10.py`）

- **架构：** 显式部分无参数：解码 → DLT 相机 → 一步 LM（Schur 消元）→ 刚体目标 → CGLS 写回 token。网络 PropNet 只把 LM 的深度修正传播到未覆盖像素：每 patch 特征 φ =（覆盖像素上的平均 Δl_LM、log 匹配数、覆盖率、LM 后的残差），2 轮帧内注意力（路由 = DVLT 循环块的 q/k 拷贝，value 来自 φ）建上下文，再一次注意力读出覆盖 patch 的 Δl，每个 patch 输出一个平面 (a, b, c)；对 Δl_LM 线性、无偏置、增益零初始化（未训练 = 纯显式）。
- **训练：** 稠密 GT 匹配（stride 2 网格，所有帧对，遮挡检查）+ 0.5 px 高斯噪声；1–2 步 LM（不写回）→ PropNet 一次；loss = 未覆盖像素的尺度不变 log 深度 L1 + 0.1 × 全部像素。
- **问题：** v10 在第 2306 步崩溃（Schur 奇异）：短基线下逐像素深度没有先验，病态。v10b 改为鲁棒求解 + 深度先验 λ_p = 100 + 静态 PropNet，稳定；但网络 ≈ 调和填充，未覆盖像素上只比调和略好。
- **结果：** v10b net c3：val AbsRel .0160 → .0094，ATE .0558 → .0147，旋转 1.60° → 0.90°，held-out 4.46 → 0.97 px。不训练的显式流水线 `out/reproj_loop/v10_explicit/summary.txt`（s10 一次调用 ≈ 收敛的 1500 步 Adam BA）；训练内评测 `v10/evals/`、`v10b/evals/`；**最终评测 `v10_eval/summary.txt`**（`curves.png`）。

## 阶段 4：微调 DVLT 块做优化器（v11 系列，12/15–12/16；`model_v11.py`、`train_v11.py`、`train_v11s1.py`、`eval_v11.py`）

### v11
- **架构：** 模型 A = DVLT 按自己的调度跑 K ∈ {8,16,24,32} 步（冻结）→ z_K。模型 B = DVLT 循环块（帧内 + 全局注意力）的副本，**全量微调**，门控在 (1, 1) 处折叠成可训练常数向量。每像素闭式 3×3 LM（局部基 [d·dir, ρt₁, ρt₂]，Huber IRLS，阻尼）→ 修正图 C = Δ·log(1+H)·s → 零初始化 Conv2d(3→768, 14×14) 嵌入成 e，只加到 patch token。差分形式 z ← z + B(z+e) − B(z)（e = 0 ⇒ Δz = 0）。
- **训练：** loss = DVLT 原版 MultiTaskLoss（pmap / depth / ray / cam，相机 = 可微 DLT 射线相机）；n0 ~ U{0..24} 次无梯度调用，窗口 b ~ U{1..8}，权重 0.8^(b−j)；lr B 1e-5、嵌入 1e-4；训练中不评测。
- **问题：** 第 374 步发散。
- **结果：** `v11/diag.jsonl`、`v11_diag/`。不补测（step 350 已发散）。

### v11nd
- **架构：** 不用差分形式：z ← B(z+e)（一次块前向，不是平稳的）。
- **训练：** 同 v11，8000 步。
- **问题：** end/A ≈ 0.81（比 DVLT 低约 19%），但窗口终点 / 起点 ≈ 1.10，7–10 次调用后变差——不是不动点，收益来自 B 本身的微调而非残差。
- **结果：** `v11nd/diag.jsonl`、`v11nd/snapshots/`。补测（2026-12-17，`reproj_train/eval_v11.py`，与 v10 / v12 同协议、同 clip，无线搜索，作业 2092983）→ `v11nd_eval/summary.txt`。
  val：c10 时 AbsRel .0149（−7%）、ATE .0224（−60%）、旋转 0.76°（−52%）、held-out 3.06 px——相机指标是所有学习型版本里最好的（v12 c10：ATE .0340、1.10°）；但 c20 起发散，c32 AbsRel .0508、held-out 14 px。ood_bf 同样形状（c10 ATE .0424 vs DVLT .0969，c32 发散）。s10（RoMa）从第 1 次调用起就变差，c32 旋转 46°。
  解读：不是不动点，好结果只出现在训练见过的调用次数附近；AbsRel 和未覆盖像素几乎不动，收益集中在相机上。

### v11s1
- **架构：** 差分形式，B 和门控冻结，**只训嵌入**。
- **训练：** 直接监督"实际位移 = 要求的 Δ"：L = Σ(δ − Δ)ᵀH(δ − Δ) / ΣΔᵀHΔ，只在匹配像素上；n0 ~ U{0..8}；fp32 解码；6000 步。
- **问题：** 对齐 cos ≈ 0.78，增益只有约 0.38，残差反而变大；分解后发现要求的 Δ 本身方向就不对（与 GT 的 cos +0.29），相机重拟合又吃掉收益。
- **结果：** `v11s1/diag.jsonl`、`v11s1_diag/`（`diag.json` 残差分解，`unmatched.json` 未匹配像素）。补测同作业 2092983 → `v11s1_eval/summary.txt`。
  每次调用都变差：val c1 AbsRel .0188（+17%）、held-out 6.7 px，c10 AbsRel .0968、held-out 42 px；ATE 基本不动（相机被重拟合吸收），深度被改坏。ood_bf、s10 相同。与训练诊断一致：要求的 Δ 方向本身不对。

## 阶段 5：只处理残差信号的模块（v12，12/16–12/17；`model_v12.py`、`train_v12.py`、`eval_v12.py`）

- **架构：** 不再用 DVLT 的块。每像素 g = Σ wJᵀr、H = Σ wJᵀJ（局部基，no grad）→ value 图 g̃ = g/√(diag H + μ)，μ = 1e-2 · 匹配像素 diag H 中位数（LM 式阻尼）；ctx 图 = [log(1+diag H)、H 相关系数、matched]。v⁰ = PatchEmbed(g̃)（588→384，无偏置）；ctx = z + PatchEmbed(ctx 图)（零初始化）。2 层 ×［帧内注意力（RoPE）→ 门控 → 全局注意力 → 门控］：q/k 来自 ctx（DVLT 循环块的 norm1 / q,k / q-k norm 拷贝），value 只走 v；门控 v += W₂(σ(W_g LN(ctx)) ⊙ W₁v)。Δz = W_out v（零初始化）。value 路径对 g 线性 ⇒ g = 0 时 Δz ≡ 0。12.21M 参数（路由 4.73M，新增 7.48M）。
- **训练：** 模型 A = DVLT（K ∈ {8,16,24,32}）；n0 ~ U{0..8}，窗口 b ~ U{1..4}；**每次调用都在能量 E 上做线搜索**，α ∈ (1, .5, .25)，取第一个让 E 下降的，否则拒绝并结束该段；loss = MultiTaskLoss 加在提议 z + Δz 上；lr 1e-4（路由 1e-5），8000 步，EMA 0.999。
- **问题：** 第一版无阻尼：方向错时 Δz 对 g 线性 → 正反馈，残差 4 → 30 px，加阻尼 + 线搜索后才稳定。训练后期的收益来自拒绝变少（接受率 0.47 → 0.76），不是方向变好（α = 1 的比例只有 0.3–0.55，首次提议 / 起点 ≈ 0.95）。评测中位数约 4 次调用后停下；未覆盖像素几乎不动；s10（RoMa）上 ATE 和 held-out 变差。
- **结果：** val AbsRel .0160 → .0138，ATE .0558 → .0340，旋转 1.60° → 1.10°，held-out 4.46 → 3.42 px（v10b 为 .0094 / .0147 / 0.90° / 0.97 px）。`v12/train_curves.png`，**`v12_eval/summary.txt`**（`curves_v12_v10.png`）。

## 各版本最好结果一览（val，相对 DVLT@16，取各自最好的 K / 调用次数）

| 版本 | 最好 K | AbsRel | ATE | 旋转 |
|---|---|---|---|---|
| v1 | K16 | +11% | −5% | −9% |
| v2 | K4 | 发散 | | |
| v3 | K24 | +22% | +5% | +9% |
| v4 | K32 | +13% | +12% | +9% |
| v5 | K64 | −15% | −45% | −16% |
| v6 | K64 | −3% | −43% | −2% |
| v7 | K32 | 0% | −35% | −23% |
| v8 | K32 | −19% | −31% | −15% |
| v9 | K32 | −9% | −18% | −15% |
| v10b net | c3 | −41% | −74% | −44% |
| v11 | — | 未评测（发散） | | |
| v11nd | c10 | −7% | −60% | −52% |
| v11s1 | c1 | +17% | −1% | −2% |
| v12 | c10 | −14% | −39% | −31% |

协议不完全一致，见下一节；图见 `figures/versions/6_all.png`。

## 版本之间能不能直接比

1. **匹配：** v5–v9 在 val / ood_bf 上用稀疏、干净的 GT 匹配；v10、v12 用稠密、带 0.5px 噪声的 GT 匹配。s10 一律用 RoMa，但 v8 / v9 只用了 15 万条的子集。
2. **相机读出：** LoRA、v2、v3 用相机头；v4 之后用官方 rays_to_pose；v7 两种都记录。早期和后期的 ATE、旋转不能直接比。
3. **起点：** v4 之前从 x0 跑完整个循环；v5 之后从 DVLT@16 出发做修正。
4. **严格同协议的只有 v10、v11nd、v11s1 和 v12**（同片段、同匹配种子、同指标函数、同覆盖划分）。

## 贯穿始终的教训

1. 残差 / 能量下降 ≠ 靠近 GT，除非相机是刚性的、深度有先验（token BA、v6、v7、v12 都踩过）。
2. 相机读出必须在能量、训练 loss、评测三处一致（相机头 vs 射线、DLT vs rays_to_pose 不一致导致了多次"能量变好、指标变差"）。
3. 学出来的方向一直不如 GN（v4–v9、v12）；"显式步 + 写回"不用训练就有效（gn_lift、v10）。
4. 网络唯一有希望超过 BA 的地方是未覆盖像素和弱约束方向；目前 PropNet 只和调和填充持平，v12 在未覆盖像素上几乎没变化。
