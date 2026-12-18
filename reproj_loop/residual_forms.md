# 两种重投影残差写法：token_ba vs explicit_ba(2026-11-26)

- 对应代码:`token_ba.py: Scene.residual`、`explicit_ba.py: Geo.residual`、`energy_check.py: fit_cameras / bil / pi`
- 示意图:`out/reproj_loop/figures/residual_schematic.png`
- 对比计算:`energy_form_check.py` → `out/reproj_loop/energy_form_check/`(用同一份 K16 几何，同时算两种写法)

---

## 0. 两种写法共用的部分

一条匹配是 $(a, \mathbf p) \to (b, \mathbf u)$:帧 $a$ 的像素 $\mathbf p$,在帧 $b$ 里被 RoMa 观测到位置 $\mathbf u$。$\mathbf u$ 是 DVLT $504\times336$ 网格上的连续坐标，采用角点约定(像素中心是 $+0.5$)。

**权重**:$\Sigma$ 是 RoMa 给出的 $2\times2$ 协方差。

$$
L L^\top = \left(\Sigma + 0.2^2 I\right)^{-1}, \qquad m = \left\| L^\top \mathbf r \right\|
$$

**鲁棒核和能量**(Huber,$\delta = 2$,对一个随机 batch 取均值):

$$
\rho(m) =
\begin{cases}
\tfrac12 m^2, & m < 2 \\[2pt]
2(m-1), & m \ge 2
\end{cases}
\qquad
E = \frac1N \sum_{i=1}^{N} \rho(m_i)
$$

两种写法的差别**只在残差 $\mathbf r$ 是怎么算出来的**。

---

## 1. token 写法(token_ba.py)

DVLT 对每个像素解码出：深度 $d(\mathbf p)$;射线方向 $\mathbf v(\mathbf p)$(相机系下 z 分量约为 1,不归一化);射线原点 $\mathbf o(\mathbf p)$。

**① a 的三维点**(沿 DVLT 自己的射线)

$$
X = \mathbf o_a(\mathbf p) + d_a(\mathbf p)\, \mathbf v_a(\mathbf p)
$$

**② b 的"相机":只用 b 的射线方向做 DLT 拟合**(`fit_cameras`,每隔 6 个像素取一个)

$$
A_b = \arg\min_{\|A\|=1} \sum_{\mathbf x} \left\| A\, \hat{\mathbf v}_b(\mathbf x) \times (x,\, y,\, 1)^\top \right\|^2
\quad\Rightarrow\quad
A_b\, \hat{\mathbf v}_b(\mathbf x) \propto (x,\, y,\, 1)^\top
$$

- 求解方法：最小特征向量，乘上归一化矩阵 $T$,符号按中位数定。
- $A_b$ 是 8 自由度的射影矩阵，没有约束成 $K R^\top$ 的形式。
- 尺度由单位范数决定，所以 $q_z$ **不是米制深度**,单位是任意的。
- 拟合误差：第 16 步约 0.7 px,第 4 步约 2.1 px。
- 每次迭代都重新拟合，并且 detach(不传梯度)。

**③ 在 b 上、观测像素 $\mathbf u$ 处做双线性插值**(每条匹配各自插值，没有统一的相机中心)

$$
\bar{\mathbf o} = \operatorname{Bil}(\mathbf o_b, \mathbf u), \qquad \bar{\mathbf v} = \operatorname{Bil}(\mathbf v_b, \mathbf u)
$$

**④ 两个方向都变到 b 的系下**

$$
\mathbf q_1 = A_b \left(X - \bar{\mathbf o}\right), \qquad \mathbf q_2 = A_b\, \bar{\mathbf v}
$$

**⑤ 投影和残差**

$$
\pi(\mathbf q) = \left( \frac{q_x}{\max(q_z,\, 10^{-6})},\; \frac{q_y}{\max(q_z,\, 10^{-6})} \right),
\qquad
\mathbf r = \pi(\mathbf q_1) - \pi(\mathbf q_2)
$$

这里**目标是 $\pi(\mathbf q_2)$,不是 $\mathbf u$ 本身**。$\pi(\mathbf q_2)$ 是 b 自己的射线经过 $A_b$ 再投影回去的位置，和 $\mathbf u$ 之间差一个拟合误差。

**⑥ 梯度路径**

$$
\frac{\partial E}{\partial z^{(k)}} = J_{\text{dec}}^\top \left( \frac{\partial E}{\partial d_a},\; \frac{\partial E}{\partial \mathbf v_a},\; \frac{\partial E}{\partial \mathbf o_a},\; \frac{\partial E}{\partial \bar{\mathbf v}},\; \frac{\partial E}{\partial \bar{\mathbf o}} \right)
$$

梯度经过 decoder 的 VJP 回到 token $z^{(k)}$;a、b 两帧都受影响,$A_b$ 不传梯度。

---

## 2. 显式写法(explicit_ba.py)

**起点：把 DVLT 输出一次性换成刚体针孔相机**,之后不再碰 ray map。

$$
A_b \sim K_b R_b^\top \;\;(\text{RQ 分解}), \qquad
K = \operatorname{median}_b K_b \;(\text{全场景共享}), \qquad
\mathbf c_b = \operatorname{mean}_{\mathbf p}\, \mathbf o_b(\mathbf p)
$$

每个像素的 z 深度(之后取 $\ell = \log z$ 作为优化变量):

$$
z_a(\mathbf p) = \left[ R_a^\top \left( \mathbf o_a(\mathbf p) + d_a(\mathbf p)\, \mathbf v_a(\mathbf p) - \mathbf c_a \right) \right]_z, \qquad z \ge 10^{-4}
$$

**① a 的三维点**(沿拟合出来的针孔射线，不是沿 DVLT 的射线)

$$
X = R_a\, z_a(\mathbf p)\, K^{-1} (x + 0.5,\; y + 0.5,\; 1)^\top + \mathbf c_a
$$

**② 变到 b 的相机系**($q_z$ 是米制深度，单位是场景单位)

$$
\mathbf q = R_b^\top \left( X - \mathbf c_b \right)
$$

**③ 投影和残差**(目标就是 RoMa 的观测 $\mathbf u$ 本身)

$$
\hat{\mathbf u} = \left( f_x \frac{q_x}{\max(q_z,\, 10^{-3})} + c_x,\;\; f_y \frac{q_y}{\max(q_z,\, 10^{-3})} + c_y \right),
\qquad
\mathbf r = \hat{\mathbf u} - \mathbf u
$$

**④ 变量和优化**(第 0 帧固定，用 Adam,逐参数归一化)

$$
\theta = \Big\{ \ell_{s,\mathbf p} \Big\}_{\text{每个像素}} \;\cup\; \Big\{ \boldsymbol\omega_s,\; \mathbf t_s \Big\}_{s \ge 1} \;\cup\; \Big\{ f_x, f_y, c_x, c_y \Big\},
\qquad
R_s = R_s^{0} \exp\!\big([\boldsymbol\omega_s]_\times\big)
$$

---

## 3. 逐项对比

| | token 写法 | 显式写法 |
|---|---|---|
| a 的点 $X$ | $\mathbf o_a + d_a \mathbf v_a$,沿 DVLT 射线 | $R_a z K^{-1}(x, y, 1)^\top + \mathbf c_a$,沿针孔射线 |
| b 的中心 | $\bar{\mathbf o} = \operatorname{Bil}(\mathbf o_b, \mathbf u)$,每条匹配一个 | $\mathbf c_b$,每帧一个 |
| b 的投影 | $A_b$:每帧单独的 8 自由度 DLT | $K R_b^\top$:共享内参 + 正交旋转 |
| 目标 | $\pi(A_b \bar{\mathbf v})$,即 b 的射线再投影 | $\mathbf u$,即 RoMa 观测本身 |
| $q_z$ 的单位 / 截断 | 任意尺度 / $10^{-6}$ | 场景单位 / $10^{-3}$ |
| 被优化的东西 | token(经过 decoder,a、b 都受影响) | $\ell, \boldsymbol\omega, \mathbf t, K$(各自独立) |

---

## 4. 原先的猜测(已被推翻)

原先猜测 token 写法因为逐像素插值、DLT 拟合等原因，会**产生更多坏点**。下面的结果表明这个猜测**不对**。

---

## 5. energy_form_check 结果

同一份 K16 几何，全部 11.82M 训练匹配参与计算(job 2047827)。

| | token 写法 | 显式写法 |
|---|---|---|
| 平均 $E$ | **2771** | **14.1** |
| $E$ 中位数 | 6.66 | 6.98 |
| $\lvert\mathbf r\rvert$ 中位数 | 1.53 px | 1.56 px |
| $\lvert\mathbf r\rvert$ 最大值 | $\mathbf{1.8 \times 10^{8}}$ **px** | $2.8 \times 10^{5}$ px |
| $q_z \le 0$ 的比例 | $1.31 \times 10^{-5}$(约 155 条) | $1.31 \times 10^{-5}$ |
| 坏点($\lvert\mathbf r\rvert > 50$ px) | $3.52 \times 10^{-4}$(4161 条) | $3.52 \times 10^{-4}$(4157 条) |
| 坏点贡献了 $E$ 的多少 | **100 %** | 32 % |
| 去掉坏点后的平均 $E$ | 8.78 | 9.59 |

另外：
- token 写法的坏点里，有 97.6 % 在显式写法下也是坏点;它们在显式写法下的 $\lvert\mathbf r\rvert$ 中位数是 87 px。
- token 写法的坏点里:$q_{1,z} \le 0$ 占 3.7 %,$0 < q_{1,z} \le 10^{-2}$ 占 0.4 %,$q_{2,z} \le 0$ 为 0。
- $q_z$ 的分位数(0.1 % / 1 % / 50 %):token 写法 0.14 / 0.21 / 0.69,显式写法 0.20 / 0.28 / 0.96。两种写法的尺度相近。

### 结论

**1. 坏点几乎是同一批，问题出在几何或匹配本身，不在写法。**
- 约 4000 条是普通的大残差(约 87 px):可能是错误匹配，也可能是 DVLT 在这些地方错得很多。
- 约 155 条落在 b 的身后($q_z \le 0$)。
- 两边的中位数和"去掉坏点后的平均 $E$"几乎一样，说明 ray map 插值和 DLT 拟合本身没有带来系统性问题。

**2. 平均 $E$ 差 200 倍，只来自截断值。**

对身后的点，$q_z$ 被截断成常数 $\varepsilon$,于是

$$
\lvert \mathbf r \rvert \approx \frac{\lvert q_x \rvert}{\varepsilon}, \qquad
\varepsilon_{\text{token}} = 10^{-6},\;\; \varepsilon_{\text{explicit}} = 10^{-3}
\quad\Rightarrow\quad \text{残差相差约 } 10^{3}\text{ 倍}
$$

在 token 写法里，这约 155 个点(全部匹配的 0.0013 %)就占了几乎全部的 $E$。

**3. 显式 BA 的 $E$ 也被坏点主导，但优化照样成功了。**

坏点贡献的 $E$:起点 32 %,第 50–300 次迭代 77–89 %。坏点消失得很慢：到第 300 次迭代，最初的坏点还有 33 % 是坏的。

为什么还能成功?下面是推断，梯度没有直接测过。Huber 在线性区对每条匹配的梯度是有界的:

$$
\left\lvert \frac{\partial \rho}{\partial m} \right\rvert \le 2
\quad\Rightarrow\quad
\left\lVert \frac{\partial \rho}{\partial \mathbf q} \right\rVert \le 2 \,\lVert L \rVert \left\lVert \frac{\partial \pi}{\partial \mathbf q} \right\rVert,
\qquad
\left\lVert \frac{\partial \pi}{\partial \mathbf q} \right\rVert \sim \frac{1}{\max(q_z, \varepsilon)}
$$

- 普通坏点($q_z$ 正常):每条的梯度和一条正常匹配差不多大。4000 条在 1180 万条里只占很小一部分梯度。所以"$E$ 的数值被坏点主导"不等于"梯度被坏点主导"。
- 身后的点：显式写法 $1/\varepsilon = 10^{3}$,token 写法 $1/\varepsilon = 10^{6}$。在 token 写法里，这 155 个点很可能确实主导了梯度。

**4. 对 token_ba 的含义**
- 主要的修复是**处理 $q_z \le 0$ 和截断值**:剔除这些点，或者至少限住它们的残差，并记录被剔除的比例。
- 鲁棒核、均值还是中位数，都是次要的。
- 接受测试(只要 $E$ 下降就接受)要基于**去掉这些点以后**的 $E$。否则"$E$ 下降"可能只说明那 155 个点变了。
