# 关闭载波离散度门后的完整检测判据说明

> 本文档解释 `use_dispersion_gate = False` 时，VeCare CPD 检测器从「原始 CSI」到「最终存在判定」的**完整判据链**，以及与默认行为（`use_dispersion_gate = True`）的差异。
>
> 相关代码：`core/detector.py`（判定状态机）、`core/calibration.py`（标定与选点）、`core/config.py`（参数）。

---

## 1. 一句话结论

关闭离散度门后，**运动证据只由逐载波归一化增益 ḡ（`g_level`）主判据决定**，不再要求 `g_dispersion`（载波离散度）超过下界；作为补偿，标定自动选点会把 ḡ 阈值从 `med+1.25` 收紧到 `med+1.6`，用更严格的幅度门替代离散度门的防误报作用。

**设置方式**：

```python
from core.config import DetectorConfig
cfg = DetectorConfig(use_dispersion_gate=False)   # 默认 True
```

---

## 2. 为什么要关离散度门（背景）

`g_dispersion = p90(ḡ) / median(ḡ)`，度量的是「逐载波调制增益的频率选择性」。设计初衷（论文思想）：

- **人体是局部散射体**，只调制一部分子载波 → 离散度高（远离 1）；
- **空车全局扰动**（空调气流、关门振动）几乎均匀调制所有子载波 → 离散度低（接近 1）。

因此原判据用「离散度 > 下界」来否决空车扰动。

**问题**：在前门扬声器布置下，**主驾离扬声器太近**。强直达声压让所有子载波「同步地」剧烈变化（子载波间一致性反而很高），导致主驾的 `g_dispersion` 系统性偏低（front_dual 实测中位 1.098，低于标定下界 1.349），从而被离散度门**误杀**——即使主驾的 `g_level` 全场最强（中位 0.929）。

实测证据（front_dual，173 段）：

| 位置 | g_level 中位 | g_dispersion 中位 |
|---|---|---|
| 主驾 | 0.929（最高） | 1.098（最低，被门挡） |
| 空车 | — | 1.434 |

主驾 242~324 帧通过 `g_level` 门，但过离散度门后只剩 1~19 帧（被卡掉 92%~99%）。

---

## 2.5 判据的公式抽象

下面把「关闭离散度门后」的完整判据用符号公式表达。

### 2.5.0 符号定义（各字母含义）

| 符号 | 含义 | 对应代码 / 参数 |
|---|---|---|
| `t` | 当前判决帧时刻（s） | 逐帧推进，帧率 `DECISION_FS` |
| `g` / `g(t)` | 逐载波归一化增益 ḡ 的均值（呼吸窗 8 s 上的一阶自相关均值，未截断） | `self.g_level` |
| `ĝ` | 空车标定集中 `g` 的**中位数** | `median{g_i}` |
| `σ̂` | 空车标定集中 `g` 的稳健离散度 = 1.4826 × MAD | `_rule_upper` / `_rule_lower` 内的 `mad` |
| `δ` / `δ(t)` | 载波离散度 = `p90(ḡ) / median(ḡ)`，度量逐载波增益的频率选择性 | `self.g_dispersion` |
| `ĝ_δ` | 空车标定集中 `δ` 的**中位数** | `median{δ_i}` |
| `σ̂_δ` | 空车标定集中 `δ` 的 MAD × 1.4826 | 同上 |
| `g_th` | ḡ 的**上侧**门限（`g > g_th` 判有人） | `g_level_threshold` |
| `δ_th` | 离散度的**下侧**门限（`δ > δ_th` 才通过） | `g_dispersion_threshold` |
| `M(t)` | 全带 50 Hz 调制运动能量（1–5 Hz 互补通道） | `self.mod_motion` |
| `M_th` | 全带调制运动的门限（仅内部留一零误报时启用） | `mod_motion_threshold` |
| `I(t)` | 脉冲干扰 / 超物理能量突发标志（命中则整帧作废） | `interference` / `implausible_energy` |
| `m(t)` | 逐帧运动证据（布尔） | `motion_det` |
| `b(t)` | 逐帧呼吸证据（布尔） | `breath_det` |
| `e(t)` | 逐帧合成证据（布尔） | `evidence` |
| `a(t)` | 是否允许寻呼吸：身体静止（`¬m`）或呼吸滞后与历史一致 | `allow_breath` |
| `h(t)` | 呼吸 ACF 峰的**高度** | `breath["height"]` |
| `p(t)` | 呼吸 ACF 峰的**突出度**（prominence） | `breath["prominence"]` |
| `c(t)` | 呼吸峰**置信度** | `breath["confidence"]` |
| `h_floor` / `p_floor` | 呼吸峰高度/突出度的空车零分布下限（`breath_null_quantile` 分位） | `breath_height_floor` / `breath_prominence_floor` |
| `c_floor` | 呼吸置信门 = `max(breath_conf_threshold, breath_confidence_floor)` | 默认 0.50 |
| `Λ(t)` | 呼吸滞后稳定性：相邻窗呼吸峰 lag 一致 | `_breath_lag_is_stable` |
| `W(t)` | 5 s 滑动证据窗（约 50 帧） | `evidence_window_s = 5.0` |
| `P(t)` | 证据占比 = 窗内 `e=1` 的比例（presence_score） | `self.presence_score` |
| `N` | 锁存所需最小证据样本数 = `⌈50 × ρ⌉` = 15 帧 | `min_evidence_samples` |
| `ρ` | 证据占比门（presence_ratio） | 默认 0.30 |
| `T_clear` | 存在解除超时（连续无证据时长） | `clear_timeout_s = 25.0` |

> 注：`×1.4826` 是 MAD → 标准差的稳健换算系数（正态假设下 MAD ≈ 0.6745σ，故 σ ≈ 1.4826·MAD）。因此 `k·σ̂` 可读作"k 个稳健标准差"。

### 2.5.1 标定（留一空车分布 → 门限）

空车标定集 `E`（逐段剔除自身）上，用中位数与中位绝对偏差（MAD）定门限：

$$\hat{g} = \operatorname{median}\{g_i\},\quad \hat\sigma = 1.4826\cdot\operatorname{MAD}\{g_i\}$$

**关闭离散度门时**（自动选点收紧）：

$$g_{\text{th}} = \hat{g} + 1.6\,\hat\sigma,\qquad \delta_{\text{th}} = -\infty$$

> 默认（开离散度门）为 `g_th = ĝ + 1.25 σ̂`、`δ_th = ĝ_δ − 0.25 σ̂_δ`。

### 2.5.2 逐帧运动证据

$$m(t) = \neg I(t)\ \wedge\ \big(g(t) > g_{\text{th}}\ \vee\ \underbrace{M(t) > M_{\text{th}}}_{\text{全带调制（可选）}}\big)$$

其中 `I(t)` 为脉冲干扰/超物理能量突发标志（命中则整帧作废）。关闭离散度门后**不再要求** `δ(t) > δ_th`。

> 默认行为附加条件：`δ(t) > δ_th` 同时作用于 `g` 与 `M` 两个子项。

### 2.5.3 逐帧呼吸证据

呼吸峰需同时满足五重门（与离散度门无关）：

$$b(t) = a(t)\ \wedge\ \underbrace{h(t)\ge h_{\text{floor}}\ \wedge\ p(t)\ge p_{\text{floor}}}_{\text{空车零分布门}}\ \wedge\ \underbrace{g(t)\le 2\,h(t)}_{\text{运动/呼吸比例}}\ \wedge\ \underbrace{\Lambda(t)}_{\text{滞后稳定}}\ \wedge\ \big(c(t)\ge c_{\text{floor}}\big)$$

其中：

- `a(t)`：身体静止（`¬m(t)`）或呼吸滞后与历史一致时才允许；
- `h(t)` 峰值高度、`p(t)` 突出度、`c(t)` 置信度；
- `h_floor / p_floor` 来自空车分布 `breath_null_quantile = 1.0`（即空车最大值）；
- `Λ(t)`：相邻窗呼吸峰 lag 稳定（噪声尖峰不满足）；
- `c_floor = max(breath_conf_threshold, breath_confidence_floor)`，默认 `breath_conf_threshold = 0.50`。

### 2.5.4 证据合成

$$e(t) = \big(m(t)\ \vee\ b(t)\big)\ \wedge\ \neg I(t)$$

### 2.5.5 存在锁存（presence）

在 5 s 滑动证据窗 `W(t)`（50 帧，`DECISION_FS = 10 Hz`）内：

$$N = \lceil 5 \times 10 \times \rho \rceil = \lceil 50 \times 0.30 \rceil = 15,\qquad P(t) = \frac{1}{|W|}\sum_{t'\in W(t)} e(t')$$

$$\text{presence} = \big(|W(t)|\ge N\big)\ \wedge\ \big(P(t)\ge \rho = 0.30\big)$$

### 2.5.6 存在解除（cleared）

$$\text{cleared}\iff \forall t' \in [t - T_{\text{clear}}, t]:\ e(t') = 0,\qquad T_{\text{clear}} = 25\ \text{s}$$

### 2.5.7 关键参数表

| 符号 | 含义 | 值（关闭离散度门） |
|---|---|---|
| `g_th` | ḡ 门限 | `ĝ + 1.6 σ̂`（默认 `+1.25`） |
| `δ_th` | 离散度门限 | `−∞`（默认 `ĝ_δ − 0.25 σ̂_δ`） |
| `DECISION_FS` | 判决帧率 | 10 Hz |
| `evidence_window_s` | 证据窗长 | 5 s |
| `presence_ratio ρ` | 证据占比门 | 0.30 |
| `clear_timeout_s` | 存在解除超时 | 25 s |
| `breath_null_quantile` | 呼吸零分布分位 | 1.0（空车最大值） |
| `breath_g_over_peak_max` | 运动/呼吸比例上限 | 2.0 |
| `breath_conf_threshold` | 呼吸置信门 | 0.50 |
| `breath_min_height` | 呼吸峰高最小门 | 0.10 |
| `breath_min_prominence` | 呼吸突出度最小门 | 0.05 |

---

## 3. 关闭离散度门后的完整判据链

判定按「帧」推进（判决速率 `DECISION_FS = 10 Hz`，即每 100 ms 一帧），每帧依次经过以下环节：

### 3.1 运动证据（motion_det）

关闭离散度门后，标定给出的 `g_dispersion_threshold = None`（→ 内部为 `-inf`），因此 `disp_ok` 恒成立，运动证据简化为：

```
motion_det = (not interference) and (g_hit or mod_hit)
g_hit      = g_level > g_level_threshold          # ḡ 主判据
mod_hit    = mod_motion > mod_motion_threshold    # 全带 50Hz 调制运动互补（可选）
```

其中：

- `g_level`：呼吸窗（8 s）上逐载波一阶自相关的**均值**（论文 ḡ，未截断）；
- `g_level_threshold`：空车标定分布的上侧阈值。关闭离散度门后自动选点收紧为 `med+1.6·MAD`（默认是 `med+1.25·MAD`）；
- `mod_motion`：全带 50 Hz 调制运动能量（1–5 Hz）互补通道，仅当标定集内部留一能「零额外误报」时才启用；
- `interference`：脉冲干扰（V 形 ACF）或超物理上限的能量突发，命中则整帧作废。

> 对比默认（`use_dispersion_gate=True`）时，此处 `disp_ok = g_dispersion > g_dispersion_threshold` 且 `g_hit`/`mod_hit` 都要求 `disp_ok` 成立。

### 3.2 呼吸证据（breath_det）

呼吸支路**不受离散度门影响**（离散度门只作用于运动通道），判据链如下：

```
peak_valid = allow_breath and peak_ok and (confidence >= conf_floor)
breath_det = peak_valid and (bpm is not None)
```

其中 `peak_ok` 需**同时**满足：

1. `breath.valid` 为真（呼吸峰存在）；
2. **空车零分布门**（未动态确认存在时）：呼吸峰的 `height ≥ breath_height_floor`、`prominence ≥ breath_prominence_floor`、`confidence ≥ breath_confidence_floor`，这些下限来自空车分布（`breath_null_quantile`，默认 1.0 即取空车最大值）；
3. **运动/呼吸比例门**：`g_level ≤ 2 × height`（论文 §4.3，运动远大于峰时不可能呼吸）；
4. **滞后稳定性**（`breath_require_lag_stability = True`）：相邻窗的呼吸峰 lag 需稳定，噪声尖峰不满足；
5. `confidence ≥ breath_conf_threshold`（默认 0.50）。

`allow_breath`：只有身体静止（`not motion_det`）时才寻找呼吸；运动期间仅当呼吸峰 lag 与历史一致（`_breath_lag_is_stable`）才接受。

> **注意**：后排漏检的根因就在这里——后排呼吸峰高度整体低于空车分布（front_dual 实测后排呼吸峰 height 无一帧超过空车最大值），被第 2 步「空车零分布门」全部挡掉。这与离散度门无关，关闭离散度门**不改变**后排表现。

### 3.3 逐帧证据合成

```
evidence = motion_det or breath_det
if interference: evidence = False          # 脉冲干扰整帧作废（论文 §5）
```

### 3.4 存在锁存（presence）

在 5 s 滑动证据窗内累积：

```
min_evidence_samples = max(1, round(5 s × 10 Hz × presence_ratio))   # 默认 15 帧
presence = True 当且仅当：
    len(evidence) >= min_evidence_samples        # 样本数下限（≥ 1.5 s）
    and presence_score >= presence_ratio         # 证据占比 ≥ 30%（默认）
```

> 样本数下限防止「开机头几帧噪声触发 1/2=50% 就误锁存」。

### 3.5 存在解除（cleared）

已确认存在后，若连续 `clear_timeout_s`（默认 25 s）无证据，则清除存在并恢复安全状态。

---

## 4. 关闭前后的完整对比

| 环节 | 默认（开离散度门） | 关闭离散度门 |
|---|---|---|
| `g_dispersion_threshold` | `med-0.25·MAD`（front_dual 实测 1.349） | `None`（内部 `-inf`，门恒通过） |
| `g_level_threshold`（g_rule） | `med+1.25` | `med+1.6`（自动收紧补偿） |
| 运动判据 | `g_hit = g_level>阈 AND disp_ok` | `g_hit = g_level>阈`（无离散度约束） |
| 呼吸判据 | 不变 | 不变 |
| 存在锁存 | 不变 | 不变 |

**为什么收紧 g_rule**：`select_gbar_operating_point` 的「最灵敏且内部零误报」自动选点机制，在失去离散度门兜底后，会选更保守的 ḡ 阈值来压住内部污染——这是「关离散度门但不让误报失控」的关键。

---

## 5. front_dual 实测效果（173 段）

| 指标 | 开（默认） | 关 |
|---|---|---|
| 整体检出率 | 42.6% | **50.0%** |
| 误报率 | 8.5% | 10.2% |
| 主驾 | 68%（13/19） | **100%（19/19）** |
| 副驾 | 87% | 93% |
| 中后 | 70% | 80% |
| 左后 / 右后 / 地板 | 24% / 24% / 7% | 不变（物理死角） |

**结论**：关闭离散度门是算法侧目前唯一「真提升」（主驾救回 + 检出 +7.4%），代价仅是误报 +1.7%（仍在 ≤10% 门槛边缘），而非此前「检出换误报」的平移。

---

## 6. 使用注意

1. **误报 10.2% 刚卡门槛**：若要压回 10% 以内，建议清洗标定集中的污染空车（front_dual 的 `demo_empty05/28/37/39`，实测超阈帧 22~83、低离散，属录制时有人碰车/关门的污染样本），或进一步收紧 g_rule。
2. **后排无效**：关闭离散度门不改变后排（左后/右后/地板）检出，因其漏检根因是呼吸信号低于空车噪声（物理死角），需靠硬件布置（后排近场扬声器）解决。
3. **适用场景**：近场布置（扬声器贴近某座位）下离散度指标失效时使用；若扬声器远离座位、离散度门能正常区分人/车，建议保持默认（开）。
