# H3MotionRefSteer

[English](README.md) | 简体中文

## v0.2.0-roi.1：局部 query 偏置实验

新增可选 `query_roi`、`roi_feather`，只在选中时间片的目标矩形内施加 `logit_ref` / `logit_nb`。不增加时间片或采样轮次，保留原生 RoPE、MODEL-only 接口及已有参数顺序。ROI 默认为空，保持旧的整片行为。`logit_nb` 现在无需 `ref_img` 也能独立运行；参考偏置与 V gain 仍需要参考视觉行。

这是数值验证通过的实验功能，**尚未验证成片画质提升，也未证明优于 De-RoPE**。下文历史离线测量与参数经验不等于本版本的画质结论。

| 新参数 | 默认 | 语义 |
|---|---|---|
| `query_roi` | 空 | `x0,y0,x1,y1`，归一化的左、上、右、下边界，范围 0–1；例如 `0.35,0.15,0.65,0.45`。只框目标 query，不裁参考 key。 |
| `roi_feather` | 0.15 | 各轴向内羽化的宽度，占 ROI 宽/高的比例。0 为硬边；非零使用 smoothstep 后量化到 `0,.25,.5,.75,1`，控制分组调用数量。空 ROI 时无作用。 |

位置按实际 H3 DiT 网格的 patch 中心选择，包含原生 patch padding；常规分辨率下一个 DiT token 对应约 32×32 像素。不会把 RoPE 的面积归一化坐标误当像素坐标。框过小、没有任何非零权重 token 时明确报错。矩形固定在画布上，不会自动跟脸；脸移出选区后，该脸不再直接接受偏置。

`motion_tokens` 仍是 **0 起始 latent 时间片索引**，时间跨度按 `(1,4,4,4,4)` 重复，不能用输出帧号除以 4。第一轮用 `live_detect=off` 和手填时间片。`auto` 的整片均值检测本版未改，不是局部人脸检测。ROI 不限制 `ref_gain`，做局部对照时保持 `ref_gain=1`。未选 query 在本次 attention 不直接加偏置，但后续层可能传播变化，不能保证最终背景像素不变。

### 固定输入对照

使用 [examples/roi_ab.json](examples/roi_ab.json) 中的参数组；这是节点参数配方，不是可直接排队的完整工作流。先将示例时间片和矩形改成真实坏脸片段的位置，之后固定种子、输入、模型、参考图、采样器、步数、分辨率、解码与视频编码设置，仅切换参数组：零偏置 → 整片邻帧偏置 → ROI 邻帧偏置 → ROI 参考偏置 → 两者组合。其中 `0.5/1.0` 强度和 `20-29` 层仅用于控制实验，**不是推荐剂量或已验证层范围**。

保存连续视频、相同时刻的原始帧和脸部裁剪；记录身份、背景、动作连续性、闪烁、接缝、耗时、峰值显存。没有改善或出现回归时清空 ROI/关闭 logit，保留基线。不要只凭单张截图接受结果。本次没有可用的用户指定成片对照输入，未提交生成任务或重启 ComfyUI。

### 验证记录（2026-12-04）

CPU、CUDA 各 26 项通过：独立 softmax 数学对照、非方形/乱序网格与时间映射、硬边与分级羽化、未选 query、无参考邻帧偏置、零强度、原生 RoPE/shape、广播 mask/后端回退、forward 正常/异常释放、原有显存准备与接口测试。

```powershell
python -B test_attention.py
$env:H3MS_TEST_DEVICE = 'cuda'
python -B test_attention.py
$env:H3MS_BENCH_TOKENS = '32768'
python -B bench_attention.py
```

使用安装了 ComfyUI 依赖的 Python。实测环境 Python 3.13、PyTorch 2.13.0+cu130、RTX PRO 6000 Blackwell，42 heads、head_dim=128、BF16；每项预热 2 次、测量 3 次。以下是 32768 token **单层 attention** 的一次观测，不含模型加载、QKV 投影和 ROI 映射建立，不是整条视频工作流时间：

| 后端 | 原生无偏置 ms | 整片偏置 ms | 小 ROI 羽化 ms | 额外峰值 MiB：无偏置 / 整片 / ROI |
|---|---:|---:|---:|---|
| PyTorch | 64.44 | 71.98 | 72.16 | 336.0 / 420.13 / 348.37 |
| Kitchen INT8 | 37.19 | 51.70 | 52.99 | 1177.50 / 819.60 / 1177.50 |

小 ROI 选中 1568/32768 个 query。分组只分配 `[1,1,1,S]` key 偏置，query 每块最多 4096；辅助索引仅存活于本次 forward。**更局部不保证更快或更省显存**：4096 token 时 PyTorch 原整片 1.15 ms、ROI 2.00 ms；扩大到所有时间片、近全画面羽化时，32768 token 的 PyTorch / INT8 分别为 85.77 / 92.03 ms。INT8 对 PyTorch 的 ROI 相对 RMS 差约 1.69%；长视频与完整模型显存行为尚未验证。

---

针对 MiniMax H3（ComfyUI 本地版）**Ref2VA 参考生视频**的免训练推理期注意力干预节点：不重训、不改权重，在采样时把注意力"扶一把"——动作剧烈的时间片上强制多看参考图、少抄相邻帧，专治**大动作时溶脸、换脸、人物漂移**。

- 节点名：`H3 Motion Ref-Steer`（类别 `minimax_h3/steering`）
- 形态：**MODEL-only**（进 MODEL、出 MODEL），不碰 latent，原始 latent 直接接采样器
- 零额外依赖：只用 ComfyUI 内部 API，纯 Python

---

## 它解决什么问题

H3 做 Ref2VA 时的老大难：站着不动时脸很像参考，**动作一大就溶脸、人物漂移**。机制上，注意力是逐 token、逐层自己决定的——动作剧烈时目标 token 更容易去抄"邻近帧"的现成答案（糊但省事），而不是回头看参考图（远但保真）。离线实测（见下文取证链）给出的数字是：静区 token 的注意力 42~50% 花在自己身上，崩区则把 self 的质量 −7.4pp 偷给邻帧；而参考图通道的基线本来就只有 ~7%，**不是被抢了，是本来就基本不看**。

这个节点就是对"动作时间片"的 query 做 softmax 前的加性偏置：参考列加分、相邻时间片列减分。

## 安装

1. 确认你的 ComfyUI 支持 MiniMax H3（存在 `comfy/ldm/minimax/model.py` 和 `comfy_extras/nodes_minimax_h3.py`，即已支持 `MiniMaxH3ReferenceToVideo` 的版本），并已下载 H3 模型权重。
2. 克隆到 `custom_nodes`：

   ```bash
   cd ComfyUI/custom_nodes
   git clone https://github.com/anitman/H3MotionRefSteer.git
   ```

   （没装 git 就直接下 ZIP 解压成 `custom_nodes/H3MotionRefSteer/`，保证 `__init__.py` 在该目录根部。）
3. **重启 ComfyUI**。⚠ ComfyUI 不热重载 custom_nodes，改完代码必须重启才生效。
4. 验证：重启后图中接入本节点并跑一次采样时，控制台会打印生效指纹：

   ```
   [H3MotionRefSteer] native-mask on: ref_gain=1.00 ... logit_ref=1.50 logit_nb=1.50 ...
   ```

   看到 `native-mask on` 才算真的挂上了（这条"生效指纹"是踩过"静默空转"坑之后加的，见下文）。

## 用法

把原来 `MODEL` → 采样器的连线中间串上本节点即可：

```
[加载H3模型 / MiniMaxH3ReferenceToVideo] → MODEL → [H3 Motion Ref-Steer] → MODEL → [KSampler 等采样链路]
```

latent 不经过本节点——`MiniMaxH3ReferenceToVideo` 出来的 latent 照原样接采样器。

### 参数

| 参数 | 默认 | 说明 |
|---|---|---|
| `ref_gain` | 1.0 | 参考图行 V 向量的音量（1.0~6.0）。只改"捞回来的量"，**不改"看谁"**；开太大"更浓但不像" |
| `gain_blocks` | `0-49` | V 音量生效的 DiT 层（`0-49` 或 `1,3,5` 式列表） |
| `logit_ref` | 0.0 | 动作时间片的 query 对全部参考列的**正偏置**（nats）。修漂移主力；实测起点 **+1.3~1.7** |
| `logit_nb` | 0.0 | 同一批 query 对**前后相邻 latent 时间片**列的减分强度（实际偏置为负）。起手 **1.5**，重灾区可到 3.0；本片自身和更远的片不动 |
| `logit_blocks` | `0-49` | logit 偏置生效层。实测 block24 邻帧劫持最重（40.6%），建议全带 0-49 |
| `live_detect` | `auto` | `auto` = 采样时读模型特征自检动作片（每次 forward 只在第一个启用 logit 层检测一次）；`off` = 用 `motion_tokens` 手填 |
| `sensitivity` | 1.0 | 自检阈值系数，越大越挑剔。**不是人脸强度** |
| `motion_tokens` | 空 | 手填 latent 时间片，如 `89-92`。索引从 **0** 起，跨度按 `(1,4,4,4,4)` 重复，不是输出帧号。`live_detect=off` 且留空 = 关闭 logit 干预 |

### 推荐起手

- **基线：`ref_gain=1.0`，只开 logit**——`logit_ref=1.5`、`logit_nb=1.5`、blocks 全带、`live_detect=auto`。
- 核心洞察：**V 侧改"浓度"，logit 侧改"方向"，是两个正交旋钮**。身份漂移主要靠方向（logit），音量（gain）帮不上还容易失真。
- `logit_ref` 是对参考集合**整体**均匀加分，不会帮你从"参考的背景"聚焦到"参考的五官"；想指哪打哪需要另做空间/人物对应。
- 剂量来自离线实测（单 t、常量条件、裁切上下文），方向性可靠，绝对值请按片微调。

## 设计思路

### 三个杠杆

把注意力想象成"每个 token 在课堂里到处打听信息"，参考图是贴在墙上的标准像：

| 杠杆 | 干什么 | 类比 | 特点 |
|---|---|---|---|
| `ref_gain` | 参考行 V 向量乘增益 | 标准像说话更大声 | 不改 softmax 概率（找谁打听不变），只改带回内容的量 |
| `logit_ref` | 动作片 query 对参考列加正偏置 | 强制这批学生多看墙上标准像 | 真正改注意力**方向**，修漂移主力 |
| `logit_nb` | 动作片 query 对相邻时间片列减分 | 不许抄邻座作业 | 手术刀式，专治"抄邻帧糊弄" |

### 挂点：官方留的合法后门

H3 的 `DiTBlock.forward(..., attention=None)` 允许 patch 机制塞入 attention 替身，正规入口是 `ModelPatcher.set_model_patch_replace(..., "dit", ("double_block", i))`。注意 H3 走不了老 UNet 的 `attn1_patch/attn2_patch`——那套在 H3 上**静默空转**（早期踩过的坑）。官方 attention 出口写死 `mask=None`，也就是说参考图"坐"在序列里全凭模型自觉——本节点就是在这个零 mask 的全自注意力上加偏置。

## 数学原理

### 记号

H3 的 DiT 把 token 拼成**一条大序列** X = [text; cond; cond_audio; ref_img; ref_audio; audio; video]，长度 S；50 层 `DiTBlock` 每层都是全自注意力（任何 token 能看任何 token，官方调用写死 `mask=None`）。query 行 i 的 softmax 前打分与概率：

$$
s_{ij}=\frac{q_i\cdot k_j}{\sqrt{d_{head}}},\qquad p_{ij}=\mathrm{softmax}_j(s_{ij}),
$$

其中 q、k 来自本层自己的 `qkv_proj` + RMS norm + 融合 RoPE。记 **R** 为所有 `ref_img` 段的行号集合（参考图 + 参考视频的视觉行；**不含** ref_audio 和 fl2va cond 行），**G(0…T−1)** 为 video 段按 `position_ids` 时间轴跳变切出的 latent 时间片分组。注意 `(1,4,4,4,4)` patch 化下，一个 latent 时间片 ≠ 4 个输出帧——本节点所有索引都是 **latent 片号，不是帧号**。

### 杠杆 1 —— 参考 V 增益（改浓度，不改方向）

注意力前就地操作：对所有 $r\in R$，$v_r \leftarrow \gamma\, v_r$（只对这些行 `index_copy_`，绝不复制整份 V）。Q、K 没动，所以概率 $p_{ij}$ 完全不变，输出变成

$$
o_i=\sum_{j\notin R}p_{ij}v_j+\gamma\sum_{r\in R}p_{ir}v_r .
$$

这里**故意没有**重新归一化：抬高 γ 只放大"捞回来的参考内容"，不移动任何概率质量——这就是"更浓 ≠ 更像"、γ 开大失真的数学解释。基线 γ = 1。

### 杠杆 2 —— softmax 前 logit 偏置（改方向）

设 M 为选中的动作片集合。对属于动作片 m(i) ∈ M 的 query 行 i：

$$
s'_{ij}=s_{ij}+\beta_{ref}\cdot\mathbf{1}[j\in R]\;-\;\beta_{nb}\cdot\mathbf{1}\big[j\in G(m-1)\cup G(m+1)\big],
$$

非动作片的 query 保持 $s'_{ij}=s_{ij}$（整条走原生无 mask 路径）。新分布 $p'_{ij}=\mathrm{softmax}_j(s'_{ij})$。

**剂量演算。** 加 $\beta_{ref}$ 等价于把参考列的胜算（odds）乘 $e^{\beta_{ref}}$，参考质量从 $p_0$ 抬到

$$
p^{\ast}=\frac{e^{\beta}\,O_0}{1+e^{\beta}\,O_0},\qquad O_0=\frac{p_0}{1-p_0}
\quad\Longleftrightarrow\quad
\beta_{ref}\ge \ln\frac{p^{\ast}/(1-p^{\ast})}{p_0/(1-p_0)} .
$$

注意力称重实验（E8）实测基线 $p_0\approx 7\%$，目标 ≈25%：

$$
\beta_{ref}\ge \ln\frac{0.25/0.75}{0.07/0.93}\approx 1.49\ \text{nats}.
$$

代入核对：β=1.3 → p\* ≈ 22%；β=1.5 → ≈25%；β=1.7 → ≈29%。这就是 `logit_ref` 推荐起手 1.3~1.7 的来历。压邻帧对称地乘 $e^{-\beta_{nb}}$（崩窗入口邻帧占 33.4% vs 静区 10%，所以 `logit_nb` 从 1.5 起步）。

注意：$\beta_{ref}$ 对 **R 整体均匀**加分——不能对参考内部做空间重加权（"看五官别看背景"）。那需要空间/人物对应机制，本节点刻意不做。

### Live 动作检测（`auto`）

每次去噪 forward 只跑一次（在第一个启用的 logit 层，其余层复用结果）。x 为本层输入特征，按片分组：

$$
\mu_t=\mathrm{mean}_{rows\in G(t)}\, x \ \text{(float32, 逐通道)},\qquad
tv_t=\frac{1}{C}\sum_c\left|\mu_{t+1,c}-\mu_{t,c}\right|,
$$

$$
score_t=tv_{t-1}+tv_t \qquad\text{(首尾片只有一项)}.
$$

退化保护：若 $\mathrm{std}(score)<0.8\cdot\mathrm{mean}(score)$，全片均匀变化（无结构/无热点）→ 不选任何动作片。否则

$$
thr=\mathrm{mean}(score)+\text{sensitivity}\cdot\max\!\big(\mathrm{std}(score),\,0.3\cdot\mathrm{mean}(score)\big),
$$

$score_t>thr$ 的片 t 判为动作片。这是**整片级特征均值粗筛**——不是光流、不是人脸跟踪。

### 为什么不用 RoPE 相位（v1 的失败）

第一版其实是给时间 RoPE 做相位偏移（参数 `alpha`）来压邻帧的，离线扫参撞硬上限：16 个时间频率通道里只有约 5 个真正区分相邻 token，最高频通道还混叠（6.667 rad ≈ 2π+0.38——位置编码自己宣布"邻帧≈自己"），alpha 到 1.2~1.6 就饱和。根因是结构性的：**门在内容 logits 上**——W_q/W_k 在训练里（动作期 GT 本来就糊）学会了"大动作不回头看清晰参考"。相位这把钥匙开不了内容这把锁，只有直接改 softmax 前的 score 才行。alpha/blocks/ramp 整套后来整个删掉。

### 显存与复杂度账（工程数学）

- 朴素加性 mask 是 S×S。S ≈ 3×10⁵ token 时 S² = 9×10¹⁰ 个元素 × 2 B = 1.8×10¹¹ B ≈ 168 GiB——显存上不可能。
- 本实现：一个时间片内**所有 query、所有 head 共享同一个 key 偏置**，所以只造一个向量 b ∈ R^{1×1×1×S} 靠广播：b[R]=+β_ref、b[邻片]=−β_nb。显存 S·2 B ≈ 0.6 MB（300k token 时）；query 按 4096 行一块分块进 kernel。这是全仓最核心的取舍。
- 稀疏友好规则：动作行数 < S/4 时，先整条**无 mask** 原生跑（保住稀疏/快速调度），再只重算并覆盖动作行；否则用 span 分区 + 预分配输出。
- 注意力计算本身仍是 O(S²)——省的是显存和调度，不是渐近复杂度。32768 token 单观测实测开销：+15%（PyTorch 后端）、+39%（kitchen INT8）。
- 采样显存预留：由 noise shape (B, C, F, H, W) 得 tokens = B·F·⌈H/2⌉·⌈W/2⌉，预留 = tokens × 34048 × 2 B × 1.15——继承自早期版本的 per-token dense attention 激活经验估计。只在采样准备窗口内抬高，`finally` 恢复（含异常路径）；已有更高预留则不降。

## 思考过程：这颗节点是怎么被取证逼出来的

这颗节点不是拍脑袋设计的，是一串 A/B 和回归实验一路缩小嫌疑范围缩出来的（取证全档在作者本机 `output/ab/forensics_20261126/`）。按时间摆：

**第 0 步：先怀疑自己的眼睛。** 最初"采样中途 x0 预览脸好好的、出片却崩"——后来发现预览节点在 `preview_frames=1` 时 linspace 出 `[0]`，全程只解第一个 token，看到的"没崩的脸"永远是第一帧。教训：**定罪前先验观测工具本身**。

**第 1 步：native 全流解码 vs 孤立 token 解码。** 同一份崩坏 latent，整段走原生 VAE（带 5-token 因果时间窗）解码 vs 单 token 抠出来裸解：崩窗 tok88 前者拉普拉斯锐度 0.0011~0.0013，后者 0.0106——孤立解出来的图锐 5 倍、身体人形还在但**没有五官**。对照静区两种解法锐度基本一致。→ 案子劈成两级：**身体级"人形消失"发生在解码层**（上下文把画面搅了）；**脸部级"没五官"连孤立解码都没有**——latent 里本来就没写进去，是模型的锅。后者归本节点管。

**第 2 步：给 VAE 洗清嫌疑。** 真实武打片段 encode→decode 往返：快帧保留 89.3% 锐度、慢帧 96.9%，结构零错误。→ "VAE 解不了快动作"排除，快动作只有一层"变软税"。锅在**生成交付的 latent 干不干净**。

**第 3 步：own-vs-prev 回归，定罪解码器的因果窗口。** 崩窗 tok88 对自身帧 R² 塌到 0.548、对**上一帧 R²=0.619 反超**——旧帧内容泼进了当前帧 = 解码器因果注意力窗口对齐失败。（顺带：视觉模型看缩略图判了三次三个方向，全部废弃——这种定量只能像素回归，不能靠眼睛。）

**第 4 步：上下文重置当"诊断性治疗"。** 崩窗入口处切断、分段独立解码：tok88 的 own-R² 从 0.548 拉到 0.959，入口帧重置即痊愈；但 tok91/92 重置不重置都趴在 0.11~0.32——**latent 本身就是垃圾叠加态，谁也救不了**。→ 责任田划清：窗口入口第一帧=解码器罪（姊妹工作 H3DecodeSteer 管）；窗口体内=生成端罪——**本节点的辖区**。

**第 5 步：注意力称重，拿到作案动机的数字。** 离线加载 34G UNET + 真 refmod，逐块手算 softmax，把每个 query 的注意力按"自己/邻帧/更远/参考/文本/音频"分桶：静区=抄自己（dt0 占 0.42~0.50）；崩区=从自己身上偷质量给邻帧（self −7.4pp、邻帧 +8.1pp，窗口入口邻帧占比 33.4%）；**ref 从来不是主渠道**（基线 ~7%，崩了也只掉 1 个点）。→ 直接给出干预剂量：ref 抬到 25% 至少要 +1.3~1.7 nats（`logit_ref` 起点，推导见上文"剂量演算"）；压邻帧从 1.5 起步（`logit_nb`）。

**第 6 步：先试 RoPE 相位，撞了天花板，换武器。** 见上文"为什么不用 RoPE 相位"——这就是逼出 logit 偏置方案的那一步。

**第 7 步：分层 A/B，参数定型。** `logit_ref`/`logit_nb` 对小脸保持和人物漂移有效；`ref_gain` 单独开大反而"更浓但不像"——V 增益只改捞回的量、不改看谁的方向（E8 已证 ref 输在方向上，加音量赢不了它根本没参加的比赛）。→ **方向靠 logit、浓度归浓度，`ref_gain=1` 为基线**。

**第 8 步：两次"静默空转"事故塑造了工程纪律。**
- 旧版 logit 走 `flex_attention score_mod`，在 Windows cp936 环境触发 GBK `UnicodeDecodeError` 后**静默退回无 mask attention**——旧日志 2275 条全部 flex=False，那些跑次里参数非零但等于没干活。教训：**干预必须带生效指纹**（现在每次 patch 打 `[H3MotionRefSteer] native-mask on:` banner，mask 契约进测试断言）。
- v2 时期两段式采样"第 3 步必 OOM"：查出 gain 路径每层整份 clone V（≈5 GiB×50 层/step）和拿 `data_ptr()` 做键的缓存钉住 292 MB 旋转表两个泄漏。修法：就地 `index_copy_` + LRU-1，并立下"热路径绝不 clone `[S,*]`、forward 级 scratch 用完即焚"的实现纪律。

> 一句话总结路径：**先验工具 → native/iso-tok 劈开解码罪与模型罪 → 往返实验给 VAE 脱罪 → 回归+重置锁定因果窗口 → 注意力称重拿到剂量 → RoPE 天花板逼出 logit 方案 → 分层 A/B 定参。**

## 工程实现与取舍

- **从不构造 S×S 大 mask**：历史序列可到 ~300k token，S×S 是显存灾难。每个 latent 时间片内所有 query、所有 head 共享同一个 key 偏置，所以只造一个 `[1,1,1,S]` 向量靠广播；query 按 4096 一块分块计算。
- **少动少覆盖**：动作片行数 <25% 时，先按无 mask 全量跑（保住稀疏/快速调度路径），再只覆盖选中行；没有动作片时直接走原生 `optimized_attention`，与官方路径零差异。
- **QKV 完全复用本层**：`qkv_proj`、QK norm、融合 RoPE 内核（`rms_rope_split_half_`）跟官方同一条 fused 路径；`ref_gain≠1` 时对 V 的参考行**就地** `index_copy_` 乘增益，不复制整份 V。
- **热路径纪律**：绝不 clone `[S,*]` 大张量；每次去噪 forward 开一块模块级 scratch（`_RUNTIME`），50 层共享，forward 结束（含中途打断）即焚，不跨 forward 泄漏、不污染 ComfyUI 的显存编译计划。
- **显存预留**：采样准备阶段按本次 noise shape 估算 dense attention 激活量，临时抬高 `EXTRA_RESERVED_VRAM` 和 aimdo headroom，`finally` 恢复——只动采样窗口，不留全局脏状态。
- **后端兼容**：始终走 ComfyUI 原生 dispatcher（SageAttention、kitchen INT8 等照常命中）；唯一例外是 xFormers 在 Blackwell 上对加性 mask 抛 `NotImplementedError` 时，仅该次带 mask 的调用退回 SDPA（偏置原样保留），无 mask 的错误照常抛出不吞 OOM。

## 测试与性能

`test_attention.py`（本仓 `.gitignore` 忽略，作者本地保留）：CPU 与 CUDA 各 26 项——独立 softmax 参考解验证两种偏置及组合、未选 query 与官方输出逐位一致、零偏置=原生路径、V 增益不动 Q/K、后端 mask 契约、不支持 mask 时的回退、MODEL-only 接口、显存预留的失败恢复等。

`bench_attention.py`（缩小规模基准，32768 token 单观测）：PyTorch 后端偏置开销 +15%、kitchen INT8 +39%，INT8 与 PyTorch 输出 RMS 差 ~1.69%。**不等于整条工作流的开销**。

## 已知边界（诚实清单）

- **未做完整 Ref2VA 成片 A/B**、长视频（~300k token）、并发、多个 dit 替换节点叠加、ROCm/MPS 验证；**不宣称画质已改善**。
- Live 检测是时间片级均值法：可能漏局部脸部动作，出现过 5,10,15… 的周期性选择（原因未定位）。
- 第三方 attention override 若自己无视 mask，本节点的偏置会被它吃掉；其他 dit block 替换若丢掉 `args["attention"]` 会互相覆盖。
- 取证剂量来自单 t=500、常量条件、裁切上下文的离线实测：方向性可靠，绝对剂量按片微调。
- 本节点不改 ComfyUI core、不改 VAE、不动 reference noise 参数。

## 调试

环境变量 `H3MS_DEBUG=1`（forward 级）/ `2`（block 级）输出显存与生效日志到 `h3ms_debug.log`。⚠ 仓库里（如果存在）的旧日志不代表当前运行，以本次启动的 `native-mask on` banner 为准。

## 姊妹项目

解码端的同类工作见 `H3DecodeSteer`（同为 custom_nodes，官方文件零改动的运行时影子方案：`xtime_strength` 跨帧负偏置、`clip_reset` 硬切 clip 混合、`twindow` LTX 式硬时间窗）。采样端管"latent 里写没写进去"，解码端管"写进去了没解出来"，两边辖区在上面的取证链里划清。

## 许可

暂未附带许可证；使用前请先联系作者。
