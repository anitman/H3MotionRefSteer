# H3MotionRefSteer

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
4. 验证：重启后控制台出现 ComfyUI 正常加载日志；图中接入本节点并跑一次采样时，控制台会打印生效指纹：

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
| `motion_tokens` | 空 | 手填 latent 时间片，如 `89-92`。⚠ 索引从 **0** 起、单位是 **latent 时间片不是帧号**（时间按 4x patch 压缩）。`live_detect=off` 且留空 = 彻底关 logit 干预 |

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

"谁算动作片"由 `_live_motion` 判定：每次 forward 对每个 latent 时间片算全片空间平均特征，相邻两片均值的总变差明显高于全片平均波动的标为动作片。这是**整片级粗筛**——不是光流、不是人脸检测，可能漏掉局部小动作；不想让机器猜就 `off` + 手填。

### 挂点：官方留的合法后门

H3 的 `DiTBlock.forward(..., attention=None)` 允许 patch 机制塞入 attention 替身，正规入口是 `ModelPatcher.set_model_patch_replace(..., "dit", ("double_block", i))`。注意 H3 走不了老 UNet 的 `attn1_patch/attn2_patch`——那套在 H3 上**静默空转**（早期踩过的坑）。官方 attention 出口写死 `mask=None`，也就是说参考图"坐"在序列里全凭模型自觉——本节点就是在这个零 mask 的全自注意力上加偏置。

### 工程实现与取舍

- **从不构造 S×S 大 mask**：历史序列可到 ~300k token，S×S 是显存灾难。每个 latent 时间片内所有 query、所有 head 共享同一个 key 偏置，所以只造一个 `[1,1,1,S]` 向量靠广播；query 按 4096 一块分块计算。这是本实现最核心的取舍。
- **少动少覆盖**：动作片行数 <25% 时，先按无 mask 全量跑（保住稀疏/快速调度路径），再只覆盖选中行；没有动作片时直接走原生 `optimized_attention`，与官方路径零差异。
- **QKV 完全复用本层**：`qkv_proj`、QK norm、融合 RoPE 内核（`rms_rope_split_half_`）跟官方同一条 fused 路径；`ref_gain≠1` 时对 V 的参考行**就地** `index_copy_` 乘增益，不复制整份 V。
- **热路径纪律**：绝不 clone `[S,*]` 大张量；每次去噪 forward 开一块模块级 scratch（`_RUNTIME`），50 层共享，forward 结束（含中途打断）即焚，不跨 forward 泄漏、不污染 ComfyUI 的显存编译计划。
- **显存预留**：采样准备阶段按本次 noise shape 估算 dense attention 激活量，临时抬高 `EXTRA_RESERVED_VRAM` 和 aimdo headroom，`finally` 恢复——只动采样窗口，不留全局脏状态。
- **后端兼容**：始终走 ComfyUI 原生 dispatcher（SageAttention、kitchen INT8 等照常命中）；唯一例外是 xFormers 在 Blackwell 上对加性 mask 抛 `NotImplementedError` 时，仅该次带 mask 的调用退回 SDPA（偏置原样保留），无 mask 的错误照常抛出不吞 OOM。

## 思考过程：这颗节点是怎么被取证逼出来的

这颗节点不是拍脑袋设计的，是一串 A/B 和回归实验一路缩小嫌疑范围缩出来的（取证全档在作者本机 `output/ab/forensics_20261126/`）。按时间摆：

**第 0 步：先怀疑自己的眼睛。** 最初"采样中途 x0 预览脸好好的、出片却崩"——后来发现预览节点在 `preview_frames=1` 时 linspace 出 `[0]`，全程只解第一个 token，看到的"没崩的脸"永远是第一帧。教训：**定罪前先验观测工具本身**。

**第 1 步：native 全流解码 vs 孤立 token 解码。** 同一份崩坏 latent，整段走原生 VAE（带 5-token 因果时间窗）解码 vs 单 token 抠出来裸解：崩窗 tok88 前者拉普拉斯锐度 0.0011~0.0013，后者 0.0106——孤立解出来的图锐 5 倍、身体人形还在但**没有五官**。对照静区两种解法锐度基本一致。→ 案子劈成两级：**身体级"人形消失"发生在解码层**（上下文把画面搅了）；**脸部级"没五官"连孤立解码都没有**——latent 里本来就没写进去，是模型的锅。后者归本节点管。

**第 2 步：给 VAE 洗清嫌疑。** 真实武打片段 encode→decode 往返：快帧保留 89.3% 锐度、慢帧 96.9%，结构零错误。→ "VAE 解不了快动作"排除，快动作只有一层"变软税"。锅在**生成交付的 latent 干不干净**。

**第 3 步：own-vs-prev 回归，定罪解码器的因果窗口。** 崩窗 tok88 对自身帧 R² 塌到 0.548、对**上一帧 R²=0.619 反超**——旧帧内容泼进了当前帧 = 解码器因果注意力窗口对齐失败。（顺带：视觉模型看缩略图判了三次三个方向，全部废弃——这种定量只能像素回归，不能靠眼睛。）

**第 4 步：上下文重置当"诊断性治疗"。** 崩窗入口处切断、分段独立解码：tok88 的 own-R² 从 0.548 拉到 0.959，入口帧重置即痊愈；但 tok91/92 重置不重置都趴在 0.11~0.32——**latent 本身就是垃圾叠加态，谁也救不了**。→ 责任田划清：窗口入口第一帧=解码器罪（姊妹工作 H3DecodeSteer 管）；窗口体内=生成端罪——**本节点的辖区**。

**第 5 步：注意力称重，拿到作案动机的数字。** 离线加载 34G UNET + 真 refmod，逐块手算 softmax，把每个 query 的注意力按"自己/邻帧/更远/参考/文本/音频"分桶：静区=抄自己（dt0 占 0.42~0.50）；崩区=从自己身上偷质量给邻帧（self −7.4pp、邻帧 +8.1pp，窗口入口邻帧占比 33.4%）；**ref 从来不是主渠道**（基线 ~7%，崩了也只掉 1 个点）。→ 直接给出干预剂量：ref 抬到 25% 至少要 +1.3~1.7 nats（`logit_ref` 起点）；压邻帧从 −1.5/−3.0 起步（`logit_nb`）。

**第 6 步：先试 RoPE 相位，撞了天花板，换武器。** 节点第一版其实是用 RoPE 相位偏移给邻帧降权的，离线扫参发现硬上限：时间频率谱 16 个通道里只有约 5 个真正区分相邻 token，最高频通道还混叠，alpha 到 1.2~1.6 饱和。根因：**门在内容 logits 上**——Wq/Wk 在训练里学会了"大动作时不回头看清晰参考"（训练 GT 动作期本来就糊），RoPE 相位这把钥匙开不了这把锁。必须直接改 attention score 本身 → **logit 偏置方案诞生**，RoPE 那套整个删掉。

**第 7 步：分层 A/B，参数定型。** `logit_ref`/`logit_nb` 对小脸保持和人物漂移有效；`ref_gain` 单独开大反而"更浓但不像"——V 增益只改捞回的量、不改看谁的方向。→ **方向靠 logit、浓度归浓度，`ref_gain=1` 为基线**。

**第 8 步：两次"静默空转"事故塑造了工程纪律。**
- 旧版 logit 走 `flex_attention score_mod`，在 Windows cp936 环境触发 GBK `UnicodeDecodeError` 后**静默退回无 mask attention**——旧日志 2275 条全部 flex=False，那些跑次里参数非零但等于没干活。教训：**干预必须带生效指纹**（现在每次 patch 打 `[H3MotionRefSteer] native-mask on:` banner，mask 契约进测试断言）。
- v2 时期两段式采样"第 3 步必 OOM"：查出 gain 路径每层整份 clone V（≈5 GiB×50 层/step）和拿 `data_ptr()` 做键的缓存钉住 292 MB 旋转表两个泄漏。修法：就地 `index_copy_` + LRU-1，并立下"热路径绝不 clone `[S,*]`、forward 级 scratch 用完即焚"的实现纪律。

> 一句话总结路径：**先验工具 → native/iso-tok 劈开解码罪与模型罪 → 往返实验给 VAE 脱罪 → 回归+重置锁定因果窗口 → 注意力称重拿到剂量 → RoPE 天花板逼出 logit 方案 → 分层 A/B 定参。**

## 测试与性能

`test_attention.py`（本仓 `.gitignore` 忽略，作者本地保留）：CPU 与 CUDA 各 15 项——独立 softmax 参考解验证两种偏置及组合、未选 query 与官方输出逐位一致、零偏置=原生路径、V 增益不动 Q/K、后端 mask 契约、不支持 mask 时的回退、MODEL-only 接口、显存预留的失败恢复等。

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
