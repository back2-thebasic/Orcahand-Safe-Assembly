# 转笔策略 ftA 10000（2026-12-03）

[English](README.md)

这是目前最好的 OrcaHand v1 转笔策略。打包的目的是在上真机之前，先核对**实验室现在的感知和关节读数，与策略训练时看到、期望的输入是否对得上**：坐标系、单位、四元数和轴的约定、更新频率、延迟、关节顺序、时序。

状态：
- 策略**只在仿真里评估过**，没有在真手上跑过。
- 团队分支 `share-penspin-handoff-20261201` 上的部署工具，要先做“[上真机前要处理的问题](#上真机前要处理的问题)”里列出的修改，才能跑这个策略。

## 策略

| | |
|---|---|
| 检查点 | [`policy/model_10000.pt`](policy/model_10000.pt)，训练 run `2026-12-03_10-32-53_ftA`，第 10000 轮，sha256 `3c7d7c4bbecdd21e93290f3510800684c30964e917c884420fe4d1709ac216dd` |
| 导出格式 | TorchScript、ONNX（opset 13，`obs[1,127] → actions[1,16]`，与团队 `export_bundle.py` 的约定一致）、纯 numpy。都和原策略逐一核对过，见 [`policy/`](policy/README.md)。 |
| 任务 | `OrcaHandV1_PenSpin_Lab20261130v3n8_Clip2_DR`（mjlab 1.6 + rsl_rl 5.4.2 PPO，在参考关节目标上叠加残差） |
| 训练过程 | 两段：<br>• v3n（第 0–7500 轮）：从头训练，clip2 从第一帧起步。<br>• ftA（第 7500–10000 轮）：同一段动作改为从源时间 0.8 s 起步继续微调，起步保持比例 0.4，4096 个环境。0.8 s 是设定的起点，最近的 v3n 帧（第 64 帧）在 0.818 s。<br>任务代码、奖励、随机化、实测舵机模型、15 Hz 相机模型都和团队交接时一样。 |
| 跟踪的参考动作 | **v3n8 参考（Wuji clip_002 重定向）**，见下方说明。 |

关于参考动作：
- **来源**：Wuji 官方转笔数据集的 `02_continuous_single_axis/clip_002`，包含 MediaPipe 手部关键点和笔的位姿，658 帧，50 Hz。
- **处理**：先重定向到 OrcaHand v1，再按 2026-11-30 在实验室手上测得的关节范围重新拟合。然后用 V3 的 v3n 版本：在 1.84 s 处裁剪，按实测的舵机速度、加速度预算放慢 1.228 倍。最后从源时间 0.818 s 处截取，共 631 帧。
- **注意**：名字里的“20261130”是测量硬件的日期，**这段动作不是实验室录的**。完整来源链见 [`demonstration/`](demonstration/README.md)。

### 为什么选这个检查点

以下都是仿真结果，clip 从源时间 0.8 s 起步：

| 测试 | ftA 10000 | v3n 7500（微调前） |
|---|---|---|
| 名义条件（播放配置：名义舵机，无随机化，无噪声的 15 Hz 相机） | 完整转完，笔误差中位数 1.88 cm / 5.6° | 完整转完 |
| 只有随机化（训练时的物理随机化和观测噪声，没有推力、动作屏蔽和重置噪声），1024 回合 | **89.6% ± 1.9**；起步阶段掉笔 0.1% | 78.1% |
| 压力测试（再加上全强度的推笔、推指尖、动作屏蔽和重置噪声），2048 回合 | **47.0%** [44.9, 49.2] | 38.7% |

- **成功的定义**：起步保持 1 s 后跑完整段参考，期间笔的中心在手掌系下始终没有偏离超过 5 cm，笔轴偏角始终没有超过 60°。
- **选它的理由**：
  - 压力测试和 ftA 9000、ft0 8500 在误差内并列第一，无推力时也在第一梯队；
  - 起步掉笔最少：压力测试下 34.4%，无推力时 0.1%；
  - 位于训练中第 10147 轮那次小的不稳定之前。
- 所有微调检查点的完整表格见 [`eval/`](eval/README.md)。

失败主要发生在两处：
- **起步保持阶段**：压力测试中约 35% 的回合在 1 s 的起步保持阶段掉笔。这是推力造成的，没有推力时只有 0.1%。
- **快速转动阶段**：其余失败大多集中在源时间 5.75–7.0 s 的快速转笔，以笔轴偏离为主。

视频：
- [`videos/ftA10000_nominal_start0.8s.mp4`](videos/ftA10000_nominal_start0.8s.mp4)：名义条件。最后一帧是环境自动复位回起始姿态的画面，不是转笔结束时的画面。
- [`videos/ftA10000_stress_seeds1-4_start0.8s.mp4`](videos/ftA10000_stress_seeds1-4_start0.8s.mp4)：压力测试，连续 4 个回合，没有挑选。结果依次是：起步掉笔、起步掉笔、6.10 s 失败、成功。

## 目录

| 目录 | 用途 |
|---|---|
| [`docs/`](docs/README.md) | **从这里开始**，见下方说明。 |
| [`policy/`](policy/README.md) | 检查点和训练参数；TorchScript、ONNX、numpy 三种导出及测试向量；导出验证；输入敏感度表。 |
| [`rollouts/`](rollouts/README.md) | 每个控制步（50 Hz）的仿真轨迹，见下方说明。 |
| [`demonstration/`](demonstration/README.md) | 策略跟踪的参考动作：逐帧的 CSV/NPZ（关节目标、笔在世界系和手掌系下的位姿、源时间），从 Wuji 原始 clip 起的每个中间阶段，以及时间对应关系。 |
| [`overlay/`](overlay/README.md) | 14 个补丁文件，让团队训练工作区（`share-penspin-handoff-20261201`）能建出 `OrcaHandV1_PenSpin_Lab20261130v3n8_Clip2_DR`。附 `apply_overlay.sh` 和冒烟测试。已端到端实测：打补丁后的团队工作区能逐位复现本包的轨迹。 |
| [`eval/`](eval/README.md) | 所有微调检查点的大样本评估汇总。 |
| [`videos/`](videos/) | ftA 10000 的名义条件和压力测试视频。 |

`docs/` 的内容：
- [`POLICY_IO.md`](docs/POLICY_IO.md)：精确的输入/输出规范，在运行中的环境里逐项核对过。内容包括：
  - 127 维观测；
  - 16 维动作，以及它怎样变成关节目标；
  - 坐标系、单位、关节顺序、时序；
  - 相机模型和延迟预算；
  - 和团队部署指南的逐条对比（第 7 节）；
  - 感知核对步骤（第 8 节）。
- 其他文件：
  - `policy_io.json`：机器可读版本；
  - `golden_trace_play.npz`：一整段名义回合，含所有中间量；
  - `reference_command_v3n8_clip_002.npz`；
  - `tools/obs_builder_reference.py`：只依赖 numpy 的观测构建参考实现。

`rollouts/` 的内容：
- **三段轨迹**：一段名义条件；压力测试成功、失败各一段，按事先定的规则从种子 1–10 里选出。每段都记录了每个观测项、动作、关节目标、关节状态，以及笔在世界系和手掌系下的位姿，有 CSV、NPZ 和图。
- **对齐工具** [`tools/align_lab_log.py`](rollouts/tools/align_lab_log.py)：把 `penspin_deploy --log` 的日志对到轨迹上，逐帧比较笔的观测、笔的数据年龄、关节、原始动作和关节目标。

## 核对实验室感知：从哪里开始

1. **先读规范**：读 [`docs/POLICY_IO.md`](docs/POLICY_IO.md) 第 0–2 节，了解感知需要提供什么；再按第 8 节的步骤逐项核对。
2. **核对起始姿态**：
   - 把手摆到 v3n8 参考的第 0 帧：发送 [`demonstration/demonstration_v3n8.csv`](demonstration/demonstration_v3n8.csv) 第 0 行的 `ticks_*` 列，或者把 `docs/policy_io.json → start_pose.reference_qpos_frame0_rad` 经 `joint_mapping.json` 换算后发送。**不要用现有 `clip002_004_dr_scratch` 部署包的起始（EASE）姿态**：它的第 0 帧和 v3n8 的第 0 帧最多差 38°（中指 pip；拇指 abd 差 35.5°）。
   - 笔放进起始握姿，把感知到的笔在手掌系下的位姿，和该 CSV 第 0 行的 `pen_palm_*` 列比较，或和 `policy_io.json` 里的 `start_pose` 比较。比较笔轴方向或旋转本身，**不要逐分量比四元数**：各文件里四元数的正负号不统一。
   - 通过标准：笔的中心相差 1–2 cm 以内；手掌系下 A_top 方向约为 (0.912, −0.065, 0.405)，且绝不能反向。结果取决于手掌坐标系的标定（M6）。
3. **核对一次实际运行**：
   - 只有用从 `OrcaHandV1_PenSpin_Lab20261130v3n8_Clip2_DR` 导出的部署包（先完成 M1）录的日志才有意义；用现有部署包录的日志跟踪的是另一段动作。如果 M2 没修，工具里的训练规则检查会报出夹限差异。
   - 用 [`rollouts/tools/align_lab_log.py`](rollouts/tools/align_lab_log.py) 把日志对到 `rollouts/nominal_seed7.npz` 上：
     ```bash
     python -B rollouts/tools/align_lab_log.py <spin_log>.npz --plot --out-prefix <dir>/run1
     ```
   - 工具会逐帧比较笔的观测、笔的数据年龄、关节位置、原始动作、关节目标，和策略在仿真里看到的是否一致。如果日志的帧数或起始姿态和 v3n8 参考对不上，工具会拒绝处理，加 `--force` 可以强制执行。
   - 这个工具目前只用按部署代码格式构造的合成日志测过。
4. **核对仿真回答不了的部分**：相机端到端延迟、手掌坐标系的标定链、手相对重力的倾斜、关节角约定。见下面的列表。

## 关键约定速览

都在运行中的代码里核对过，细节见 `docs/POLICY_IO.md`。

- **时序**：
  - 控制频率 50 Hz，每步 0.02 s，等于 4 个 0.005 s 的物理步。
  - 参考动作 631 帧、50 fps，每个控制步走一帧；帧的总时长 12.62 s，首帧到末帧跨度 12.60 s。
  - 复位后第 0–49 步看到的都是第 0 帧：第 0–48 步是起步保持（HOLD），第 49 步是第 0 帧，对应部署的第一个 POLICY 步。第 k 帧在第 49+k 步，总共 680 步。
- **源时间**：
  - 裁剪后的源时间 = source_frame/50 − 1.84。
  - 第 0 帧是 0.818 s，第 630 帧是 11.30 s。
  - 每个控制步推进 0.30–1.00 个源帧。
- **观测**：127 个 float32 原始值，归一化在网络内部完成，依次是：
  - `motion` [0:73]：只来自参考动作；
  - `joint_pos` [73:89]：绝对的 MuJoCo qpos，按实验室 `joint_mapping.json` 换算，`qpos = rad_per_tick·ticks + offset_rad`；
  - `joint_vel` [89:105]：乘以 0.25；
  - `object_pose` [105:111]：笔，来自感知；
  - `last_action` [111:127]：上一步的原始输出。
- **笔的观测**：
  - 取笔杆中点沿笔的 +X 轴（指向 A_top 端）±0.10 m 的两个点，表示在 `right_palm_link` 坐标系下。
  - 每个坐标经过 0.15·tanh(c/0.15) 压缩，+X 那个点在前。
  - 不观测绕笔杆的滚转。**笔的两端对调不对称**，等于 180° 的误差。
- **训练时的相机模型**：
  - 15 Hz 采样保持，再加 1 个控制步的滞后，所以观测到的位姿有 20–80 ms 的“年龄”，均值 44 ms。
  - 训练中还加了：每回合固定偏差（±8 mm、±0.05 rad）、每帧抖动（±2 mm、±0.015 rad）、丢帧。
  - **从曝光到控制步的端到端延迟要求**：相机 15 Hz 时必须 ≤ 13.3 ms，才不超出训练见过的年龄范围；30 Hz 时 ≤ 46.7 ms。
  - 部署日志里的 `pen_age` 只是真实年龄的下限。
- **动作**：
  - `target = reference_qpos[frame] + EMA_0.5(clip(0.5·raw, ±0.6))`。
  - 结果夹到 profile 的 `command_range_rad`（实验室可用范围收窄 1°），**不是** MJCF 的 ctrlrange。
  - 名义条件下每个控制步都会触发这个夹限。
- **关节顺序**（动作和关节观测相同）：
  - 先是 `right_finger1_joint1..4`（拇指 mcp、abd、pip、dip）；
  - 然后手指 2–5 依次是 `joint2`（abd）、`joint1`（mcp）、`joint3`（pip）；
  - 对应舵机 ID 依次为 13、14、16、15、3、2、1、4、9、8、12、10、11、5、7、6。
- **四元数和坐标系**：
  - 四元数是 (w, x, y, z)，实部在前，Hamilton 约定；各文件之间正负号不统一。
  - 手掌坐标系就是 MuJoCo 的 `right_palm_link` 刚体：+X 从拇指/食指一侧指向小指，+Y 指出掌心（手指弯曲的那一侧），+Z 指向指尖（见 `docs/POLICY_IO.md` 第 1.2 节）。
  - 训练时重力在手掌系下是 (0.0383, −0.9750, 0.2188)：手掌 +Y 偏离竖直向上 12.8°，手指方向（手掌 +Z）比水平低 12.6°。
  - 团队的笔标签坐标系（`pen_tags.json`）是 +Z 指向 A_top，策略的笔坐标系是 +X 指向 A_top，部署代码里的 `POLICY_IN_TAG` 负责两者的转换。
- **关节映射**：`joint_mapping.json` 在团队训练工作区的 `orcahand_training_workspace/tasks/pen_spin/orcahand_sim2real_info_20261130/joint_mapping/joint_mapping.json`。同样的系数也在 `docs/policy_io.json → joints[].lab_rad_per_tick / lab_offset_rad` 里。

## 上真机前要处理的问题

和团队部署指南对比（`docs/POLICY_IO.md` 第 7 节）发现了下面这些差异。本包没有修改它们，留给团队决定：

| 编号 | 严重程度 | 问题 |
|---|---|---|
| M1 | 高 | **部署包和参考动作**：`deploy/export_bundle.py` 强制使用旧 recipe（`orcahand_v1_continuous_single_axis__clip_00X.json`，任务 `…Continuous002004_DR`）。现有的部署包 `clip002_004_dr_scratch` 用的是另一段 658 帧的 clip_002。这个策略需要先打上 `overlay/` 补丁，再从 v3n8 任务导出部署包，并且不要覆盖 recipe。 |
| M2 | 高 | **关节目标夹限**：部署代码夹到 MJCF 的 ctrlrange。它比训练时的夹限宽，最多宽 19.1°（拇指 mcp 下限）、15.6°（无名指 abd 上限）。策略训练时用的是 `command_range_rad`，约三分之一的关节控制步都触发夹限。 |
| M3 | 高 | **关节角约定**：部署代码通过 orca_core 的角度加 MJCF 的 qpos0 偏移来换算，它自己的文档也写着“还需要在手上确认”。策略训练用的是 `joint_mapping.json`，两者需要确认相差在 1° 左右以内。 |
| M4 | 中 | **手的朝向**：训练时手指比水平低 12.6°。部署指南的 `--wrist-deg 0` 和实验室“手掌朝上、放平”的测量，都没有说明和重力的关系。 |
| M5 | 中 | **笔的延迟**：从来没有端到端测过。日志里的 `pen_age` 不含曝光、USB 和驱动的时间。 |
| M6 | 中 | **手掌坐标系的标定链**：`wrist_tag.yaml` 还是占位值。部署指南用的是 AprilTag 0，实验室用的是 tag 320 加手腕铰链模型。误差需要远小于 ±8 mm / 0.05 rad（2.9°）。 |
| M7–M12 | 中/低 | 起步保持时长（训练时第 0 帧保持 0.5–3 s）、起步容差、关节速度估计、执行器延迟、部署配置里的相机字段、实时跳帧时的帧序号。见第 7 节。 |

## 从团队仓库建出这个任务

在 git 仓库以外的临时目录里运行。`<repo>` 是你本地 clone 的这个仓库（back2-thebasic/Orcahand-Safe-Assembly），`<release>` 是本目录。

```bash
git -C <repo> fetch origin
git -C <repo> show origin/share-penspin-handoff-20261201:tasks/pen_spin/training/handoff_20261201/training_workspace.tar.gz > training_workspace.tar.gz
tar -xzf training_workspace.tar.gz
bash <release>/overlay/apply_overlay.sh orcahand_training_workspace
python -B <release>/overlay/smoke_test.py --workspace orcahand_training_workspace
```

Python 环境用团队交接说明里的那套：Python 3.11、torch 2.7.1、mjlab 1.6.0、mujoco 3.11.0、warp-lang 1.19.0、rsl-rl-lib 5.4.2。细节和测试记录见 [`overlay/README.md`](overlay/README.md)。

## 验证与完整性

- [`VERIFICATION.md`](VERIFICATION.md)：对整个包的独立复核。
- 每个子目录也有自己的验证：
  - `policy/EXPORT_VERIFICATION.md`
  - `docs/POLICY_IO.md` 第 6 节
  - `rollouts/tools/verify_traces.py`
  - `demonstration/verification.json`
  - `overlay/TEST_LOG.md`
- `policy/`、`docs/`、`rollouts/`、`demonstration/`、`overlay/` 各有 `SHA256SUMS`；`eval/` 和 `videos/` 由顶层文件覆盖。
- [`SHA256SUMS`](SHA256SUMS) 覆盖除它自己以外的所有文件，[`MANIFEST.json`](MANIFEST.json) 覆盖除它自己和 `SHA256SUMS` 以外的所有文件，可以用 `shasum -a 256 -c SHA256SUMS` 校验。
- 运行包里的 Python 工具时加 `-B`（`python -B`），避免在包里生成 `__pycache__`。
- 所有文件都在 macOS arm64（CPU）上生成和检查。发布的脚本没有在 Linux 或 CUDA 上测过。

## 已知问题

- **训练不稳定**：微调过程中偶尔有回合数值爆炸，导致价值函数损失暴涨、策略崩溃：
  - ftA 在第 11666 轮崩过一次，之后恢复了；
  - ft0 在第 11760 轮、ftB2k 在第 13219 轮崩溃，都没恢复；ftB2k 在第 9962 轮也崩过一次，之后恢复了；
  - ftA 10000 在 ftA 那次崩溃之前，不受影响。
  - 可能的原因：`action_rate` 惩罚项按策略的原始输出计算，而训练配置没有给原始输出设上限（`policy/params/agent.yaml` 里 `clip_actions: null`）。ftA 在第 11666 轮崩溃时，日志里的 `Episode_Reward/action_rate` 是 −7526（平时约 −1），平均回合奖励是 −2.86e6，价值函数损失冲到 3.7e12。
  - 继续训练前值得先修：给原始输出设上限（`agent.clip_actions`）、限制奖励、把数值不稳定的回合从价值目标里剔除，或者自动保留最好的检查点。
- **“unstable”终止**：笔丢掉的那一步，物理常常同时触发 `unstable` 终止（速度超限）。评估里这些回合都算作失败。
- **笔质心随机化没生效**：任务配置里的笔质心随机化，会被后面的质量/惯量事件覆盖掉，策略从没见过质心偏移。这是训练侧的问题，是生成轨迹时发现的。
- **许可证**：Wuji 的 clip 以及由它派生的数据（`demonstration/`、`overlay/`、`docs/`、`rollouts/`）都是 Apache-2.0，数据集的 LICENSE 和 NOTICE 在 `demonstration/reference/tasks/pen_spin/data/official/` 下。`overlay/` 里的 wuji-mjlab 文件是 Apache-2.0，其中两个有修改（见 `overlay/README.md`、`overlay/LICENSE.wuji-mjlab`、`overlay/NOTICE.wuji-mjlab`）。
