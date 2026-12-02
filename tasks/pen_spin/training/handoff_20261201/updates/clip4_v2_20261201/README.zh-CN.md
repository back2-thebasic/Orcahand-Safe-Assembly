# 最新 clip4 V2 更新：2026-12-01

这是在原交接包上的小型更新，包含最新 clip4 的两份数据、对应索引、引用信息、生成代码、生成报告和更新后的文件清单。clip2 没有变化。源码和 NPZ 文件可以直接在本目录的 `workspace/` 中查看。

**原来的 `training_workspace.tar.gz` 保留为基础包，单独下载它不会得到此次修复。** 请同时获取本更新目录。

在 `handoff_20261201` 目录运行以下命令。若还未解压基础包，先执行 `tar -xzf training_workspace.tar.gz`；建议使用新的工作目录，避免覆盖自己已修改的示范或源码。

```bash
# 1. 检查更新文件及基础工作区是否完整，不修改任何文件。
python3 updates/clip4_v2_20261201/apply_update.py ./orcahand_training_workspace --check

# 2. 将最新数据和代码写入解压后的工作区，不会启动训练。
python3 updates/clip4_v2_20261201/apply_update.py ./orcahand_training_workspace

# 3. 验证更新后工作区的文件校验值。
python3 orcahand_training_workspace/verify_handoff.py
```

如果解压目录放在其他位置，用它的完整路径替换 `./orcahand_training_workspace`。脚本会先检查内容；发现已有文件与基础版和本次更新均不一致时停止，避免覆盖自己的改动。同一更新可以重复执行。

激活兼容的 MuJoCo Python 环境后查看新版：

```bash
cd orcahand_training_workspace

# 无窗口检查 clip4 的加载、关节限位和抽样正向运动学。
python tasks/pen_spin/training/sim2real_20261130_v2/view_reference.py --clip clip_004 --check

# macOS：在窗口中查看 clip4。Linux 有桌面显示时把 mjpython 换为 python。
mjpython tasks/pen_spin/training/sim2real_20261130_v2/view_reference.py --clip clip_004 --speed 1
```

## 最新状态

- clip4：846 帧，16.90 秒。
- 最新生成报告记录：指间最大穿透约 0.962 mm、笔与手最大穿透约 2.994 mm，已在原来的 1 mm / 3 mm 几何检查容差内。
- 报告同时记录：参考速度最高约为名义上限的 1.274 倍，加速度约为 12.959 倍。几何修复不等于动力学验证通过。
- 本次只做上传前的数据完整性、加载和更新流程检查，没有重新进行动力学审查，也没有启动 RL 训练。
- 旧 `review_20261201/` 中对 clip4 的审查针对旧数据，不能作为此次新版的验证结果。
- 当前注册的 V2 训练任务仍只选择 clip2；此次没有新增 clip4 训练任务。

新版 clip4 SHA256：`8b3ee114d5621ec2da443d4532c62b1123b1f24021b449b1a0527a048d858e53`。
