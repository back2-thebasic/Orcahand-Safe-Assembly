# 转笔示范与训练代码交接：2026-12-01

本目录是一次冻结的交接快照，方便队友在独立工作区解压、检查和继续修改示范。没有启动新一轮 RL 训练，也没有包含新训练的 policy。

**当前 V1、V2 都是候选示范，尚未放行正式大规模训练。** V2 clip2 的参考加速度仍超过当前名义电机约束；clip4 还有速度、加速度和穿透问题。能够播放或通过关节限位检查，不代表动力学可行。先阅读包内 V2 比较报告，再决定如何修改和做小规模实验。

## 为什么不只上传原来的 training 文件夹

原来的 `training` 主要放生成工具、说明与报告。运行时还需要修改后的 `wuji-mjlab` 源码、其目录中的参考动作、模型网格、实测硬件参数和源示范。部分 NPZ 又被内层仓库的 `.gitignore` 忽略。只上传工具目录会漏掉依赖。

本次使用压缩包保留这些依赖的相对目录关系，同时避免把内嵌的 `.git` 仓库作为子模块提交。未包含虚拟环境、训练日志、缓存、旧 policy 权重、视频和 CAD/STEP 文件。已有程序使用的旧 MuJoCo 编译场景及 contract 已保留。

## 本目录内容

- `README.md`：英文交接说明。
- `README.zh-CN.md`：中文交接和上传说明。
- `training_workspace.tar.gz`：代码、数据、模型与检查报告快照，约 74 MiB。
- `MANIFEST.json`：文件清单、逐文件 SHA256、当前状态及本地测试环境版本。
- `SHA256SUMS`：压缩包的 SHA256。
- `VERIFICATION.md`：本次干净解压验证结果及验证范围。

这是一次快照交接。以后频繁共同修改时，应在队友的工作副本中维护源码和数据版本，避免每次修改都重新提交大压缩包。

## 队友如何使用

先进入本目录，校验并解压。请在新目录解压，避免覆盖已有工作副本。

```bash
# macOS：检查压缩包是否完整。
shasum -a 256 -c SHA256SUMS
# Linux 可以用：sha256sum -c SHA256SUMS

# 解压，保留程序要求的目录结构。
tar -xzf training_workspace.tar.gz
cd orcahand_training_workspace

# 检查解压后各输入文件的内容是否与快照一致。
python3 verify_handoff.py
```

激活已有的兼容 Python 3.11 环境。依赖见解压后 `tasks/reorient/wuji-mjlab/requirements-orcahand-train.txt`，本地已验证版本见清单。GPU、CUDA 和 Linux 环境仍需在实际训练服务器验证；本包没有打包环境。

```bash
# 在依赖已安装的环境中，将包内训练源码安装为可编辑模块；不会启动训练。
python -m pip install --no-deps -e tasks/reorient/wuji-mjlab

# 无窗口检查两个 V2 示范的加载、校验和、限位及抽样正向运动学。
python tasks/pen_spin/training/sim2real_20261130_v2/view_reference.py --clip both --check
```

本地有图形界面时查看参考动作：

```bash
# macOS，在兼容环境中使用 mjpython。
mjpython tasks/pen_spin/training/sim2real_20261130_v2/view_reference.py --clip both --speed 1
# Linux 有桌面显示时将 mjpython 换为 python。
```

这里是运动学回放，手和笔的位置被参考数据直接设置，不能用来证明笔在真实物理条件下能够被抓住或转动。

## 应该查看和修改什么

- V2 比较报告：解压后的 `tasks/pen_spin/training/sim2real_20261130_v2/review_20261201/COMPARISON.zh-CN.md`。
- V2 生成工具：`tasks/pen_spin/training/sim2real_20261130_v2/prepare_v2.py`，依赖同级 V1 工具和数据；请保留完整目录。
- 实际运行时 V2 数据：`tasks/reorient/wuji-mjlab/src/wuji_mjlab/tasks/pen_spin/data/sim2real_20261130_v2/`，这里有 clip2 和 clip4。
- V2 工具旁的 `data/` 只有 clip2 的副本，不要把它误认为完整运行数据。
- 实测训练参数：`tasks/reorient/wuji-mjlab/src/wuji_mjlab/tasks/pen_spin/data/sim2real_20261130/profile.json`，V2 沿用该参数文件。
- 已注册 V2 策略训练任务：`OrcaHandV1_PenSpin_Lab20261130v2_Clip2_DR`。当前未注册 V2 clip4 或 V2 双 clip 任务。

先修正示范的初始抓握、接触及速度/加速度问题，再复查动力学，最后在实际训练机器检查依赖、配置和小规模 RL 实验。此文档不提供立即启动完整训练的命令。

## 如何上传到你的 GitHub

以下命令在你的 Mac 上执行，只暂存这个交接目录。根目录已有的其他未跟踪 README 不会被一起加入。

```bash
# 进入已配置 GitHub origin 的本地克隆。
cd /Users/su/Code/Orcahand/Orcahand-Safe-Assembly

# 查看当前修改，确认要上传的范围。
git status --short

# 为本次交接建立分支。
git switch -c share-penspin-handoff-20261201

# 只暂存本次准备的交接文件。
git add -- tasks/pen_spin/training/handoff_20261201

# 查看即将提交的文件摘要。
git diff --cached --stat

# 在本地生成提交。
git commit -m "Share pen-spin demonstration and training handoff"

# 上传这个分支到 GitHub。
git push -u origin share-penspin-handoff-20261201
```

然后在 GitHub 为该分支创建 Pull Request，目标为 `main`，检查后合并。合并后才会出现在你给出的 `main/tasks/pen_spin` 路径；上传分支本身不会更新 main。如果同名分支已经存在，请复用该分支或换一个新名称。当前交接准备阶段尚未执行暂存、提交或推送。
