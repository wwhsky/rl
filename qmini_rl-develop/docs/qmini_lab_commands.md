# Qmini Lab 环境配置、辨识与训练命令

本文档用于在训练电脑上快速配置 Isaac Lab + PACE 工作环境，并运行 Qmini 的 PACE 参数辨识、RoboTamer 训练和策略验证。

## 0. 路径变量

先根据训练电脑上的实际路径修改这两行。后续命令可以直接复制执行。

```bash
export PACE_ROOT=~/pace-sim2real-protect
export ISAACLAB_SH=~/IsaacLab/isaaclab.sh
```

如果训练电脑使用 conda 环境安装 Isaac Lab，也可以先激活环境，然后仍然使用 `$ISAACLAB_SH -p` 启动脚本。

```bash
conda activate <isaaclab_env>
cd $PACE_ROOT
```

## 1. 安装 PACE 扩展

首次拷贝代码到训练电脑后执行一次。后续如果只是改 Python 源码，一般不需要重复安装。

```bash
cd $PACE_ROOT
$ISAACLAB_SH -p -m pip install -e source/pace_sim2real
```

确认任务已经注册成功：

```bash
cd $PACE_ROOT
$ISAACLAB_SH -p scripts/list_envs.py | grep -E "Isaac-Pace-Qmini|Isaac-Qmini-RoboTamer"
```

期望能看到：

```text
Isaac-Pace-Qmini-v0
Isaac-Qmini-RoboTamer-v0
```

## 2. 准备辨识数据

`scripts/pace/fit.py` 默认读取：

```text
data/qmini/chirp_data.pt
```

如果已经有实机采集数据，把它放到该路径。文件里需要包含：

```text
time
dof_pos
des_dof_pos
```

如果只是先用仿真数据跑通流程，可以生成一份 chirp 数据：

```bash
cd $PACE_ROOT
$ISAACLAB_SH -p scripts/pace/data_collection.py \
  --task Isaac-Pace-Qmini-v0 \
  --num_envs 1 \
  --duration 20 \
  --min_frequency 0.1 \
  --max_frequency 10.0 \
  --headless
```

生成结果：

```text
data/qmini/chirp_data.pt
```

## 3. 运行 PACE 参数辨识

推荐先用 4096 个并行环境跑辨识。如果显存不够，把 `--num_envs` 降到 `2048` 或 `1024`。

```bash
cd $PACE_ROOT
$ISAACLAB_SH -p scripts/pace/fit.py \
  --task Isaac-Pace-Qmini-v0 \
  --num_envs 4096 \
  --headless
```

辨识日志会写到：

```text
logs/pace/qmini/
```

辨识结束后，把最新的均值参数整理成训练默认读取的位置：

```bash
cd $PACE_ROOT
mkdir -p logs/pace/qmini/latest
LATEST_MEAN=$(find logs/pace/qmini -name 'mean_*.pt' | sort | tail -n 1)
cp "$LATEST_MEAN" logs/pace/qmini/latest/mean.pt
ls -lh logs/pace/qmini/latest/mean.pt
```

RL 训练环境会在 reset/startup event 中读取：

```text
logs/pace/qmini/latest/mean.pt
```

如果这个文件不存在，代码会使用默认参数，也能跑通训练，但 sim2real 意义会弱一些。

## 4. 启动 Qmini RoboTamer 训练

默认任务名：

```text
Isaac-Qmini-RoboTamer-v0
```

4096 环境、5000 iteration 训练命令：

```bash
cd $PACE_ROOT
$ISAACLAB_SH -p scripts/rsl_rl/train.py \
  --task Isaac-Qmini-RoboTamer-v0 \
  --num_envs 4096 \
  --max_iterations 5000 \
  --headless
```

训练日志和 checkpoint 默认保存到：

```text
logs/rsl_rl/qmini_robo_tamer_manager/<timestamp>/
```

如果要给 run 加名字：

```bash
cd $PACE_ROOT
$ISAACLAB_SH -p scripts/rsl_rl/train.py \
  --task Isaac-Qmini-RoboTamer-v0 \
  --num_envs 4096 \
  --max_iterations 5000 \
  --run_name qmini_pace_mean \
  --headless
```

## 5. 断点续训

把 `<run_dir>` 和 `<checkpoint>` 替换成实际目录和模型文件名。

```bash
cd $PACE_ROOT
$ISAACLAB_SH -p scripts/rsl_rl/train.py \
  --task Isaac-Qmini-RoboTamer-v0 \
  --num_envs 4096 \
  --max_iterations 5000 \
  --resume \
  --load_run <run_dir> \
  --checkpoint <checkpoint> \
  --headless
```

示例：

```bash
cd $PACE_ROOT
$ISAACLAB_SH -p scripts/rsl_rl/train.py \
  --task Isaac-Qmini-RoboTamer-v0 \
  --num_envs 4096 \
  --max_iterations 5000 \
  --resume \
  --load_run 2026-06-08_10-30-00_qmini_pace_mean \
  --checkpoint model_2000.pt \
  --headless
```

## 6. Play 验证与导出策略

最省事的方式是不手写 checkpoint 路径，直接让 `play.py` 自动选择最新 run 里的最新 `model_*.pt`：

```bash
cd $PACE_ROOT
$ISAACLAB_SH -p scripts/rsl_rl/play.py \
  --task Isaac-Qmini-RoboTamer-v0 \
  --num_envs 16
```

如果想显式指定某个 run，但仍然自动选择该 run 里的最新 `model_*.pt`：

```bash
cd $PACE_ROOT
$ISAACLAB_SH -p scripts/rsl_rl/play.py \
  --task Isaac-Qmini-RoboTamer-v0 \
  --num_envs 16 \
  --load_run 2026-06-08_10-30-00_qmini_pace_mean
```

如果确实要加载某个固定 checkpoint，再传完整路径。不要直接把 `<run_dir>` 这样的占位符原样复制到 shell：

```bash
cd $PACE_ROOT
$ISAACLAB_SH -p scripts/rsl_rl/play.py \
  --task Isaac-Qmini-RoboTamer-v0 \
  --num_envs 16 \
  --checkpoint logs/rsl_rl/qmini_robo_tamer_manager/2026-06-08_10-30-00_qmini_pace_mean/model_2000.pt
```

如果只想 headless 录一段视频并导出策略，也推荐直接让脚本自动找最新 checkpoint：

```bash
cd $PACE_ROOT
$ISAACLAB_SH -p scripts/rsl_rl/play.py \
  --task Isaac-Qmini-RoboTamer-v0 \
  --num_envs 16 \
  --headless \
  --video \
  --video_length 200
```

`play.py` 会导出：

```text
logs/rsl_rl/qmini_robo_tamer_manager/<run_dir>/exported/policy.pt
logs/rsl_rl/qmini_robo_tamer_manager/<run_dir>/exported/policy.onnx
```

## 7. 常用检查命令

查看最新辨识结果：

```bash
cd $PACE_ROOT
find logs/pace/qmini -name 'mean_*.pt' | sort | tail -n 10
ls -lh logs/pace/qmini/latest/mean.pt
```

查看最新训练 run：

```bash
cd $PACE_ROOT
ls -lt logs/rsl_rl/qmini_robo_tamer_manager | head
```

查看某个 run 的 checkpoint：

```bash
cd $PACE_ROOT
ls -lh logs/rsl_rl/qmini_robo_tamer_manager/<run_dir>/model_*.pt
```

启动 TensorBoard：

```bash
cd $PACE_ROOT
tensorboard --logdir logs/rsl_rl/qmini_robo_tamer_manager --bind_all --port 6006
```

## 8. 最短执行链

训练电脑已经装好 Isaac Lab、代码已经拷贝完成时，最短流程如下：

```bash
export PACE_ROOT=~/pace-sim2real-protect
export ISAACLAB_SH=~/IsaacLab/isaaclab.sh
cd $PACE_ROOT

$ISAACLAB_SH -p -m pip install -e source/pace_sim2real

# 确保 data/qmini/chirp_data.pt 已经存在，或先运行 data_collection.py 生成仿真数据。
$ISAACLAB_SH -p scripts/pace/fit.py --task Isaac-Pace-Qmini-v0 --num_envs 4096 --headless

mkdir -p logs/pace/qmini/latest
LATEST_MEAN=$(find logs/pace/qmini -name 'mean_*.pt' | sort | tail -n 1)
cp "$LATEST_MEAN" logs/pace/qmini/latest/mean.pt

$ISAACLAB_SH -p scripts/rsl_rl/train.py \
  --task Isaac-Qmini-RoboTamer-v0 \
  --num_envs 4096 \
  --max_iterations 5000 \
  --headless
```

## 8. 常用指令

```bash
python scripts/rsl_rl/train.py --task Isaac-Qmini-RoboTamer-v0 --num_envs 4096 --max_iterations 5000 --headless

bochu@bochu-Z790-D:~/code/zhd/pace-sim2real-protect/scripts$ python convert_chirp_csv_to_pt.py /home/bochu/code/zhd/pace-sim2real-protect/data/qmini/chirp_collect1.csv -o /home/bochu/code/zhd/pace-sim2real-protect/data/qmini/chirp_collect1.pt --dtype float64

python scripts/rsl_rl/play.py --task Isaac-Qmini-RoboTamer-v0 --num_envs 4096 --checkpoint logs/rsl_rl/qmini_robo_tamer_manager/2026-06-08_17-38-26/model_5000.pt

python scripts/pace/fit.py --task Isaac-Pace-Qmini-v0 --num_envs 128

python scripts/rsl_rl/export_qmini_onnx.py --checkpoint logs/rsl_rl/qmini_robo_tamer_manager/2026-06-09_12-40-37/model_3200.pt 
场景需要修改，应该根据多少个环境动态的修改长宽
```
