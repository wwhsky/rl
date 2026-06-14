# © 2025 ETH Zurich, Robotic Systems Lab
# Author: Filip Bjelonic
# Licensed under the Apache License 2.0

import os
from pathlib import Path

# 可选的工程根目录环境变量。服务器或容器里如果目录结构比较特殊，可以显式设置：
#   export PACE_ROOT=/path/to/pace-sim2real
# 这样所有通过 `project_root()` 拼出来的数据、模型、日志路径都会基于这个目录。
PACE_ROOT_ENV = "PACE_ROOT"


def project_root() -> Path:
    """返回当前 PACE 工程的根目录。

    查找优先级：

    1. 如果设置了环境变量 `$PACE_ROOT`，直接使用它。
       这是服务器部署时最稳定的方式。
    2. 从当前文件位置向上逐级查找 `.project-root` 或 `.git` 标记。
       这适合源码 checkout 后直接运行脚本的情况。
    3. 如果前两种都失败，则退回到相对当前文件向上 3 层的位置。

    这个函数的作用是避免在代码里写死绝对路径。例如 Qmini USD、采集数据、日志目录
    都可以通过 `project_root() / "model" / ...` 这种方式定位。
    """
    if PACE_ROOT_ENV in os.environ:
        return Path(os.environ[PACE_ROOT_ENV]).expanduser().resolve()

    here = Path(__file__).resolve()
    # 从当前文件开始逐级向上找工程标记。`.project-root` 适合没有 git 信息的打包目录，
    # `.git` 适合普通开发 checkout。
    for parent in [here] + list(here.parents):
        if (parent / ".project-root").exists() or (parent / ".git").exists():
            return parent

    # 兜底：当前文件位于 `source/pace_sim2real/pace_sim2real/utils/paths.py`，
    # 向上 3 层通常能到 `source/pace_sim2real` 或其附近。这个路径不如前两种稳，
    # 但可以避免在极端情况下直接崩溃。
    return here.parents[3]
