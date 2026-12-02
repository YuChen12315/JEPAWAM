# Robot Simulator (Robot Viewer)

用 Playwright 驱动 [Robot Viewer](https://viewer.robotsfan.com/)，加载本地 URDF 并按关节角可视化姿态。

## 安装

```bash
pip install playwright
playwright install chromium
```

`playwright` 也已写入仓库根目录 `requirements.txt`。

## 用法

```python
from tools.robot_simulator import RobotSimulator

with RobotSimulator("path/to/robot.urdf") as sim:
    print(sim.get_joint_names())
    # 单位：弧度；顺序与网页侧栏可控关节一致
    sim.step([0.0, 0.5, -0.3])
```

参数：

| 参数 | 默认 | 说明 |
|------|------|------|
| `urdf_path` | 必填 | 本地 URDF / Xacro 路径 |
| `mesh_root` | URDF 所在目录 | 递归收录 mesh 等资源，供相对路径 / `package://` 解析 |
| `url` | `https://viewer.robotsfan.com/` | Viewer 地址 |
| `headless` | `False` | 可视化默认打开有界面浏览器 |
| `timeout_ms` | `60000` | 页面与模型加载超时 |

CLI 示例：

```bash
python tools/viz_robot.py path/to/robot.urdf --joints 0,0.5,-0.3
```

## 说明

- 站点无公开 HTTP API，本工具通过页面内 `window.app` 注入文件并驱动关节滑条。
- `step` 只更新非 `fixed` 关节；值偏少只更新前缀，偏多会截断并 warning。
- 调用结束后请 `close()` 或使用 `with`，以释放浏览器进程。
