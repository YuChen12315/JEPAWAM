# 环境初始化

在仓库根目录执行。`inference` 这个 profile 只设置物体初始场景用的 `HDF5_TRAJ_SOURCE_DIR`。firm / gentle 回放的初始状态脚本会自己去 `firm_force` 和 `gentle_force` 的 `replayed_demos` 里找。

```bash
conda activate tabero
source /home/yu/yu_workspace/Tabero/scripts/tools/set_replay_env.sh inference
cd /home/yu/yu_workspace/Omega-Touch
```

# 训练集动作回放 baseline

每个物体回放两条训练集动作：`firmly ...` 的最早一条，和 `gently ...` 的最早一条。默认物体是 task 0、1、2、3、5、6、7、8、9。动作是 LeRobot 里的 13 维训练动作，在和策略评测相同的 Hybrid-Tactile 环境里执行，夹爪力环是闭环的。

先看会回放哪 18 条，不启动仿真：

```bash
python eval/tabero/benchmarks/common/replay_train_force_baseline.py --list-only
```

正式回放。力记录和策略评测的 `debug_mode=5` 相同，`squeeze_pred` 来自被回放的动作，`squeeze_meas` 来自接触传感器：

```bash
python eval/tabero/benchmarks/common/replay_train_force_baseline.py --headless
```

只跑一个物体做检查：

```bash
python eval/tabero/benchmarks/common/replay_train_force_baseline.py --headless --task-ids 0
```

输出：

```text
eval/tabero/eval_result/replay_baseline/selection_<时间>.json
eval/tabero/eval_result/replay_baseline/summary_<时间>.json
eval/tabero/eval_result/replay_baseline/libero_object/task_<id>/<firmly|gently>/<时间>/exp_000_force.json
eval/tabero/eval_result/replay_baseline/libero_object/task_<id>/<firmly|gently>/<时间>/exp_000_force.png
```

`exp_000_force.json` 里对比闭环时看 `squeeze_pred` 和 `squeeze_meas`。

# 策略评测（同一套力记录）

每个物体、每个副词各 1 次。副词固定成 `firmly` 和 `gently`，目录名才和上面的回放对齐。`compare_firm_gentle` 默认会在 firmly/tightly 里抽样，力文件会落在 `mixed/` 下面。

```bash
python eval/tabero/run_task_evaluations.py \
  --policy-model deco_wm_pro \
  --checkpoint /home/yu/yu_workspace/Omega-Touch/logs/tabero_DECO_WM_PRO_dino_80m/tabero_DECO_WM_PRO_dino_80m_epoch_200_loss_0.008698.pth \
  --control-mode tactile \
  --num-total-experiments 1 \
  --no-compare-firm-gentle \
  --prompt-adverb firmly \
  --debug-mode 5 \
  --debug-path eval/tabero/eval_result/deco_wm_pro/full_record \
  --no-visualize

python eval/tabero/run_task_evaluations.py \
  --policy-model deco_wm_pro \
  --checkpoint /home/yu/yu_workspace/Omega-Touch/logs/tabero_DECO_WM_PRO_dino_80m/tabero_DECO_WM_PRO_dino_80m_epoch_200_loss_0.008698.pth \
  --control-mode tactile \
  --num-total-experiments 1 \
  --no-compare-firm-gentle \
  --prompt-adverb gently \
  --debug-mode 5 \
  --debug-path eval/tabero/eval_result/deco_wm_pro/full_record \
  --no-visualize
```

策略力文件：

```text
eval/tabero/eval_result/deco_wm_pro/full_record/libero_object/task_<id>/<firmly|gently>/<时间>/exp_000_force.json
```

成功率汇总仍写在 `eval/tabero/eval_result/<policy_model>/success_rates_*.txt`。
