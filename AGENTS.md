# Workspace Operational Rules (`mini_rl`)

## 远程实验启动与监控规范
- **固定使用 A100 显卡**：在 Colab 上启动正式对比实验时，固定申请 `--gpu A100`，不得私自降级为 L4 / T4。
- **启动即验活**：启动任何后台训练任务时，必须同步确认 `LAUNCHED pid=...` 返回成功；不得因前置上传或 WebSocket 瞬断而遗漏启动命令。
- **每隔 2 分钟巡检一次**：实验运行期间必须使用 `schedule` 按 **每 2 分钟（`*/2 * * * *`）** 巡检一次状态（确认进程存活、有无报错/OOM、步数是否在推进，并同步更新 `experiment_results_report.html`），杜绝隔很久才发现实验未启动或中途挂掉的情况。
- **Colab CLI 超时保护**：调用 `colab exec` / `colab download` / `colab new` 时统一加硬超时（如 `perl -e 'alarm shift; exec @ARGV' 35 ...`），防止 WebSocket 断开导致命令永久卡死。
