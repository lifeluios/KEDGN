#!/bin/bash
# 一键启动: 训练 + 资源采样 + HTML 仪表盘自动刷新
#
# 用法:
#   bash tools/run_with_monitor.sh config/baseline/p12_gru.py
#
# 启动后:
#   - 训练 log:    /tmp/p12_gru_train.log
#   - 资源 CSV:    /tmp/p12_gru_metrics.csv
#   - HTML 仪表盘: ./monitor.html  (浏览器每 5s 自动刷新)
#
# 停止: 按 Ctrl+C 会自动清理所有子进程

set -e

CONFIG=${1:-config/baseline/p12_gru.py}
PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$PROJECT_DIR"

LOG=/tmp/p12_gru_train.log
CSV=/tmp/p12_gru_metrics.csv
HTML="$PROJECT_DIR/monitor.html"
REFRESH_INTERVAL=5  # 浏览器和 HTML 重写的间隔(秒)

# 激活 conda 环境
source /Users/fe/opt/anaconda3/etc/profile.d/conda.sh
conda activate openmmlab
export PYTHONPATH="$PROJECT_DIR"

echo "[run] cleaning old artifacts..."
rm -f "$LOG" "$CSV"

echo "[run] starting training -> $LOG"
python -u tools/train.py "$CONFIG" > "$LOG" 2>&1 &
TRAIN_PID=$!
echo "[run] train pid = $TRAIN_PID"

# 等训练真正起来再启监控（避免 PID 还没建立子进程）
sleep 3

echo "[run] starting resource sampler -> $CSV"
python -u tools/monitor.py --pid $TRAIN_PID --out "$CSV" --interval 2 \
  > /tmp/p12_gru_monitor.log 2>&1 &
MON_PID=$!
echo "[run] monitor pid = $MON_PID"

echo "[run] starting html refresher -> $HTML (every ${REFRESH_INTERVAL}s)"
(
  while kill -0 $TRAIN_PID 2>/dev/null; do
    python tools/build_html_dashboard.py \
      --csv "$CSV" --log "$LOG" --out "$HTML" \
      --refresh $REFRESH_INTERVAL > /dev/null 2>&1 || true
    sleep $REFRESH_INTERVAL
  done
  # 训练结束后再生成最后一版（去掉 meta refresh）
  python tools/build_html_dashboard.py \
    --csv "$CSV" --log "$LOG" --out "$HTML" > /dev/null 2>&1 || true
  echo "[run] training done, final dashboard built."
) &
HTML_PID=$!
echo "[run] html refresher pid = $HTML_PID"

# 给浏览器自动打开
sleep 6
open "$HTML" 2>/dev/null || true

# Ctrl+C 时一起清理
cleanup() {
  echo
  echo "[run] cleaning up..."
  kill $HTML_PID 2>/dev/null || true
  kill $MON_PID 2>/dev/null || true
  kill $TRAIN_PID 2>/dev/null || true
  wait 2>/dev/null || true
  echo "[run] all stopped."
}
trap cleanup INT TERM

echo "[run] training... follow log with: tail -f $LOG"
echo "[run] press Ctrl+C to stop everything."

wait $TRAIN_PID
TRAIN_EXIT=$?
echo "[run] training exited with code $TRAIN_EXIT"

# 训练自然结束时也清理
kill $MON_PID 2>/dev/null || true
wait $HTML_PID 2>/dev/null || true

exit $TRAIN_EXIT
