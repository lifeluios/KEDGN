"""根据训练 log + 资源采样 CSV 生成单文件 HTML 仪表盘。

特点:
  - 完全离线 (内嵌数据 + 原生 SVG 绘图，不依赖任何 CDN)
  - 支持 meta-refresh 自动刷新 (训练进行中)
  - 一个 HTML 文件，浏览器或 PyCharm 都能打开

用法:
  python tools/build_html_dashboard.py \
      --csv /tmp/p12_gru_metrics.csv \
      --log /tmp/p12_gru_train.log \
      --out monitor.html [--refresh 5]
"""

import argparse
import json
import os
import re
import statistics as st
from datetime import datetime
from html import escape

EPOCH_DONE = re.compile(
    r'(\d{2}/\d{2} \d{2}:\d{2}:\d{2}).*Epoch\(train\)\s+\[(\d+)\]\[(\d+)/(\d+)\]'
    r'.*time:\s*([\d.]+).*loss:\s*([\d.]+)')
VAL_LINE = re.compile(
    r'(\d{2}/\d{2} \d{2}:\d{2}:\d{2}).*Epoch\(val\)\s+\[(\d+)\].*'
    r'multi_cls/precision:\s*([\d.]+)\s+multi_cls/recall:\s*([\d.]+)\s+'
    r'multi_cls/f1-score:\s*([\d.]+)\s+multi_cls/auroc:\s*([\d.]+)\s+'
    r'multi_cls/auprc:\s*([\d.]+)')
TS_FMT = '%m/%d %H:%M:%S'


def parse_log(path):
    if not os.path.exists(path):
        return [], 0
    first_ts, last_ts, last_loss = {}, {}, {}
    epochs_val = {}
    overall_start = overall_end = None
    with open(path, errors='ignore') as f:
        for line in f:
            m = EPOCH_DONE.search(line)
            if m:
                ts = datetime.strptime(m.group(1), TS_FMT)
                ep = int(m.group(2))
                if overall_start is None:
                    overall_start = ts
                overall_end = ts
                first_ts.setdefault(ep, ts)
                last_ts[ep] = ts
                last_loss[ep] = float(m.group(6))
            v = VAL_LINE.search(line)
            if v:
                ts = datetime.strptime(v.group(1), TS_FMT)
                ep = int(v.group(2))
                overall_end = ts
                epochs_val[ep] = {
                    'precision': float(v.group(3)),
                    'recall': float(v.group(4)),
                    'f1': float(v.group(5)),
                    'auroc': float(v.group(6)),
                    'auprc': float(v.group(7)),
                }
    rows = []
    prev_end = overall_start
    for ep in sorted(set(list(first_ts) + list(epochs_val))):
        end = last_ts.get(ep)
        if end is None:
            continue
        start = first_ts.get(ep, prev_end or end)
        train_s = max(0.0, (end - start).total_seconds())
        rows.append({
            'epoch': ep,
            'time': round(train_s, 1),
            'loss': last_loss.get(ep),
            **{f'val_{k}': v for k, v in epochs_val.get(ep, {}).items()}
        })
        prev_end = end
    total = (overall_end - overall_start).total_seconds() if overall_start and overall_end else 0
    return rows, round(total, 1)


def parse_csv(path):
    if not os.path.exists(path):
        return []
    out = []
    with open(path) as f:
        f.readline()
        for line in f:
            parts = line.strip().split(',')
            if len(parts) < 5:
                continue
            try:
                out.append({
                    'ts': float(parts[0]),
                    'proc_cpu': float(parts[1]),
                    'proc_rss_mb': float(parts[2]),
                    'sys_cpu': float(parts[3]),
                    'sys_mem_pct': float(parts[4]),
                })
            except ValueError:
                continue
    return out


def stats(values):
    values = [v for v in values if v is not None]
    if not values:
        return {'avg': 0, 'max': 0, 'min': 0}
    return {
        'avg': round(st.mean(values), 1),
        'max': round(max(values), 1),
        'min': round(min(values), 1),
    }


def build_html(rows, total_seconds, samples, log_path, csv_path, refresh):
    cpu = stats([s['proc_cpu'] for s in samples])
    rss = stats([s['proc_rss_mb'] for s in samples])
    syscpu = stats([s['sys_cpu'] for s in samples])
    sysmem = stats([s['sys_mem_pct'] for s in samples])
    et = stats([r['time'] for r in rows if r.get('time')])

    best_f1 = max((r.get('val_f1') or 0 for r in rows), default=0)
    best_auroc = max((r.get('val_auroc') or 0 for r in rows), default=0)
    best_auprc = max((r.get('val_auprc') or 0 for r in rows), default=0)
    best_f1_ep = max(rows, key=lambda r: r.get('val_f1') or -1, default={'epoch': '-'}).get('epoch', '-') if rows else '-'

    if samples:
        t0 = samples[0]['ts']
        ts_series = [round(s['ts'] - t0, 1) for s in samples]
    else:
        ts_series = []

    payload = {
        'epochs': rows,
        'samples_t': ts_series,
        'samples_cpu': [s['proc_cpu'] for s in samples],
        'samples_rss': [s['proc_rss_mb'] for s in samples],
        'samples_sys_cpu': [s['sys_cpu'] for s in samples],
        'samples_sys_mem': [s['sys_mem_pct'] for s in samples],
    }

    refresh_meta = (
        f'<meta http-equiv="refresh" content="{refresh}">' if refresh > 0 else ''
    )

    return f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
{refresh_meta}
<title>MMX 训练监控 - P12 GRU</title>
<style>
  :root {{
    --bg: #0f172a; --panel: #1e293b; --text: #e2e8f0; --muted: #94a3b8;
    --accent: #60a5fa; --good: #4ade80; --warn: #fbbf24; --bad: #f87171;
    --border: #334155;
  }}
  body {{
    margin: 0; padding: 24px; font-family: -apple-system, BlinkMacSystemFont, "PingFang SC", sans-serif;
    background: var(--bg); color: var(--text); line-height: 1.5;
  }}
  h1, h2 {{ margin: 0 0 12px; }}
  h1 {{ font-size: 22px; }}
  h2 {{ font-size: 15px; color: var(--muted); font-weight: 500; text-transform: uppercase; letter-spacing: 0.05em; }}
  .head {{ display: flex; justify-content: space-between; align-items: baseline; margin-bottom: 24px; }}
  .stamp {{ color: var(--muted); font-size: 13px; }}
  .grid {{ display: grid; gap: 16px; }}
  .grid-4 {{ grid-template-columns: repeat(4, 1fr); }}
  .grid-2 {{ grid-template-columns: repeat(2, 1fr); }}
  .stat {{
    background: var(--panel); padding: 16px; border-radius: 10px;
    border: 1px solid var(--border);
  }}
  .stat .v {{ font-size: 26px; font-weight: 600; }}
  .stat .l {{ color: var(--muted); font-size: 12px; margin-top: 4px; }}
  .stat.good .v {{ color: var(--good); }}
  .panel {{
    background: var(--panel); border: 1px solid var(--border);
    border-radius: 10px; padding: 16px;
  }}
  .panel .title {{ font-size: 13px; color: var(--muted); margin-bottom: 8px; text-transform: uppercase; }}
  .panel .sub {{ font-size: 12px; color: var(--muted); margin-top: 6px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th, td {{ padding: 8px 10px; text-align: right; border-bottom: 1px solid var(--border); }}
  th:first-child, td:first-child {{ text-align: left; }}
  th {{ color: var(--muted); font-weight: 500; text-transform: uppercase; font-size: 11px; }}
  tr.best td {{ background: rgba(96, 165, 250, 0.08); }}
  .section {{ margin-top: 28px; }}
  .footer {{ margin-top: 28px; color: var(--muted); font-size: 12px; }}
  code {{ background: #0b1220; padding: 2px 6px; border-radius: 4px; }}
</style>
</head>
<body>

<div class="head">
  <div>
    <h1>MMX 训练监控 · P12 / GRU</h1>
    <div class="stamp">设备 MPS (Apple Silicon) · 采样 {len(samples)} 次 · 已完成 {len(rows)} epoch</div>
  </div>
  <div class="stamp">更新于 {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}{('  ·  自动刷新 ' + str(refresh) + 's') if refresh > 0 else ''}</div>
</div>

<h2>训练总览</h2>
<div class="grid grid-4">
  <div class="stat {('good' if len(rows) >= 50 else '')}">
    <div class="v">{len(rows)}</div>
    <div class="l">已完成 epoch</div>
  </div>
  <div class="stat">
    <div class="v">{(total_seconds / 60):.2f} 分</div>
    <div class="l">累计训练时长 ({total_seconds:.0f} s)</div>
  </div>
  <div class="stat">
    <div class="v">{et['avg']:.1f} s</div>
    <div class="l">平均每 epoch (最慢 {et['max']:.1f} s)</div>
  </div>
  <div class="stat good">
    <div class="v">{best_f1:.4f}</div>
    <div class="l">best macro F1 (epoch {best_f1_ep})</div>
  </div>
</div>

<div class="section">
<h2>资源占用</h2>
<div class="grid grid-4">
  <div class="stat">
    <div class="v">{cpu['avg']:.0f}%</div>
    <div class="l">进程 CPU 均值 (峰值 {cpu['max']:.0f}%)</div>
  </div>
  <div class="stat">
    <div class="v">{(rss['avg']/1024):.2f} GB</div>
    <div class="l">进程内存均值 (峰值 {(rss['max']/1024):.2f} GB · 含 GPU 统一内存)</div>
  </div>
  <div class="stat">
    <div class="v">{syscpu['avg']:.0f}%</div>
    <div class="l">系统总 CPU 均值</div>
  </div>
  <div class="stat">
    <div class="v">{sysmem['avg']:.0f}%</div>
    <div class="l">系统已用内存均值</div>
  </div>
</div>
</div>

<div class="section">
<h2>资源时间序列</h2>
<div class="grid grid-2">
  <div class="panel">
    <div class="title">训练进程 CPU%</div>
    <svg id="chart-cpu" viewBox="0 0 600 180" style="width:100%;height:180px"></svg>
  </div>
  <div class="panel">
    <div class="title">训练进程内存 (MB) · Apple 统一内存</div>
    <svg id="chart-rss" viewBox="0 0 600 180" style="width:100%;height:180px"></svg>
  </div>
  <div class="panel">
    <div class="title">系统总 CPU%</div>
    <svg id="chart-syscpu" viewBox="0 0 600 180" style="width:100%;height:180px"></svg>
  </div>
  <div class="panel">
    <div class="title">系统已用内存%</div>
    <svg id="chart-sysmem" viewBox="0 0 600 180" style="width:100%;height:180px"></svg>
  </div>
</div>
</div>

<div class="section">
<h2>训练曲线</h2>
<div class="grid grid-2">
  <div class="panel">
    <div class="title">每 epoch 训练时间 (秒)</div>
    <svg id="chart-time" viewBox="0 0 600 180" style="width:100%;height:180px"></svg>
  </div>
  <div class="panel">
    <div class="title">训练 loss</div>
    <svg id="chart-loss" viewBox="0 0 600 180" style="width:100%;height:180px"></svg>
  </div>
  <div class="panel">
    <div class="title">val F1 / AUROC / AUPRC</div>
    <svg id="chart-metric" viewBox="0 0 600 180" style="width:100%;height:180px"></svg>
    <div class="sub">蓝=F1 · 绿=AUROC · 黄=AUPRC</div>
  </div>
  <div class="panel">
    <div class="title">最佳指标</div>
    <table>
      <tr><th>指标</th><th>最佳值</th></tr>
      <tr><td>macro F1</td><td>{best_f1:.4f}</td></tr>
      <tr><td>AUROC</td><td>{best_auroc:.4f}</td></tr>
      <tr><td>AUPRC</td><td>{best_auprc:.4f}</td></tr>
    </table>
  </div>
</div>
</div>

<div class="section">
<h2>Epoch 明细</h2>
<div class="panel">
<table>
<thead><tr>
  <th>Epoch</th><th>用时 (s)</th><th>train loss</th>
  <th>val F1</th><th>val AUROC</th><th>val AUPRC</th>
</tr></thead>
<tbody id="tbody"></tbody>
</table>
</div>
</div>

<div class="footer">
  <div>训练日志: <code>{escape(log_path)}</code></div>
  <div>资源 CSV: <code>{escape(csv_path)}</code></div>
</div>

<script>
const DATA = {json.dumps(payload, ensure_ascii=False)};
const BEST_F1 = {best_f1};

function drawLine(svgId, ys, color, yMax) {{
  const svg = document.getElementById(svgId);
  if (!svg || !ys.length) return;
  const W = 600, H = 180, P = 24;
  const innerW = W - P * 2, innerH = H - P * 2;
  const maxY = yMax !== undefined ? yMax : Math.max(...ys, 0.0001);
  const minY = Math.min(...ys, 0);
  const range = maxY - minY || 1;
  const stepX = ys.length > 1 ? innerW / (ys.length - 1) : 0;
  const pts = ys.map((v, i) =>
    `${{(P + i * stepX).toFixed(1)}},${{(P + innerH - ((v - minY) / range) * innerH).toFixed(1)}}`
  ).join(' ');
  // 网格 + 轴
  let html = '';
  for (let g = 0; g <= 4; g++) {{
    const y = P + (innerH / 4) * g;
    const val = maxY - ((maxY - minY) / 4) * g;
    html += `<line x1="${{P}}" y1="${{y}}" x2="${{W - P}}" y2="${{y}}" stroke="#334155" stroke-width="0.5"/>`;
    html += `<text x="${{P - 4}}" y="${{y + 3}}" font-size="9" fill="#94a3b8" text-anchor="end">${{val.toFixed(val >= 100 ? 0 : 1)}}</text>`;
  }}
  html += `<polyline fill="none" stroke="${{color}}" stroke-width="1.6" points="${{pts}}"/>`;
  svg.innerHTML = html;
}}

function drawBars(svgId, values, color) {{
  const svg = document.getElementById(svgId);
  if (!svg || !values.length) return;
  const W = 600, H = 180, P = 24;
  const innerW = W - P * 2, innerH = H - P * 2;
  const maxY = Math.max(...values, 0.0001);
  const barW = innerW / values.length;
  let html = '';
  for (let g = 0; g <= 4; g++) {{
    const y = P + (innerH / 4) * g;
    const val = maxY - (maxY / 4) * g;
    html += `<line x1="${{P}}" y1="${{y}}" x2="${{W - P}}" y2="${{y}}" stroke="#334155" stroke-width="0.5"/>`;
    html += `<text x="${{P - 4}}" y="${{y + 3}}" font-size="9" fill="#94a3b8" text-anchor="end">${{val.toFixed(0)}}</text>`;
  }}
  values.forEach((v, i) => {{
    const h = (v / maxY) * innerH;
    const x = P + i * barW + barW * 0.1;
    const w = barW * 0.8;
    html += `<rect x="${{x.toFixed(1)}}" y="${{(P + innerH - h).toFixed(1)}}" width="${{w.toFixed(1)}}" height="${{h.toFixed(1)}}" fill="${{color}}"/>`;
  }});
  svg.innerHTML = html;
}}

function drawMulti(svgId, series) {{
  // series: [{{ys, color}}]
  const svg = document.getElementById(svgId);
  if (!svg) return;
  const all = series.flatMap(s => s.ys).filter(v => v !== null && v !== undefined);
  if (!all.length) return;
  const W = 600, H = 180, P = 24;
  const innerW = W - P * 2, innerH = H - P * 2;
  const maxY = 1; const minY = 0;
  const len = Math.max(...series.map(s => s.ys.length));
  const stepX = len > 1 ? innerW / (len - 1) : 0;
  let html = '';
  for (let g = 0; g <= 4; g++) {{
    const y = P + (innerH / 4) * g;
    const val = 1 - 0.25 * g;
    html += `<line x1="${{P}}" y1="${{y}}" x2="${{W - P}}" y2="${{y}}" stroke="#334155" stroke-width="0.5"/>`;
    html += `<text x="${{P - 4}}" y="${{y + 3}}" font-size="9" fill="#94a3b8" text-anchor="end">${{val.toFixed(2)}}</text>`;
  }}
  series.forEach(s => {{
    const pts = s.ys.map((v, i) => v === null || v === undefined
      ? null
      : `${{(P + i * stepX).toFixed(1)}},${{(P + innerH - ((v - minY) / (maxY - minY)) * innerH).toFixed(1)}}`
    ).filter(Boolean).join(' ');
    html += `<polyline fill="none" stroke="${{s.color}}" stroke-width="1.6" points="${{pts}}"/>`;
  }});
  svg.innerHTML = html;
}}

drawLine('chart-cpu',    DATA.samples_cpu, '#60a5fa');
drawLine('chart-rss',    DATA.samples_rss, '#4ade80');
drawLine('chart-syscpu', DATA.samples_sys_cpu, '#fbbf24', 100);
drawLine('chart-sysmem', DATA.samples_sys_mem, '#f87171', 100);

drawBars('chart-time', DATA.epochs.map(e => e.time), '#60a5fa');
drawLine('chart-loss', DATA.epochs.map(e => e.loss).filter(v => v !== null && v !== undefined), '#fbbf24');
drawMulti('chart-metric', [
  {{ ys: DATA.epochs.map(e => e.val_f1 ?? null),    color: '#60a5fa' }},
  {{ ys: DATA.epochs.map(e => e.val_auroc ?? null), color: '#4ade80' }},
  {{ ys: DATA.epochs.map(e => e.val_auprc ?? null), color: '#fbbf24' }},
]);

const tbody = document.getElementById('tbody');
DATA.epochs.forEach(e => {{
  const isBest = (e.val_f1 ?? -1) >= BEST_F1 - 1e-6;
  const fmt = (v, d=4) => (v === null || v === undefined) ? '-' : Number(v).toFixed(d);
  tbody.innerHTML += `<tr class="${{isBest ? 'best' : ''}}">
    <td>${{e.epoch}}</td><td>${{e.time.toFixed(1)}}</td>
    <td>${{fmt(e.loss)}}</td><td>${{fmt(e.val_f1)}}</td>
    <td>${{fmt(e.val_auroc)}}</td><td>${{fmt(e.val_auprc)}}</td>
  </tr>`;
}});
</script>
</body>
</html>
"""


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument('--csv', required=True)
    ap.add_argument('--log', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--refresh', type=int, default=0,
                    help='auto-refresh seconds (0 = no auto refresh)')
    return ap.parse_args()


def main():
    args = parse_args()
    rows, total = parse_log(args.log)
    samples = parse_csv(args.csv)
    html = build_html(rows, total, samples, args.log, args.csv, args.refresh)
    with open(args.out, 'w') as f:
        f.write(html)
    print(f'[html] wrote {args.out} (epochs={len(rows)}, samples={len(samples)})')


if __name__ == '__main__':
    main()
