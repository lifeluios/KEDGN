"""根据采样 CSV + 训练 log 生成 Cursor Canvas 仪表盘。

用法:
  python tools/build_dashboard.py \\
      --csv /tmp/p12_gru_metrics.csv \\
      --log /tmp/p12_gru_train.log \\
      --out ~/.cursor/projects/<workspace>/canvases/mmx-training-monitor.canvas.tsx
"""

import argparse
import json
import os
import re
import statistics as st
import sys
import time
from datetime import datetime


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
    """解析训练 log，返回每个 epoch 的训练耗时和 val 指标。"""
    epochs = {}
    if not os.path.exists(path):
        return [], None, None

    last_ts_per_epoch = {}
    first_ts_per_epoch = {}
    last_loss_per_epoch = {}

    overall_start = None
    overall_end = None

    with open(path, 'r', errors='ignore') as f:
        for line in f:
            m = EPOCH_DONE.search(line)
            if m:
                ts = datetime.strptime(m.group(1), TS_FMT)
                ep = int(m.group(2))
                loss = float(m.group(6))
                if overall_start is None:
                    overall_start = ts
                overall_end = ts
                first_ts_per_epoch.setdefault(ep, ts)
                last_ts_per_epoch[ep] = ts
                last_loss_per_epoch[ep] = loss

            v = VAL_LINE.search(line)
            if v:
                ts = datetime.strptime(v.group(1), TS_FMT)
                ep = int(v.group(2))
                overall_end = ts
                d = epochs.setdefault(ep, {})
                d.update({
                    'val_precision': float(v.group(3)),
                    'val_recall': float(v.group(4)),
                    'val_f1': float(v.group(5)),
                    'val_auroc': float(v.group(6)),
                    'val_auprc': float(v.group(7)),
                })

    rows = []
    prev_end = overall_start
    for ep in sorted(set(list(first_ts_per_epoch) + list(epochs))):
        end_ts = epochs.get(ep, {}).get('val_ts')
        train_end = last_ts_per_epoch.get(ep)
        if train_end is None:
            continue
        start_ts = first_ts_per_epoch.get(ep, prev_end or train_end)
        train_seconds = (train_end - start_ts).total_seconds()
        if train_seconds < 0:
            train_seconds = 0.0
        row = {
            'epoch': ep,
            'train_time_s': round(train_seconds, 1),
            'loss': last_loss_per_epoch.get(ep),
        }
        row.update(epochs.get(ep, {}))
        rows.append(row)
        prev_end = train_end
    total = (overall_end - overall_start).total_seconds() if overall_start and overall_end else 0
    return rows, round(total, 1), overall_start


def parse_csv(path):
    """采样 CSV → 序列。"""
    if not os.path.exists(path):
        return []
    samples = []
    with open(path, 'r') as f:
        header = f.readline()
        for line in f:
            parts = line.strip().split(',')
            if len(parts) < 5:
                continue
            try:
                samples.append({
                    'ts': float(parts[0]),
                    'proc_cpu': float(parts[1]),
                    'proc_rss_mb': float(parts[2]),
                    'sys_cpu': float(parts[3]),
                    'sys_mem_pct': float(parts[4]),
                })
            except ValueError:
                continue
    return samples


def downsample(samples, max_points=120):
    if len(samples) <= max_points:
        return samples
    step = max(1, len(samples) // max_points)
    return samples[::step]


def safe_stats(values):
    values = [v for v in values if v is not None]
    if not values:
        return {'avg': 0, 'max': 0, 'min': 0}
    return {
        'avg': round(st.mean(values), 1),
        'max': round(max(values), 1),
        'min': round(min(values), 1),
    }


def build_canvas(rows, total_seconds, samples, log_path, csv_path):
    cpu_stats = safe_stats([s['proc_cpu'] for s in samples])
    rss_stats = safe_stats([s['proc_rss_mb'] for s in samples])
    sys_cpu_stats = safe_stats([s['sys_cpu'] for s in samples])
    sys_mem_stats = safe_stats([s['sys_mem_pct'] for s in samples])

    epoch_times = [r['train_time_s'] for r in rows if r.get('train_time_s')]
    et_stats = safe_stats(epoch_times)

    sampled = downsample(samples, 120)
    if sampled:
        t0 = sampled[0]['ts']
        sample_payload = [
            {
                't': round(s['ts'] - t0, 1),
                'cpu': s['proc_cpu'],
                'rss': round(s['proc_rss_mb'], 1),
                'sysCpu': s['sys_cpu'],
                'sysMem': s['sys_mem_pct'],
            }
            for s in sampled
        ]
    else:
        sample_payload = []

    epoch_payload = [
        {
            'epoch': r['epoch'],
            'time': r.get('train_time_s', 0),
            'loss': r.get('loss'),
            'f1': r.get('val_f1'),
            'auroc': r.get('val_auroc'),
            'auprc': r.get('val_auprc'),
        }
        for r in rows
    ]

    best_f1 = max((r.get('val_f1') or 0 for r in rows), default=0)
    best_auroc = max((r.get('val_auroc') or 0 for r in rows), default=0)
    best_auprc = max((r.get('val_auprc') or 0 for r in rows), default=0)
    last_loss = next((r.get('loss') for r in reversed(rows) if r.get('loss') is not None), None)

    total_minutes = total_seconds / 60 if total_seconds else 0

    summary = {
        'epochsDone': len(rows),
        'totalSec': total_seconds or 0,
        'totalMin': round(total_minutes, 2),
        'avgEpochSec': et_stats['avg'],
        'maxEpochSec': et_stats['max'],
        'bestF1': round(best_f1, 4),
        'bestAuroc': round(best_auroc, 4),
        'bestAuprc': round(best_auprc, 4),
        'lastLoss': round(last_loss, 4) if last_loss is not None else None,
        'procCpuAvg': cpu_stats['avg'],
        'procCpuMax': cpu_stats['max'],
        'rssAvgMb': rss_stats['avg'],
        'rssMaxMb': rss_stats['max'],
        'sysCpuAvg': sys_cpu_stats['avg'],
        'sysMemAvg': sys_mem_stats['avg'],
        'sampleCount': len(samples),
        'updatedAt': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'logPath': log_path,
        'csvPath': csv_path,
    }

    return SUMMARY_TEMPLATE.format(
        summary_json=json.dumps(summary, ensure_ascii=False),
        epoch_json=json.dumps(epoch_payload, ensure_ascii=False),
        sample_json=json.dumps(sample_payload, ensure_ascii=False),
    )


SUMMARY_TEMPLATE = r"""import {{
  Card,
  CardBody,
  CardHeader,
  Divider,
  Grid,
  H1,
  H2,
  Stack,
  Stat,
  Table,
  Text,
  useHostTheme,
}} from 'cursor/canvas';

const SUMMARY = {summary_json} as const;
const EPOCHS = {epoch_json} as const;
const SAMPLES = {sample_json} as const;

type Epoch = (typeof EPOCHS)[number];
type Sample = (typeof SAMPLES)[number];

function formatNumber(value: number | null | undefined, digits = 2) {{
  if (value === null || value === undefined || Number.isNaN(value)) return '-';
  return value.toFixed(digits);
}}

function MiniLine({{
  data,
  height = 80,
  color,
  axis,
  yMax,
}}: {{
  data: number[];
  height?: number;
  color: string;
  axis: string;
  yMax?: number;
}}) {{
  if (data.length === 0) {{
    return <Text tone="secondary">no data</Text>;
  }}
  const maxV = yMax ?? Math.max(...data, 0.0001);
  const minV = Math.min(...data, 0);
  const range = maxV - minV || 1;
  const stepX = data.length > 1 ? 100 / (data.length - 1) : 0;
  const points = data
    .map((v, i) => `${{(i * stepX).toFixed(2)}},${{(100 - ((v - minV) / range) * 100).toFixed(2)}}`)
    .join(' ');
  return (
    <svg viewBox="0 0 100 100" preserveAspectRatio="none" style={{{{ width: '100%', height, display: 'block' }}}}>
      <line x1="0" y1="100" x2="100" y2="100" stroke={{axis}} strokeWidth="0.5" />
      <polyline fill="none" stroke={{color}} strokeWidth="1.4" points={{points}} />
    </svg>
  );
}}

function Bars({{
  data,
  height = 110,
  color,
  axis,
}}: {{
  data: {{ label: string | number; value: number }}[];
  height?: number;
  color: string;
  axis: string;
}}) {{
  if (data.length === 0) return <Text tone="secondary">no data</Text>;
  const maxV = Math.max(...data.map((d) => d.value), 0.0001);
  const barW = 100 / data.length;
  return (
    <svg viewBox="0 0 100 100" preserveAspectRatio="none" style={{{{ width: '100%', height, display: 'block' }}}}>
      <line x1="0" y1="100" x2="100" y2="100" stroke={{axis}} strokeWidth="0.5" />
      {{data.map((d, i) => {{
        const h = (d.value / maxV) * 95;
        const x = i * barW + barW * 0.15;
        const w = barW * 0.7;
        return <rect key={{i}} x={{x}} y={{100 - h}} width={{w}} height={{h}} fill={{color}} />;
      }})}}
    </svg>
  );
}}

export default function MmxTrainingMonitor() {{
  const theme = useHostTheme();
  const accent = theme.accent ?? '#3b82f6';
  const success = theme.success ?? '#22c55e';
  const warning = theme.warning ?? '#f59e0b';
  const danger = theme.danger ?? '#ef4444';
  const axis = theme.borderSubtle ?? theme.border ?? '#444';

  const epochs = EPOCHS as Epoch[];
  const samples = SAMPLES as Sample[];

  return (
    <Stack gap={{20}}>
      <Stack gap={{4}}>
        <H1>MMX 训练监控 (P12 / GRU)</H1>
        <Text tone="secondary" size="small">
          采样 {{SUMMARY.sampleCount}} 次 · 设备 MPS · 更新于 {{SUMMARY.updatedAt}}
        </Text>
      </Stack>

      <Grid columns={{4}} gap={{12}}>
        <Stat
          value={{`${{SUMMARY.epochsDone}}`}}
          label="已完成 epoch"
          tone={{SUMMARY.epochsDone >= 50 ? 'success' : undefined}}
        />
        <Stat
          value={{SUMMARY.totalMin > 0 ? `${{SUMMARY.totalMin.toFixed(2)}} 分` : '-'}}
          label="累计训练时长"
        />
        <Stat
          value={{SUMMARY.avgEpochSec > 0 ? `${{SUMMARY.avgEpochSec.toFixed(1)}} s` : '-'}}
          label="平均每 epoch"
        />
        <Stat
          value={{SUMMARY.maxEpochSec > 0 ? `${{SUMMARY.maxEpochSec.toFixed(1)}} s` : '-'}}
          label="最慢 epoch"
        />
      </Grid>

      <Grid columns={{4}} gap={{12}}>
        <Stat value={{`${{SUMMARY.procCpuAvg.toFixed(0)}}%`}} label="进程 CPU 均值" tone="info" />
        <Stat value={{`${{SUMMARY.procCpuMax.toFixed(0)}}%`}} label="进程 CPU 峰值" />
        <Stat
          value={{`${{(SUMMARY.rssAvgMb / 1024).toFixed(2)}} GB`}}
          label="进程内存均值 (含 GPU)"
        />
        <Stat
          value={{`${{(SUMMARY.rssMaxMb / 1024).toFixed(2)}} GB`}}
          label="进程内存峰值"
        />
      </Grid>

      <Divider />

      <H2>资源占用时间序列</H2>
      <Grid columns={{2}} gap={{16}}>
        <Card>
          <CardHeader>训练进程 CPU%</CardHeader>
          <CardBody>
            <MiniLine
              data={{samples.map((s) => s.cpu)}}
              color={{accent}}
              axis={{axis}}
              height={{120}}
            />
            <Text tone="secondary" size="small">
              均值 {{SUMMARY.procCpuAvg}}% · 峰值 {{SUMMARY.procCpuMax}}%
            </Text>
          </CardBody>
        </Card>
        <Card>
          <CardHeader>训练进程内存 (MB, Apple 统一内存)</CardHeader>
          <CardBody>
            <MiniLine
              data={{samples.map((s) => s.rss)}}
              color={{success}}
              axis={{axis}}
              height={{120}}
            />
            <Text tone="secondary" size="small">
              均值 {{(SUMMARY.rssAvgMb).toFixed(0)}} MB · 峰值 {{(SUMMARY.rssMaxMb).toFixed(0)}} MB
            </Text>
          </CardBody>
        </Card>
        <Card>
          <CardHeader>系统总 CPU%</CardHeader>
          <CardBody>
            <MiniLine
              data={{samples.map((s) => s.sysCpu)}}
              color={{warning}}
              axis={{axis}}
              height={{120}}
              yMax={{100}}
            />
            <Text tone="secondary" size="small">均值 {{SUMMARY.sysCpuAvg}}%</Text>
          </CardBody>
        </Card>
        <Card>
          <CardHeader>系统已用内存%</CardHeader>
          <CardBody>
            <MiniLine
              data={{samples.map((s) => s.sysMem)}}
              color={{danger}}
              axis={{axis}}
              height={{120}}
              yMax={{100}}
            />
            <Text tone="secondary" size="small">均值 {{SUMMARY.sysMemAvg}}%</Text>
          </CardBody>
        </Card>
      </Grid>

      <Divider />

      <H2>每个 Epoch 用时 (秒)</H2>
      <Bars
        data={{epochs.map((e) => ({{ label: e.epoch, value: e.time }}))}}
        color={{accent}}
        axis={{axis}}
        height={{140}}
      />

      <H2>验证集指标</H2>
      <Grid columns={{3}} gap={{12}}>
        <Stat value={{formatNumber(SUMMARY.bestF1, 4)}} label="best macro F1" tone="success" />
        <Stat value={{formatNumber(SUMMARY.bestAuroc, 4)}} label="best AUROC" />
        <Stat value={{formatNumber(SUMMARY.bestAuprc, 4)}} label="best AUPRC" />
      </Grid>

      <H2>Epoch 明细</H2>
      <Table
        headers={{["Epoch", "用时(s)", "train loss", "val F1", "val AUROC", "val AUPRC"]}}
        rows={{epochs.map((e) => [
          String(e.epoch),
          formatNumber(e.time, 1),
          formatNumber(e.loss, 4),
          formatNumber(e.f1, 4),
          formatNumber(e.auroc, 4),
          formatNumber(e.auprc, 4),
        ])}}
      />

      <Divider />

      <Stack gap={{4}}>
        <Text tone="secondary" size="small">log: {{SUMMARY.logPath}}</Text>
        <Text tone="secondary" size="small">metrics csv: {{SUMMARY.csvPath}}</Text>
        <Text tone="secondary" size="small">
          重新生成: <code>python tools/build_dashboard.py --csv {{SUMMARY.csvPath}} --log {{SUMMARY.logPath}} --out &lt;canvas-path&gt;</code>
        </Text>
      </Stack>
    </Stack>
  );
}}
"""


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument('--csv', required=True)
    ap.add_argument('--log', required=True)
    ap.add_argument('--out', required=True)
    return ap.parse_args()


def main():
    args = parse_args()
    rows, total_seconds, _ = parse_log(args.log)
    samples = parse_csv(args.csv)
    code = build_canvas(rows, total_seconds, samples, args.log, args.csv)
    out_path = os.path.expanduser(args.out)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, 'w') as f:
        f.write(code)
    print(f'[dashboard] wrote {out_path} '
          f'(epochs={len(rows)}, samples={len(samples)})')


if __name__ == '__main__':
    main()
