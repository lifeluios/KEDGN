"""轻量训练监控采样器。

每 INTERVAL 秒记录一次:
  - 训练进程 CPU% / RSS 内存
  - 系统总 CPU% / 已用内存%
追加写入 CSV，行格式:
  ts,proc_cpu,proc_rss_mb,sys_cpu,sys_mem_pct

用法:
  python tools/monitor.py --pid <PID> --out /tmp/p12_gru_metrics.csv
"""

import argparse
import csv
import os
import sys
import time

import psutil


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pid', type=int, required=True)
    ap.add_argument('--out', type=str, required=True)
    ap.add_argument('--interval', type=float, default=2.0)
    return ap.parse_args()


def main():
    args = parse_args()

    if not psutil.pid_exists(args.pid):
        print(f'[monitor] pid {args.pid} not found', file=sys.stderr)
        sys.exit(1)

    proc = psutil.Process(args.pid)
    proc.cpu_percent(None)
    psutil.cpu_percent(None)

    def gather():
        """汇总主进程 + 子进程的 CPU 和 RSS。"""
        cpu_total = proc.cpu_percent(None)
        rss_total = proc.memory_info().rss
        try:
            for child in proc.children(recursive=True):
                try:
                    cpu_total += child.cpu_percent(None)
                    rss_total += child.memory_info().rss
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    continue
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
        return cpu_total, rss_total / (1024 * 1024)

    new_file = not os.path.exists(args.out)
    with open(args.out, 'a', newline='') as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(['ts', 'proc_cpu', 'proc_rss_mb',
                             'sys_cpu', 'sys_mem_pct'])
            f.flush()

        while True:
            if not psutil.pid_exists(args.pid):
                print(f'[monitor] pid {args.pid} exited, stopping')
                break
            try:
                pcpu, rss = gather()
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                break
            scpu = psutil.cpu_percent(None)
            smem = psutil.virtual_memory().percent
            writer.writerow([f'{time.time():.2f}', f'{pcpu:.1f}',
                             f'{rss:.1f}', f'{scpu:.1f}', f'{smem:.1f}'])
            f.flush()
            time.sleep(args.interval)


if __name__ == '__main__':
    main()
