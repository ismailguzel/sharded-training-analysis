"""pynvml tabanlı arka plan telemetri örnekleyicisi (DCGM kullanılmaz).

Her düğümde yalnızca local_rank==0 süreci başlatır; düğümdeki TÜM GPU'ları örnekler.
Çıktı: CSV (timestamp, gpu, util%, mem_used_MB, power_W, nvlink_tx_KBps, nvlink_rx_KBps).
NVLink sayaçları sürücü sürümüne göre erişilemeyebilir; o durumda -1 yazılır (analizde maskelenir).
"""
import csv
import threading
import time


class NvmlSampler:
    def __init__(self, out_path: str, interval_ms: int = 100):
        self.out_path = out_path
        self.interval = interval_ms / 1000.0
        self._stop = threading.Event()
        self._thread = None

    def start(self):
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)

    def _run(self):
        import pynvml as nv
        nv.nvmlInit()
        n = nv.nvmlDeviceGetCount()
        handles = [nv.nvmlDeviceGetHandleByIndex(i) for i in range(n)]

        def nvlink_kbps(h, counter):
            # NVML field API: sürüm desteklemiyorsa -1 döner.
            try:
                fid = (nv.NVML_FI_DEV_NVLINK_THROUGHPUT_DATA_TX
                       if counter == "tx" else nv.NVML_FI_DEV_NVLINK_THROUGHPUT_DATA_RX)
                v = nv.nvmlDeviceGetFieldValues(h, [fid])[0]
                return v.value.ullVal if v.nvmlReturn == nv.NVML_SUCCESS else -1
            except Exception:
                return -1

        with open(self.out_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["ts", "gpu", "util_pct", "mem_used_mb", "power_w",
                        "nvlink_tx_kbps", "nvlink_rx_kbps"])
            while not self._stop.is_set():
                ts = time.time()
                for i, h in enumerate(handles):
                    util = nv.nvmlDeviceGetUtilizationRates(h).gpu
                    mem = nv.nvmlDeviceGetMemoryInfo(h).used // (1024 * 1024)
                    try:
                        power = nv.nvmlDeviceGetPowerUsage(h) / 1000.0
                    except Exception:
                        power = -1
                    w.writerow([f"{ts:.3f}", i, util, mem, f"{power:.1f}",
                                nvlink_kbps(h, "tx"), nvlink_kbps(h, "rx")])
                f.flush()
                time.sleep(self.interval)
        nv.nvmlShutdown()
