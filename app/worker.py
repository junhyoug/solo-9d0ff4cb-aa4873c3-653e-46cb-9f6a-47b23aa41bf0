"""本地模拟执行器：每个执行器一个常驻线程。

执行器循环：
  向协调器领任务 -> 按当前速度睡眠（模拟处理耗时，可被调速/唤醒打断）
  -> 用 Pillow 实际切出 PNG -> 回交协调器验收。

换图语义：
  - 领任务时协调器返回冻结了任务上下文的 TaskTicket，其中包含本次任务的
    原图路径与产物路径。执行器只使用票据中的路径，绝不在切割时读取
    “协调器当前任务”，因此换图后旧任务在切的瓦片只会写进旧任务目录。
  - 回交时携带 job_id，协调器按任务 + 代次验收：旧任务的迟到结果会被忽略，
    不会覆盖新网格的瓦片，也不会污染新任务的进度。
  - 被拒收后只删除自己本任务的暂存产物，不会误删另一任务已交付的文件。

掉线语义：
  - 被标记 OFFLINE 后不再领取新任务，心跳停止（协调器看门狗也会判其离线）；
  - 若掉线瞬间手中有正在切割的瓦片，仍会把它切完并尝试交付，
    由协调器按"任务代次"拒收，从而真实演示迟到结果拒收。
"""

from __future__ import annotations

import os
import threading

from .coordinator import Coordinator, TaskTicket
from .tiler import cut_tile


class SimulatedWorker(threading.Thread):
    def __init__(self, worker_id: str, coordinator: Coordinator):
        super().__init__(name=f"worker-{worker_id}", daemon=True)
        self.worker_id = worker_id
        self.coord = coordinator

    def _interruptible_sleep(self) -> bool:
        """按当前速度睡眠；返回 False 表示线程应退出。

        以 50ms 为粒度轮询，调速 / 唤醒 / 停止均可快速生效，
        睡眠开始后调整速度只影响后续瓦片，避免单瓦片被重复计时。
        """
        w = self.coord.workers[self.worker_id]
        remaining = float(w.delay_seconds)
        while remaining > 0:
            step = min(0.05, remaining)
            if w.stop_event.wait(timeout=step):
                return False
            remaining -= step
        return True

    def run(self) -> None:
        coord = self.coord
        worker_id = self.worker_id
        idle_reported = False

        while True:
            w = coord.workers[worker_id]
            if w.stop_event.is_set():
                return

            task = coord.next_task(worker_id)
            if task is None:
                # 无活可做：等待唤醒（新任务 / 被偷后重新分配 / 恢复在线）
                if not idle_reported:
                    with coord._lock:
                        coord._log(f"{w.name} 空闲，等待任务")
                    idle_reported = True
                if w.wake_event.wait(timeout=0.25):
                    w.wake_event.clear()
                if w.stop_event.is_set():
                    return
                continue
            idle_reported = False

            ticket = task if isinstance(task, TaskTicket) else TaskTicket(
                job_id="", tile_id=task[0], generation=task[1],
                spec=task[2], image_path="", output_path="",
            )
            tile_id = ticket.tile_id
            generation = ticket.generation

            with coord._lock:
                current = coord.workers[worker_id]
                offline_now = current.state == "OFFLINE"

            if offline_now:
                # 离线瞬间领出的任务不应发生（掉线时队列已回收），
                # 兜底：直接停手，由重派流程接管。
                continue

            # 心跳 + 模拟处理耗时
            coord.heartbeat(worker_id)
            if not self._interruptible_sleep():
                return

            # 产物先写进本任务目录下的唯一暂存文件，验收通过后再原子落盘。
            # 这样“切割过程中换图”不会直接覆盖新任务同名的成品文件。
            final_path = ticket.output_path
            temp_path = os.path.join(
                os.path.dirname(final_path),
                f".{tile_id}.{generation}.{worker_id}.{id(ticket):x}.part.png",
            )
            try:
                cut_tile(ticket.image_path, ticket.spec, temp_path)
            except Exception as exc:  # pragma: no cover - 防御路径
                self._safe_remove(temp_path)
                coord.task_failed(
                    worker_id, tile_id, generation, str(exc), job_id=ticket.job_id
                )
                continue

            accepted, _reason = coord.deliver(
                worker_id, tile_id, generation, temp_path,
                job_id=ticket.job_id,
            )
            if not accepted:
                # 拒收说明瓦片已重派 / 已属其他任务：删除本机这份暂存产物。
                # 只删自己的 .part 文件，绝不动最终成品或另一任务的产物。
                self._safe_remove(temp_path)
                with coord._lock:
                    if coord.workers[worker_id].state == "OFFLINE":
                        current = coord.workers[worker_id]
                        if (
                            current.in_flight == tile_id
                            and current.in_flight_generation == generation
                            and current.in_flight_job_id == ticket.job_id
                        ):
                            current.in_flight = None
                            current.in_flight_generation = None
                            current.in_flight_job_id = None

    @staticmethod
    def _safe_remove(path: str) -> None:
        try:
            if path and os.path.exists(path):
                os.remove(path)
        except OSError:
            pass
