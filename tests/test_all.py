"""端到端与单元自测（不依赖网络，使用临时目录与 Pillow 生成测试图）。

运行：python -m unittest discover -s tests -v
"""

from __future__ import annotations

import io
import os
import tempfile
import time
import unittest

from PIL import Image

from app.coordinator import (
    ASSIGNED,
    DELIVERED,
    OFFLINE,
    ONLINE,
    PENDING,
    Coordinator,
)
from app.tiler import TILE_SIZE, build_grid, cut_tile
from app.worker import SimulatedWorker
from app.web import create_app


# ---------------------------------------------------------------- 辅助
def make_image(path: str, width: int, height: int, color=(120, 60, 200)) -> None:
    Image.new("RGB", (width, height), color).save(path)


def wait_until(condition, timeout=10.0, interval=0.05, label=""):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if condition():
            return True
        time.sleep(interval)
    raise AssertionError(f"等待超时: {label}")


def start_system(tempdir: str, delay: float = 0.01,
                 heartbeat_timeout: float = 1.0):
    """搭建协调器 + 两台模拟执行器线程 + 心跳看门狗。"""
    coord = Coordinator(heartbeat_timeout=heartbeat_timeout)
    coord.add_worker("worker-1", "执行器 A", delay)
    coord.add_worker("worker-2", "执行器 B", delay)
    threads = []
    for wid in coord.workers:
        t = SimulatedWorker(wid, coord)
        t.start()
        threads.append(t)
    coord.start_reaper()
    return coord, threads


def load_test_job(coord: str | Coordinator, tempdir: str,
                  width: int, height: int) -> str:
    image_path = os.path.join(tempdir, "source.png")
    make_image(image_path, width, height)
    job_dir = os.path.join(tempdir, "job")
    os.makedirs(os.path.join(job_dir, "tiles"), exist_ok=True)
    return coord.load_job(
        image_path=image_path,
        source_filename="source.png",
        job_dir=job_dir,
        width=width,
        height=height,
    )


# ---------------------------------------------------------------- 切片逻辑
class TilerTests(unittest.TestCase):
    def test_grid_full_and_edge_sizes(self):
        # 256*2+30 = 542 -> 3 列；256+40 = 296 -> 2 行
        specs = build_grid(542, 296)
        self.assertEqual(len(specs), 6)
        rows = sorted({s.row for s in specs})
        cols = sorted({s.col for s in specs})
        self.assertEqual(rows, [0, 1])
        self.assertEqual(cols, [0, 1, 2])

        by_rc = {(s.row, s.col): s for s in specs}
        # 完整瓦片
        self.assertEqual((by_rc[(0, 0)].width, by_rc[(0, 0)].height), (256, 256))
        # 右边缘瓦片实际宽 30
        self.assertEqual(by_rc[(0, 2)].width, 30)
        # 底边缘瓦片实际高 40
        self.assertEqual(by_rc[(1, 0)].height, 40)
        # 右下角
        corner = by_rc[(1, 2)]
        self.assertEqual((corner.width, corner.height), (30, 40))
        # 裁切框不越界
        for s in specs:
            self.assertLessEqual(s.right, 542)
            self.assertLessEqual(s.lower, 296)

    def test_smaller_than_tile(self):
        specs = build_grid(100, 80)
        self.assertEqual(len(specs), 1)
        self.assertEqual((specs[0].width, specs[0].height), (100, 80))

    def test_cut_tile_writes_png(self):
        with tempfile.TemporaryDirectory() as d:
            src = os.path.join(d, "src.png")
            make_image(src, 300, 200)
            specs = build_grid(300, 200)
            out = os.path.join(d, "out", specs[0].filename)
            cut_tile(src, specs[0], out)
            self.assertTrue(os.path.exists(out))
            with Image.open(out) as im:
                self.assertEqual(im.format, "PNG")
                self.assertEqual(im.size, (256, 200))

    def test_invalid_size(self):
        with self.assertRaises(ValueError):
            build_grid(0, 100)


# ------------------------------------------------------------ 初始分工
class InitialSplitTests(unittest.TestCase):
    def setUp(self):
        self.coord = Coordinator()
        self.coord.add_worker("worker-1", "A", 0.1)
        self.coord.add_worker("worker-2", "B", 0.1)

    def test_contiguous_rows_split(self):
        with tempfile.TemporaryDirectory() as d:
            load_test_job(self.coord, d, 256 * 4, 256 * 5)  # 4 列 x 5 行
        snap = self.coord.snapshot()
        owners = {(t["row"], t["col"]): t["owner"] for t in snap["tiles"]}
        # ceil(5/2)=3：行 0-2 归 A，行 3-4 归 B，均为连续整行
        for r in range(3):
            for c in range(4):
                self.assertEqual(owners[(r, c)], "worker-1")
        for r in range(3, 5):
            for c in range(4):
                self.assertEqual(owners[(r, c)], "worker-2")

    def test_single_row_split_by_columns(self):
        with tempfile.TemporaryDirectory() as d:
            load_test_job(self.coord, d, 256 * 5, 100)  # 单行 5 列
        snap = self.coord.snapshot()
        a_cols = sorted(t["col"] for t in snap["tiles"]
                        if t["owner"] == "worker-1")
        b_cols = sorted(t["col"] for t in snap["tiles"]
                        if t["owner"] == "worker-2")
        self.assertEqual(a_cols, [0, 1, 2])
        self.assertEqual(b_cols, [3, 4])


# ------------------------------------------------------------ 端到端
class EndToEndTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.mkdtemp(prefix="tile-test-")
        self.coord, self.threads = start_system(self.tempdir)

    def tearDown(self):
        self.coord.stop()

    def test_all_tiles_delivered_and_valid(self):
        load_test_job(self.coord, self.tempdir, 256 * 3 + 77,
                      256 * 2 + 13)  # 4 列 x 3 行 = 12 张
        wait_until(
            lambda: all(t.state == DELIVERED for t in self.coord.tiles.values()),
            timeout=15, label="全部交付",
        )
        snap = self.coord.snapshot()
        self.assertEqual(snap["job"]["counts"][DELIVERED], 12)
        self.assertFalse(snap["job"]["active"])

        # 每张成品都是合法 PNG，且尺寸与网格描述一致
        for t in snap["tiles"]:
            path = self.coord.tiles[t["tile_id"]].output_path
            self.assertTrue(os.path.exists(path), t["tile_id"])
            with Image.open(path) as im:
                self.assertEqual(im.format, "PNG")
                self.assertEqual(im.size, (t["width"], t["height"]))

        # 两台执行器都参与了交付
        delivered = {w.worker_id: w.delivered for w in self.coord.workers.values()}
        self.assertGreater(delivered["worker-1"], 0)
        self.assertGreater(delivered["worker-2"], 0)

    def test_work_stealing_when_one_worker_slow(self):
        # A 极慢（2s/片），B 极快；初始各拿 3 行，B 空下来后必须偷 A 的活
        self.coord.set_speed("worker-1", 2.0)
        self.coord.set_speed("worker-2", 0.005)
        load_test_job(self.coord, self.tempdir, 256 * 2, 256 * 6)  # 2x6=12
        wait_until(
            lambda: all(t.state == DELIVERED for t in self.coord.tiles.values()),
            timeout=20, label="偷取后全部交付",
        )
        b = self.coord.workers["worker-2"]
        self.assertGreater(b.stolen, 0, "快速执行器应有偷取记录")
        # 若没有偷取，B 最多交付初始的 6 张；偷取后必然超过
        self.assertGreater(b.delivered, 6)

    def test_offline_reassign_and_late_reject(self):
        # 两台都调慢，保证手动掉线时 A 手中有在切瓦片
        self.coord.set_speed("worker-1", 1.0)
        self.coord.set_speed("worker-2", 1.0)
        load_test_job(self.coord, self.tempdir, 256 * 4, 256 * 4)  # 16 张
        wait_until(
            lambda: self.coord.workers["worker-1"].in_flight is not None,
            timeout=5, label="A 开始切割",
        )
        inflight_tile = self.coord.workers["worker-1"].in_flight
        inflight_generation = self.coord.tiles[inflight_tile].generation
        queued_before = len(self.coord.workers["worker-1"].queue)
        self.coord.set_offline("worker-1", "测试掉线")

        # 队列未开工瓦片 + 在切瓦片全部回收重派，A 不再持有任何瓦片
        self.assertEqual(len(self.coord.workers["worker-1"].queue), 0)
        self.assertIsNone(self.coord.workers["worker-1"].in_flight)
        self.assertEqual(self.coord.workers["worker-1"].state, OFFLINE)
        requeued = [
            t for t in self.coord.tiles.values()
            if t.state == ASSIGNED and t.owner == "worker-2"
        ]
        self.assertGreaterEqual(len(requeued), queued_before + 1)

        # 在切瓦片已换主且代次提升
        stolen = self.coord.tiles[inflight_tile]
        self.assertEqual(stolen.owner, "worker-2")
        self.assertGreater(stolen.generation, inflight_generation)

        # A 仍把手中那张切完并迟到回交，被拒收
        wait_until(
            lambda: self.coord.workers["worker-1"].rejected > 0,
            timeout=8, label="A 的迟到结果被拒收",
        )
        self.assertGreaterEqual(stolen.rejected_count, 1)

        # B 独立完成全部瓦片
        wait_until(
            lambda: all(t.state == DELIVERED for t in self.coord.tiles.values()),
            timeout=25, label="B 完成全部瓦片",
        )
        for t in self.coord.tiles.values():
            self.assertEqual(t.delivered_by, "worker-2")

    def test_heartbeat_timeout_marks_offline(self):
        # 看门狗 0.5s 轮询、超时 1.5s；瓦片足够多保证判定窗口内任务仍在进行
        self.coord._heartbeat_timeout = 1.5
        self.coord.set_speed("worker-1", 0.8)
        self.coord.set_speed("worker-2", 0.8)
        load_test_job(self.coord, self.tempdir, 256 * 6, 256 * 6)  # 36 张
        wait_until(
            lambda: self.coord.workers["worker-1"].in_flight is not None,
            timeout=5, label="A 开始切割",
        )
        # 模拟网络中断：冻结 A 的心跳时间戳（worker 线程仍在本地跑，
        # 但断网后领活/心跳请求都无法到达协调器）
        self.coord.workers["worker-1"].last_heartbeat = time.time() - 10
        orig_heartbeat = self.coord.heartbeat
        orig_next_task = self.coord.next_task

        def fake_heartbeat(wid):
            if wid == "worker-1":
                return  # 丢弃 A 的心跳
            return orig_heartbeat(wid)

        def fake_next_task(wid):
            if wid == "worker-1":
                return None  # 断网：领活请求丢失，不刷新心跳
            return orig_next_task(wid)

        self.coord.heartbeat = fake_heartbeat
        self.coord.next_task = fake_next_task
        wait_until(
            lambda: self.coord.workers["worker-1"].state == OFFLINE,
            timeout=8, label="心跳超时判死",
        )

    def test_reconnect_worker_rejoins(self):
        self.coord.set_speed("worker-1", 0.6)
        self.coord.set_speed("worker-2", 0.6)
        load_test_job(self.coord, self.tempdir, 256 * 4, 256 * 4)
        wait_until(
            lambda: self.coord.workers["worker-1"].in_flight is not None,
            timeout=5, label="A 开始切割",
        )
        self.coord.set_offline("worker-1", "测试掉线")
        wait_until(
            lambda: self.coord.workers["worker-1"].rejected > 0,
            timeout=8, label="迟到拒收",
        )
        self.coord.set_online("worker-1")
        self.assertEqual(self.coord.workers["worker-1"].state, ONLINE)
        wait_until(
            lambda: all(t.state == DELIVERED for t in self.coord.tiles.values()),
            timeout=20, label="恢复后共同完成",
        )


# ------------------------------------------------------------ 换图隔离
def make_colored_image(path: str, width: int, height: int, color) -> None:
    Image.new("RGB", (width, height), color).save(path)


def load_named_job(coord: Coordinator, tempdir: str, name: str,
                   width: int, height: int, color) -> str:
    """在独立子目录中装入任务，模拟“上传新图”。"""
    base = os.path.join(tempdir, name)
    os.makedirs(os.path.join(base, "tiles"), exist_ok=True)
    image_path = os.path.join(base, f"source-{name}.png")
    make_colored_image(image_path, width, height, color)
    return coord.load_job(
        image_path=image_path,
        source_filename=f"source-{name}.png",
        job_dir=base,
        width=width,
        height=height,
    )


class JobSwitchTests(unittest.TestCase):
    """换图流程：校验通过立即切任务，旧任务迟到结果不得污染新网格。"""

    def test_valid_new_job_switches_immediately_and_isolates_late_result(self):
        coord = Coordinator()
        coord.add_worker("worker-1", "A", 0.1)
        coord.add_worker("worker-2", "B", 0.1)
        with tempfile.TemporaryDirectory() as d:
            old_job = load_named_job(coord, d, "old", 512, 512, (255, 0, 0))
            # 冻结一张旧任务票据，模拟执行器“正在切”旧图
            stale_ticket = coord.next_task("worker-1")
            self.assertIsNotNone(stale_ticket)
            self.assertEqual(stale_ticket.job_id, old_job)
            old_path = stale_ticket.output_path
            make_colored_image(old_path, 256, 256, (255, 0, 0))
            old_spec = stale_ticket.spec

            # 新图与旧图尺寸相同（行列号完全一致），但内容不同
            new_job = load_named_job(coord, d, "new", 512, 512, (0, 0, 255))
            self.assertNotEqual(new_job, old_job)
            self.assertEqual(coord.job_id, new_job)
            self.assertTrue(coord.job_active)
            # 新任务从 0 开始，不继承旧任务任何交付
            snap = coord.snapshot()
            self.assertEqual(snap["job"]["job_id"], new_job)
            self.assertEqual(snap["job"]["counts"][DELIVERED], 0)
            self.assertEqual(len(snap["tiles"]), 4)
            self.assertTrue(all(t["job_id"] == new_job for t in snap["tiles"]))

            # 旧任务在切瓦片迟到回交：必须被忽略，不能把新网格同位置标成已交付
            accepted, _ = coord.deliver(
                "worker-1", old_spec.tile_id, stale_ticket.generation,
                old_path, job_id=old_job,
            )
            self.assertFalse(accepted)
            self.assertEqual(coord.tiles[old_spec.tile_id].state, ASSIGNED)
            self.assertIsNone(coord.tiles[old_spec.tile_id].delivered_by)
            self.assertEqual(
                coord.snapshot()["job"]["counts"][DELIVERED], 0,
                "旧任务迟到结果不得计入新任务进度",
            )

            # 新任务照常完成，且每张产物内容来自新图
            for wid in coord.workers:
                SimulatedWorker(wid, coord).start()
            coord.start_reaper()
            try:
                wait_until(
                    lambda: all(
                        t.state == DELIVERED for t in coord.tiles.values()
                    ),
                    timeout=15, label="新任务完成",
                )
                self.assertEqual(len(coord.tiles), 4)
                for tile in coord.tiles.values():
                    self.assertEqual(tile.job_id, new_job)
                    with Image.open(tile.output_path) as im:
                        self.assertEqual(im.size,
                                         (tile.spec.width, tile.spec.height))
                        px = im.convert("RGB").getpixel((0, 0))
                        self.assertEqual(px, (0, 0, 255))
            finally:
                coord.stop()

    def test_stale_cleanup_never_deletes_new_delivered_tile(self):
        """旧执行器清理自己的 .part 暂存文件时，新任务成品必须完好。"""
        coord = Coordinator()
        coord.add_worker("worker-1", "A", 0.1)
        coord.add_worker("worker-2", "B", 0.1)
        with tempfile.TemporaryDirectory() as d:
            load_named_job(coord, d, "old", 256, 256, (255, 0, 0))
            stale_ticket = coord.next_task("worker-1")
            self.assertIsNotNone(stale_ticket)
            # 旧任务目录里的暂存文件（结构上与新任务完全不同目录）
            old_tmp = os.path.join(
                os.path.dirname(stale_ticket.output_path),
                ".stale.part.png",
            )
            make_colored_image(old_tmp, 256, 256, (255, 0, 0))

            new_job = load_named_job(coord, d, "new", 256, 256, (0, 255, 0))
            # 直接让新任务这张唯一瓦片以新图内容交付
            ticket = coord.next_task("worker-2")
            self.assertEqual(ticket.job_id, new_job)
            make_colored_image(ticket.output_path, 256, 256, (0, 255, 0))
            accepted, _ = coord.deliver(
                "worker-2", ticket.tile_id, ticket.generation,
                ticket.output_path, job_id=ticket.job_id,
            )
            self.assertTrue(accepted)
            final_path = coord.tiles[ticket.tile_id].output_path
            before = open(final_path, "rb").read()

            # 旧任务迟到交付 + 清理自己的暂存文件
            coord.deliver(
                "worker-1", stale_ticket.tile_id, stale_ticket.generation,
                stale_ticket.output_path, job_id=stale_ticket.job_id,
            )
            os.remove(old_tmp)  # 模拟 worker 删自己的 .part

            self.assertTrue(os.path.exists(final_path))
            self.assertEqual(open(final_path, "rb").read(), before)
            with Image.open(final_path) as im:
                self.assertEqual(im.size, (256, 256))
                self.assertEqual(im.convert("RGB").getpixel((0, 0)),
                                 (0, 255, 0))

    def test_failed_validation_keeps_current_job(self):
        """新图校验失败：返回 400，原任务与进度完全不变。"""
        tempdir = tempfile.mkdtemp(prefix="tile-switch-")
        app = create_app(
            data_dir=tempdir, heartbeat_timeout=5.0, worker_delay=0.01
        )
        client = app.test_client()
        coord = app.coord
        try:
            buf = io.BytesIO()
            Image.new("RGB", (542, 296), (10, 200, 90)).save(buf, format="PNG")
            buf.seek(0)
            r = client.post(
                "/api/jobs", data={"image": (buf, "first.png")},
                content_type="multipart/form-data",
            )
            self.assertEqual(r.status_code, 201)
            job_id = r.get_json()["job_id"]
            wait_until(
                lambda: client.get("/api/state").get_json()["job"]["active"]
                is False,
                timeout=10, label="首个任务完成",
            )
            before = client.get("/api/state").get_json()["job"]

            # 上传坏文件：校验失败，任务不得切换
            bad = client.post(
                "/api/jobs",
                data={"image": (io.BytesIO(b"broken"), "bad.png")},
                content_type="multipart/form-data",
            )
            self.assertEqual(bad.status_code, 400)
            after = client.get("/api/state").get_json()["job"]
            self.assertEqual(after["job_id"], job_id)
            self.assertEqual(after["counts"], before["counts"])
            self.assertEqual(after["finished_at"], before["finished_at"])
            # 原有瓦片仍可下载
            tile = client.get("/api/state").get_json()["tiles"][0]
            dl = client.get(tile["download"])
            self.assertEqual(dl.status_code, 200)
        finally:
            coord.stop()

    def test_switch_mid_job_and_download_correct_content(self):
        """新图校验通过立即切换，不等待旧任务收尾；新网格可下载正确内容。"""
        tempdir = tempfile.mkdtemp(prefix="tile-switch-http-")
        app = create_app(
            data_dir=tempdir, heartbeat_timeout=5.0, worker_delay=0.05
        )
        client = app.test_client()
        coord = app.coord
        try:
            # 旧任务：大图 + 放慢，保证仍在大规模切割中
            coord.set_speed("worker-1", 1.5)
            coord.set_speed("worker-2", 1.5)
            buf = io.BytesIO()
            Image.new("RGB", (256 * 4, 256 * 4), (200, 0, 0)).save(
                buf, format="PNG"
            )
            buf.seek(0)
            r1 = client.post(
                "/api/jobs", data={"image": (buf, "old.png")},
                content_type="multipart/form-data",
            )
            old_id = r1.get_json()["job_id"]
            wait_until(
                lambda: any(
                    t.state == ASSIGNED for t in coord.tiles.values()
                ),
                timeout=5, label="旧任务开始切割",
            )
            old_remaining = sum(
                1 for t in coord.tiles.values() if t.state != DELIVERED
            )
            self.assertGreater(old_remaining, 0)

            # 立刻上传新图（同网格尺寸，内容为蓝色）
            coord.set_speed("worker-1", 0.01)
            coord.set_speed("worker-2", 0.01)
            buf = io.BytesIO()
            Image.new("RGB", (256 * 4, 256 * 4), (0, 0, 200)).save(
                buf, format="PNG"
            )
            buf.seek(0)
            r2 = client.post(
                "/api/jobs", data={"image": (buf, "new.png")},
                content_type="multipart/form-data",
            )
            self.assertEqual(r2.status_code, 201)
            new_id = r2.get_json()["job_id"]
            self.assertNotEqual(new_id, old_id)
            self.assertEqual(coord.job_id, new_id)

            # 新任务独立完成，进度只统计本任务
            wait_until(
                lambda: client.get("/api/state").get_json()["job"]["active"]
                is False,
                timeout=20, label="新任务完成",
            )
            state = client.get("/api/state").get_json()
            self.assertEqual(state["job"]["job_id"], new_id)
            self.assertEqual(state["job"]["counts"][DELIVERED],
                             state["job"]["total"])
            self.assertEqual(state["job"]["progress"], 1.0)

            # 每张新瓦片都能下载到正确尺寸和蓝色内容
            for tile in state["tiles"]:
                self.assertEqual(tile["download"],
                                 f"/api/tiles/{tile['tile_id']}/download")
                dl = client.get(tile["download"])
                self.assertEqual(dl.status_code, 200)
                with Image.open(io.BytesIO(dl.data)) as im:
                    self.assertEqual(im.format, "PNG")
                    self.assertEqual(im.size, (tile["width"], tile["height"]))
                    self.assertEqual(
                        im.convert("RGB").getpixel((0, 0)), (0, 0, 200)
                    )
        finally:
            coord.stop()


# ------------------------------------------------------------ HTTP API
class ApiTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.mkdtemp(prefix="tile-api-")
        self.app = create_app(
            data_dir=self.tempdir, heartbeat_timeout=5.0, worker_delay=0.01
        )
        self.client = self.app.test_client()
        self.coord = self.app.coord

    def tearDown(self):
        self.coord.stop()

    def _upload(self, width=256 * 2 + 30, height=256 + 40):
        buf = io.BytesIO()
        Image.new("RGB", (width, height), (10, 200, 90)).save(buf, format="PNG")
        buf.seek(0)
        return self.client.post(
            "/api/jobs",
            data={"image": (buf, "survey.png")},
            content_type="multipart/form-data",
        )

    def test_health_and_upload_flow(self):
        self.assertEqual(self.client.get("/healthz").status_code, 200)
        r = self._upload()
        self.assertEqual(r.status_code, 201)
        body = r.get_json()
        self.assertEqual((body["width"], body["height"]), (542, 296))

        wait_until(
            lambda: self.client.get("/api/state")
            .get_json()["job"]["counts"][DELIVERED] == 6,
            timeout=10, label="API 视角全部交付",
        )

        state = self.client.get("/api/state").get_json()
        tile = state["tiles"][0]
        self.assertEqual(tile["state"], DELIVERED)
        dl = self.client.get(tile["download"])
        self.assertEqual(dl.status_code, 200)
        self.assertEqual(dl.mimetype, "image/png")
        with Image.open(io.BytesIO(dl.data)) as im:
            self.assertEqual(im.format, "PNG")
            self.assertEqual(im.size, (256, 256))

    def test_download_undelivered_conflicts(self):
        self._upload()
        # 边缘瓦片 r0001_c0002 在未交付前应 409
        r = self.client.get("/api/tiles/r0001_c0002/download")
        self.assertIn(r.status_code, (404, 409))

    def test_speed_and_offline_api(self):
        r = self.client.post(
            "/api/workers/worker-1/speed", json={"delay_seconds": 1.25}
        )
        self.assertEqual(r.status_code, 200)
        self.assertEqual(self.coord.workers["worker-1"].delay_seconds, 1.25)

        r = self.client.post(
            "/api/workers/worker-1/speed", json={"delay_seconds": 9}
        )
        self.assertEqual(r.status_code, 400)

        r = self.client.post("/api/workers/worker-2/offline")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(self.coord.workers["worker-2"].state, OFFLINE)
        r = self.client.post("/api/workers/worker-2/online")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(self.coord.workers["worker-2"].state, ONLINE)

        r = self.client.post("/api/workers/nobody/speed", json={"delay_seconds": 1})
        self.assertEqual(r.status_code, 404)

    def test_bad_upload_rejected(self):
        r = self.client.post(
            "/api/jobs",
            data={"image": (io.BytesIO(b"not an image"), "x.exe")},
            content_type="multipart/form-data",
        )
        self.assertEqual(r.status_code, 400)

    def test_index_renders(self):
        r = self.client.get("/")
        self.assertEqual(r.status_code, 200)
        self.assertIn("航测底图切片", r.get_data(as_text=True))


if __name__ == "__main__":
    unittest.main(verbosity=2)
