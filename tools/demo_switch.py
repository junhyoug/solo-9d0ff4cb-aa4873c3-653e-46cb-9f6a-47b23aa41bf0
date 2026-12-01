"""容器内演示/自检：切图中途换图，验证新网格进度与下载。

用法（Compose 起服务后）：
    docker compose exec tile-slicer python -I /app/tools/demo_switch.py

流程：
1. 上传一张慢速大图，等它开始切割；
2. 中途上传同网格尺寸的新图（不同内容），确认立即切换；
3. 等新任务完成，逐张下载校验 PNG 尺寸与颜色；
4. 再上传坏文件，确认 400 且任务不变。
"""

from __future__ import annotations

import io
import json
import sys
import time
import urllib.error
import urllib.request

from PIL import Image

BASE = "http://127.0.0.1:8000"


def request(method: str, path: str, data: bytes | None = None,
            headers: dict | None = None):
    req = urllib.request.Request(
        BASE + path, data=data, method=method, headers=headers or {}
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            return resp.status, resp.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read()


def state() -> dict:
    return json.loads(request("GET", "/api/state")[1])


def set_speed(worker_id: str, seconds: float) -> None:
    body = json.dumps({"delay_seconds": seconds}).encode()
    status, _ = request(
        "POST", f"/api/workers/{worker_id}/speed", body,
        {"Content-Type": "application/json"},
    )
    assert status == 200, status


def png(width: int, height: int, color) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color).save(buf, format="PNG")
    return buf.getvalue()


def upload(width: int, height: int, color, name: str) -> tuple[int, dict]:
    boundary = "----demo" + str(time.time_ns())
    payload = (
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"image\"; "
        f"filename=\"{name}\"\r\nContent-Type: image/png\r\n\r\n"
    ).encode() + png(width, height, color) + f"\r\n--{boundary}--\r\n".encode()
    status, body = request(
        "POST", "/api/jobs", payload,
        {"Content-Type": f"multipart/form-data; boundary={boundary}"},
    )
    return status, json.loads(body) if body else {}


def upload_raw(payload: bytes, name: str) -> int:
    boundary = "----demo-bad"
    body = (
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"image\"; "
        f"filename=\"{name}\"\r\nContent-Type: image/png\r\n\r\n"
    ).encode() + payload + f"\r\n--{boundary}--\r\n".encode()
    status, _ = request(
        "POST", "/api/jobs", body,
        {"Content-Type": f"multipart/form-data; boundary={boundary}"},
    )
    return status


def wait_for(condition, timeout: float, label: str) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if condition():
            return
        time.sleep(0.1)
    raise SystemExit(f"超时：{label}")


def main() -> int:
    width = height = 256 * 4
    print("[1] 上传旧图（切慢），等待开始")
    set_speed("worker-1", 1.5)
    set_speed("worker-2", 1.5)
    status, old = upload(width, height, (220, 20, 20), "old-red.png")
    assert status == 201, (status, old)
    wait_for(
        lambda: any(t["state"] == "ASSIGNED" for t in state()["tiles"]),
        15, "旧任务开始切割",
    )
    old_state = state()
    print(f"    旧任务 {old['job_id']}：{old_state['job']['counts']}")

    print("[2] 切图中途上传同尺寸新图，确认立即切换")
    set_speed("worker-1", 0.01)
    set_speed("worker-2", 0.01)
    status, new = upload(width, height, (20, 20, 220), "new-blue.png")
    assert status == 201, (status, new)
    assert new["job_id"] != old["job_id"]
    switched = state()
    assert switched["job"]["job_id"] == new["job_id"]
    print(f"    {old['job_id']} -> {new['job_id']}，新任务 {switched['job']}")

    print("[3] 等新任务完成（旧任务迟到回报被忽略）")
    wait_for(lambda: state()["job"]["active"] is False, 60, "新任务完成")
    final = state()
    job = final["job"]
    assert job["job_id"] == new["job_id"]
    assert job["counts"]["DELIVERED"] == job["total"], job["counts"]
    assert job["progress"] == 1.0
    ignored = [
        e for e in final["events"] if "旧任务瓦片" in e["message"]
    ]
    print(f"    新任务 {job['counts']}，忽略旧任务迟到结果 {len(ignored)} 条")

    print("[4] 逐张下载校验尺寸与内容")
    for tile in final["tiles"]:
        status, data = request("GET", tile["download"])
        assert status == 200, (tile["tile_id"], status)
        with Image.open(io.BytesIO(data)) as im:
            assert im.format == "PNG", im.format
            assert im.size == (tile["width"], tile["height"]), (
                tile["tile_id"], im.size,
            )
            assert im.convert("RGB").getpixel((0, 0)) == (20, 20, 220), (
                tile["tile_id"],
            )
    print(f"    {len(final['tiles'])} 张 PNG 尺寸与内容全部正确")

    print("[5] 坏文件上传应 400 且不切换任务")
    assert upload_raw(b"not-a-png", "bad.png") == 400
    after = state()
    assert after["job"]["job_id"] == new["job_id"]
    assert after["job"]["counts"] == job["counts"]
    print("    OK，任务仍为 " + after["job"]["job_id"])

    print("DEMO SWITCH OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
