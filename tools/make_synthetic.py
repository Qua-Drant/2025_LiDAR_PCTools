#!/usr/bin/env python3
"""生成 2025_LiDAR_PCTools 端到端冒烟与回归测试用的合成点云（纯 Python 标准库，零第三方依赖）。"""

from __future__ import annotations

import argparse
import math
import os
import random
import struct
from typing import Iterable, List, Sequence, Tuple

Point3 = Tuple[float, float, float]


def write_pcd_xyz(path: str, pts: Sequence[Point3]) -> None:
    n = len(pts)
    header = (
        "# .PCD v0.7 - Point Cloud Data file format\n"
        "VERSION 0.7\n"
        "FIELDS x y z\n"
        "SIZE 4 4 4\n"
        "TYPE F F F\n"
        "COUNT 1 1 1\n"
        f"WIDTH {n}\n"
        "HEIGHT 1\n"
        "VIEWPOINT 0 0 0 1 0 0 0\n"
        f"POINTS {n}\n"
        "DATA ascii\n"
    )
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(header)
        for x, y, z in pts:
            f.write(f"{x:.5f} {y:.5f} {z:.5f}\n")


def write_las12_format0(
    path: str,
    pts: Sequence[Point3],
    intensities: Sequence[int],
    offset: Point3 = (500000.0, 3000000.0, 50.0),
    scale: float = 0.001,
) -> None:
    n = len(pts)
    ox, oy, oz = offset
    xs = [p[0] + ox for p in pts]
    ys = [p[1] + oy for p in pts]
    zs = [p[2] + oz for p in pts]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    min_z, max_z = min(zs), max(zs)

    hdr = bytearray()
    hdr += b"LASF"
    hdr += struct.pack("<HH", 0, 0)
    hdr += b"\x00" * 16
    hdr += struct.pack("<BB", 1, 2)  # LAS 1.2
    hdr += b"2025_LiDAR_PCTools".ljust(32, b"\x00")
    hdr += b"make_synthetic.py".ljust(32, b"\x00")
    hdr += struct.pack("<HHHII", 1, 2026, 227, 227, 0)
    hdr += struct.pack("<BHI", 0, 20, n)  # format 0, 20 bytes/record
    hdr += struct.pack("<5I", n, 0, 0, 0, 0)
    hdr += struct.pack("<3d", scale, scale, scale)
    hdr += struct.pack("<3d", min_x, min_y, min_z)
    hdr += struct.pack("<6d", max_x, min_x, max_y, min_y, max_z, min_z)
    if len(hdr) != 227:
        raise AssertionError(f"LAS 1.2 header must be 227 bytes, got {len(hdr)}")

    rec_struct = struct.Struct("<iiiHBBbBH")
    buf = bytearray(20 * n)
    inv = 1.0 / scale
    for idx, (wx, wy, wz, inten) in enumerate(zip(xs, ys, zs, intensities)):
        qx = int(round((wx - min_x) * inv))
        qy = int(round((wy - min_y) * inv))
        qz = int(round((wz - min_z) * inv))
        rec_struct.pack_into(buf, idx * 20, qx, qy, qz, int(inten), 0x09, 1, 0, 0, 0)

    with open(path, "wb") as f:
        f.write(hdr)
        f.write(buf)


def generate_all(out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    rng = random.Random(42)

    # 1. 森林场景：20x20 m 地面 + 4 棵树（树干半径 0.15 m => 真值 DBH = 0.30 m）
    forest_pts: List[Point3] = []
    forest_labels: List[int] = []
    forest_inten: List[int] = []

    for _ in range(4000):
        gx = rng.uniform(0.0, 20.0)
        gy = rng.uniform(0.0, 20.0)
        gz = 0.04 * math.sin(gx / 3.0) + rng.gauss(0.0, 0.015)
        forest_pts.append((gx, gy, gz))
        forest_labels.append(0)
        forest_inten.append(rng.randint(20, 100))

    trees = [
        (5.0, 5.0, 9.0),
        (14.0, 6.0, 11.0),
        (6.0, 14.0, 8.0),
        (15.0, 15.0, 12.0),
    ]
    trunk_r = 0.15
    for tid, (cx, cy, height) in enumerate(trees, start=1):
        # 树干圆柱
        for _ in range(600):
            th = rng.uniform(0.0, 2.0 * math.pi)
            z = rng.uniform(0.0, height * 0.5)
            forest_pts.append((cx + trunk_r * math.cos(th), cy + trunk_r * math.sin(th), z))
            forest_labels.append(tid)
            forest_inten.append(rng.randint(100, 180))
        # 锥形树冠
        for _ in range(1500):
            z = rng.uniform(height * 0.4, height)
            rr = ((height - z) / (height * 0.6)) * 2.4 * math.sqrt(rng.random())
            th = rng.uniform(0.0, 2.0 * math.pi)
            forest_pts.append((cx + rr * math.cos(th), cy + rr * math.sin(th), z))
            forest_labels.append(tid)
            forest_inten.append(rng.randint(150, 245))

    write_pcd_xyz(os.path.join(out_dir, "forest.pcd"), forest_pts)
    write_las12_format0(os.path.join(out_dir, "forest.las"), forest_pts, forest_inten)

    # 1b. 无地面点遮挡的阶梯矮台场景（专门锁死 GroundMorphFilter 腐蚀/膨胀 v = v_tmp 极值更新回归）：
    #     [6, 14] x [6, 14] 区域无 z=0 地面点，中心 [6, 11.5]^2 为 z=2.50m，东南侧阶梯裙边为 z=1.80m；
    #     若漏写 v = v_tmp，窗口扫描末尾的 1.80m 邻格会覆盖 0.0m 极小值，导致矮台点误判为地面点。
    plat_pts: List[Point3] = []
    for iy in range(41):
        py = iy * 0.5
        for ix in range(41):
            px = ix * 0.5
            if 6.0 <= px <= 14.0 and 6.0 <= py <= 14.0:
                pz = 2.50 if (px <= 11.5 and py <= 11.5) else 1.80
            else:
                pz = 0.0
            plat_pts.append((px, py, pz))
    write_pcd_xyz(os.path.join(out_dir, "platform_ground.pcd"), plat_pts)

    # 附加高空离群噪声点（z >= 18 m）
    noisy_pts = list(forest_pts)
    for _ in range(60):
        noisy_pts.append((rng.uniform(0.0, 20.0), rng.uniform(0.0, 20.0), rng.uniform(18.0, 28.0)))
    write_pcd_xyz(os.path.join(out_dir, "forest_noisy.pcd"), noisy_pts)

    # 单木分割输入 TXT：x y z intensity label（label != 0 才会读入）
    with open(os.path.join(out_dir, "forest_xyzil.txt"), "w", encoding="utf-8", newline="\n") as f:
        for (x, y, z), inten, lb in zip(forest_pts, forest_inten, forest_labels):
            use_lb = 9 if lb == 0 else lb
            f.write(f"{x:.4f} {y:.4f} {z:.4f} {inten} {use_lb}\n")

    # 2. ICP 5° 旋转 + 平移配准数据集（抽样约 2480 点加速 Debug/CI）
    reg_ref = forest_pts[::5]
    angle = math.radians(5.0)
    ca, sa = math.cos(angle), math.sin(angle)
    tx, ty, tz = 0.30, -0.20, 0.10
    reg_src: List[Point3] = [
        (ca * x - sa * y + tx, sa * x + ca * y + ty, z + tz)
        for (x, y, z) in reg_ref
    ]
    write_pcd_xyz(os.path.join(out_dir, "reg_ref.pcd"), reg_ref)
    write_pcd_xyz(os.path.join(out_dir, "reg_src.pcd"), reg_src)

    # 3. 双正交平面 + 15 个稀疏噪点（覆盖水平面 0/0 共线边界与残余未聚类点死循环回归）
    plane_pts: List[Point3] = []
    for i in range(800):
        px = rng.uniform(0.0, 5.0)
        py = rng.uniform(0.0, 5.0)
        pz = 0.0 if i < 200 else rng.gauss(0.0, 0.004)
        plane_pts.append((px, py, pz))
    for _ in range(800):
        px = rng.uniform(0.0, 5.0)
        py = rng.gauss(0.0, 0.004)
        pz = rng.uniform(0.3, 3.3)
        plane_pts.append((px, py, pz))
    for k in range(15):
        plane_pts.append((10.0 + k * 0.7, 10.0 + (k % 4) * 1.3, 8.0 + (k % 3) * 1.5))
    write_pcd_xyz(os.path.join(out_dir, "planes.pcd"), plane_pts)

    # 4. 过原点的倾斜平面（法向量真值 n = (0.6, 0.2, sqrt(0.60))，同时检验 pcaNormal 行列转置与 IsNormal 过原点奇异）
    nx, ny = 0.6, 0.2
    nz = math.sqrt(1.0 - nx * nx - ny * ny)
    # 构造与 n 正交的单位基 u, v
    ul = math.hypot(nx, ny)
    ux, uy, uz = -ny / ul, nx / ul, 0.0
    vx = ny * uz - nz * uy
    vy = nz * ux - nx * uz
    vz = nx * uy - ny * ux
    tilted_pts: List[Point3] = []
    for _ in range(600):
        s = rng.uniform(-2.5, 2.5)
        t = rng.uniform(-2.5, 2.5)
        eps = rng.gauss(0.0, 1e-4)
        tilted_pts.append((
            s * ux + t * vx + eps * nx,
            s * uy + t * vy + eps * ny,
            s * uz + t * vz + eps * nz,
        ))
    write_pcd_xyz(os.path.join(out_dir, "tilted_plane.pcd"), tilted_pts)

    # 5. 树木检测评估数据：
    # (a) 点级+对象级 100%（标签置换 1..4 -> 4..1）
    with open(os.path.join(out_dir, "gt.txt"), "w", encoding="utf-8", newline="\n") as fg, \
         open(os.path.join(out_dir, "res_100.txt"), "w", encoding="utf-8", newline="\n") as fr:
        for (x, y, z), lb in zip(forest_pts, forest_labels):
            perm = (5 - lb) if lb > 0 else 0
            fg.write(f"{x:.4f} {y:.4f} {z:.4f} {lb}\n")
            fr.write(f"{x:.4f} {y:.4f} {z:.4f} {perm}\n")

    # (b) 对象级 indices[j] 回归数据：
    #     GT_1 与 RES_1 质心均在 (5.20, 5.0)；GT_2 由 x=4.95(60点) + x=5.70(90点) 组成，质心在 (5.40, 5.0)；
    #     RES_2 命中 x=5.70 的 90 点（与 GT_2 重叠 60% >= 50%，自身重叠 100% >= 50%，属同一棵树），质心在 (5.70, 5.0)。
    #     因此 GT_2(5.40) 最近邻质心 indices[0] 是已匹配的 RES_1(5.20, 距离 0.20)，次近邻 indices[1] 才是 RES_2(5.70, 距离 0.30)。
    gt_obj_lines: List[str] = []
    res_obj_lines: List[str] = []
    for k in range(100):
        px = 4.80 + 0.80 * (k / 99.0)
        py = 5.0 + 0.25 * math.sin(k)
        pz = 1.0 + 4.0 * ((k % 20) / 19.0)
        gt_obj_lines.append(f"{px:.4f} {py:.4f} {pz:.4f} 1\n")
        res_obj_lines.append(f"{px:.4f} {py:.4f} {pz:.4f} 11\n")
    for k in range(60):
        px = 4.95 + 0.02 * ((k % 5) - 2)
        py = 5.0 + 0.25 * math.cos(k)
        pz = 1.0 + 4.0 * ((k % 20) / 19.0)
        gt_obj_lines.append(f"{px:.4f} {py:.4f} {pz:.4f} 2\n")
    for k in range(90):
        px = 5.70 + 0.02 * ((k % 5) - 2)
        py = 5.0 + 0.25 * math.sin(k * 0.7)
        pz = 1.0 + 4.0 * ((k % 20) / 19.0)
        gt_obj_lines.append(f"{px:.4f} {py:.4f} {pz:.4f} 2\n")
        res_obj_lines.append(f"{px:.4f} {py:.4f} {pz:.4f} 12\n")
    for tid, cx, cy in [(3, 14.0, 6.0), (4, 6.0, 14.0)]:
        for k in range(100):
            px = cx - 0.3 + 0.6 * (k / 99.0)
            py = cy + 0.25 * math.sin(k)
            pz = 1.0 + 4.0 * ((k % 20) / 19.0)
            gt_obj_lines.append(f"{px:.4f} {py:.4f} {pz:.4f} {tid}\n")
            res_obj_lines.append(f"{px:.4f} {py:.4f} {pz:.4f} {tid + 10}\n")

    with open(os.path.join(out_dir, "gt_obj.txt"), "w", encoding="utf-8", newline="\n") as f:
        f.writelines(gt_obj_lines)
    with open(os.path.join(out_dir, "res_obj.txt"), "w", encoding="utf-8", newline="\n") as f:
        f.writelines(res_obj_lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="生成合成测试点云（纯标准库）")
    parser.add_argument("out_dir", nargs="?", default="synthetic_data", help="输出目录")
    args = parser.parse_args()
    generate_all(args.out_dir)
    print(f"Synthetic datasets generated in: {os.path.abspath(args.out_dir)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
