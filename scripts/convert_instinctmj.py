"""
把 ACP G1 数据包（g1 datasets）里的单条动作转换成 D:\acp 格式：
- 动作补齐 29 关节、接触清洗（补<=2步空洞 + 删<10步短段）、统一裁剪到 450 步；
- 动作、接触、障碍物三者同步水平居中；
- 丢弃原有厚底板，只保留有效范围内的横杆/平台，底下铺满单层无体积 z=0 平地（2 个三角形）。
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import trimesh
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hdf5_to_contact import fill_missing_pos, fill_short_gaps, remove_short_segments

# ==================== 默认配置（PyCharm 直接改这里点运行） ====================
DEFAULT_MOTION_NPZ = (
    r"D:\acp_data\Unitree_G1_Parkour_Dataset\g1 datasets\motions\ramps\D0429_PKO009_trapezoid_obstacle_high_ramp_01_Sk00_080.npz"
)
DEFAULT_OUT_ROOT = r"D:\acp_data\motion_data\ramps"
TILE_SIZE = (9.0, 12.0)   # 必须与环境配置 terrain_generator.size 一致（如改成 9x7 就写 (9.0, 7.0)）
SCAN_MARGIN = (1.2, 1.2)  # 轨迹外额外保留的障碍物视野余量 (x, y) 米
BORDER_PAD = 0.5          # 四边留出的纯平地边距（米）
# ==============================================================================

JOINT_NAMES = [
    "waist_yaw_joint", "left_hip_pitch_joint", "right_hip_pitch_joint",
    "waist_roll_joint", "left_hip_roll_joint", "right_hip_roll_joint",
    "waist_pitch_joint", "left_hip_yaw_joint", "right_hip_yaw_joint",
    "left_shoulder_pitch_joint", "right_shoulder_pitch_joint",
    "left_knee_joint", "right_knee_joint",
    "left_shoulder_roll_joint", "right_shoulder_roll_joint",
    "left_ankle_pitch_joint", "right_ankle_pitch_joint",
    "left_shoulder_yaw_joint", "right_shoulder_yaw_joint",
    "left_ankle_roll_joint", "right_ankle_roll_joint",
    "left_elbow_joint", "right_elbow_joint",
    "left_wrist_roll_joint", "right_wrist_roll_joint",
    "left_wrist_pitch_joint", "right_wrist_pitch_joint",
    "left_wrist_yaw_joint", "right_wrist_yaw_joint",
]

TARGET_LINKS = [
    "pelvis",
    "left_knee_link",
    "right_knee_link",
    "left_ankle_roll_link",
    "right_ankle_roll_link",
    "left_elbow_link",
    "right_elbow_link",
    "left_wrist_yaw_link",
    "right_wrist_yaw_link",
]


def find_dataset_root(motion_path: Path) -> Path:
    for parent in motion_path.parents:
        if (parent / "metadata.yaml").is_file() and (parent / "terrains").is_dir():
            return parent
    raise FileNotFoundError(f"未能在上级目录中找到数据集根目录 metadata.yaml: {motion_path}")


def slice_region(
    mesh: trimesh.Trimesh, x_min: float, x_max: float, y_min: float, y_max: float, z_min: float = 0.0
) -> trimesh.Trimesh:
    """将障碍物裁剪到 [x_min, x_max] x [y_min, y_max] 且 z >= z_min 范围内。"""
    for normal, origin in [
        ([-1.0, 0.0, 0.0], [x_max, 0.0, 0.0]),
        ([1.0, 0.0, 0.0], [x_min, 0.0, 0.0]),
        ([0.0, -1.0, 0.0], [0.0, y_max, 0.0]),
        ([0.0, 1.0, 0.0], [0.0, y_min, 0.0]),
        ([0.0, 0.0, 1.0], [0.0, 0.0, z_min]),
    ]:
        if len(mesh.faces) == 0:
            break
        mesh = trimesh.intersections.slice_mesh_plane(mesh, plane_normal=normal, plane_origin=origin)
    return mesh


def build_flat_ground_terrain(
    geoms: list[dict],
    centered_xy: np.ndarray,
    shift_xy: np.ndarray,
    tile_size: tuple[float, float] = TILE_SIZE,
    margin: tuple[float, float] = SCAN_MARGIN,
    border_pad: float = BORDER_PAD,
) -> trimesh.Trimesh:
    """从 .geoms.yaml 提取地上障碍物并居中裁剪，底部铺满单层无体积 z=0 平面。"""
    hx, hy = tile_size[0] / 2.0, tile_size[1] / 2.0
    ax_min = max(float(centered_xy[:, 0].min() - margin[0]), -(hx - border_pad))
    ax_max = min(float(centered_xy[:, 0].max() + margin[0]), (hx - border_pad))
    ay_min = max(float(centered_xy[:, 1].min() - margin[1]), -(hy - border_pad))
    ay_max = min(float(centered_xy[:, 1].max() + margin[1]), (hy - border_pad))

    obs_meshes = []
    for g in geoms:
        pos = np.array(g["pos"], dtype=np.float64)
        pos[0] -= shift_xy[0]
        pos[1] -= shift_xy[1]

        # 丢弃原来的有体积地面矩形块（顶面高度 <= 1cm 的底板）
        if g["type"] == "box" and (pos[2] + g["size"][2]) <= 0.01:
            continue

        if g["type"] == "cylinder":
            # 超出有效范围的梯子横杆整根丢弃，不留半截断杆
            if not (ax_min <= pos[0] <= ax_max and ay_min <= pos[1] <= ay_max):
                continue
            m = trimesh.creation.cylinder(radius=g["size"][0], height=g["size"][1] * 2.0, sections=16)
        elif g["type"] == "box":
            m = trimesh.creation.box(extents=[s * 2.0 for s in g["size"]])
        else:
            continue

        transform = trimesh.transformations.quaternion_matrix(g["quat"])  # quat 为 wxyz
        transform[:3, 3] = pos
        m.apply_transform(transform)
        m = slice_region(m, ax_min, ax_max, ay_min, ay_max, z_min=0.0)
        if len(m.faces) > 0:
            obs_meshes.append(m)

    # 无体积单层平地（4 顶点 2 三角形，与 flat.stl 完全一致，铺满整个 tile_size）
    ground = trimesh.Trimesh(
        vertices=[[-hx, -hy, 0.0], [hx, -hy, 0.0], [hx, hy, 0.0], [-hx, hy, 0.0]],
        faces=[[0, 1, 2], [0, 2, 3]],
    )
    return trimesh.util.concatenate(obs_meshes + [ground])


def main():
    parser = argparse.ArgumentParser(description="单条转换 ACP G1 动作、接触与无体积平地地形")
    parser.add_argument("--motion", type=str, default=DEFAULT_MOTION_NPZ, help="原始动作 .npz 文件路径")
    parser.add_argument("--out_root", type=str, default=DEFAULT_OUT_ROOT, help="输出大类目录")
    parser.add_argument("--max_steps", type=int, default=450, help="最大保留步数")
    parser.add_argument("--max_gap", type=int, default=2, help="接触段中间补空洞的最大步数")
    parser.add_argument("--min_len", type=int, default=10, help="最短有效接触段步数")
    args = parser.parse_args()

    motion_path = Path(args.motion).resolve()
    if motion_path.name.endswith(".contacts.npz"):
        motion_path = motion_path.with_name(motion_path.name[: -len(".contacts.npz")] + ".npz")
    if not motion_path.is_file():
        raise FileNotFoundError(f"找不到动作文件: {motion_path}")

    contact_path = motion_path.with_suffix(".contacts.npz")
    if not contact_path.is_file():
        raise FileNotFoundError(f"找不到配对接触文件: {contact_path}")

    # 1. 查找配对地形的 .geoms.yaml
    dataset_root = find_dataset_root(motion_path)
    rel_motion_key = motion_path.relative_to(dataset_root).as_posix()
    global_meta = yaml.safe_load((dataset_root / "metadata.yaml").read_text(encoding="utf-8"))

    motion_entry = next((x for x in global_meta["motion_files"] if x["motion_file"] == rel_motion_key), None)
    if motion_entry is None:
        raise KeyError(f"在 metadata.yaml 中未找到动作记录: {rel_motion_key}")

    src_tid = motion_entry["terrain_id"]
    terr_entry = next(t for t in global_meta["terrains"] if t["terrain_id"] == src_tid)
    src_geoms_path = dataset_root / terr_entry["terrain_geoms"]

    # 2. 创建输出目录
    clip_name = motion_path.stem
    out_dir = Path(args.out_root).resolve() / clip_name
    out_dir.mkdir(parents=True, exist_ok=True)

    # 3. 转换动作 NPZ（截取前 keep_T 步并水平居中）
    m = np.load(motion_path, allow_pickle=True)
    src_joint_names = m["joint_names"].tolist()
    src_joint_pos = m["joint_pos"].astype(np.float32)
    total_T = src_joint_pos.shape[0]
    keep_T = min(total_T, args.max_steps)

    base_pos_w = m["base_pos_w"][:keep_T].astype(np.float32).copy()
    shift_xy = 0.5 * (base_pos_w[:, :2].min(axis=0) + base_pos_w[:, :2].max(axis=0))
    base_pos_w[:, 0] -= shift_xy[0]
    base_pos_w[:, 1] -= shift_xy[1]

    joint_pos_29 = np.zeros((keep_T, len(JOINT_NAMES)), dtype=np.float32)
    for dst_idx, j_name in enumerate(JOINT_NAMES):
        if j_name in src_joint_names:
            joint_pos_29[:, dst_idx] = src_joint_pos[:keep_T, src_joint_names.index(j_name)]

    dst_motion_name = f"{clip_name}_retargeted.npz"
    np.savez(
        out_dir / dst_motion_name,
        framerate=np.float64(m["framerate"]),
        joint_names=np.array(JOINT_NAMES),
        joint_pos=joint_pos_29,
        base_pos_w=base_pos_w,
        base_quat_w=m["base_quat_w"][:keep_T].astype(np.float32),
        source_frames=np.array([0, keep_T], dtype=np.int64),
    )

    # 4. 转换接触 NPZ（整段清洗 -> 截取前 keep_T 步 -> 同步平移）
    c = np.load(contact_path, allow_pickle=True)
    src_links = c["link_names"].tolist()
    perm = [src_links.index(name) for name in TARGET_LINKS]

    raw_flag = c["contact_flag"][:, perm].astype(bool)
    raw_pos = c["contact_pos_w"][:, perm].astype(np.float32)

    clean_flag = np.zeros_like(raw_flag)
    clean_pos = np.where(raw_flag[..., None], raw_pos, np.nan).astype(np.float32)
    for b in range(len(TARGET_LINKS)):
        col, _ = fill_short_gaps(raw_flag[:, b], max_gap=args.max_gap)
        col, _ = remove_short_segments(col, min_len=args.min_len)
        clean_flag[:, b] = col
        clean_pos[~col, b] = np.nan
        fill_missing_pos(clean_pos[:, b], col)

    clean_flag = clean_flag[:keep_T]
    clean_pos = clean_pos[:keep_T]
    clean_pos[..., 0] -= shift_xy[0]
    clean_pos[..., 1] -= shift_xy[1]

    dst_contact_name = f"{clip_name}_contact.npz"
    np.savez(
        out_dir / dst_contact_name,
        link_names=np.array(TARGET_LINKS),
        link_contact=clean_flag,
        link_contact_pos_w=clean_pos,
        framerate=np.float64(c["framerate"]),
        source_frames=np.array([0, keep_T], dtype=np.int64),
    )

    # 5. 重建无体积 z=0 平地 + 裁剪后的地上障碍物，保存为 .stl
    geoms = yaml.safe_load(src_geoms_path.read_text(encoding="utf-8"))
    fitted_mesh = build_flat_ground_terrain(geoms, base_pos_w[:, :2], shift_xy)
    dst_terrain_name = f"{Path(terr_entry['terrain_file']).stem}.stl"
    fitted_mesh.export(out_dir / dst_terrain_name)

    single_meta = {
        "motion_files": [{"motion_file": dst_motion_name, "terrain_id": 0}],
        "terrains": [{"terrain_file": dst_terrain_name, "terrain_id": 0}],
    }
    (out_dir / "metadata.yaml").write_text(yaml.safe_dump(single_meta, sort_keys=False), encoding="utf-8")

    print(f"[转换成功] {clip_name}")
    print(f"  帧数裁剪 : {total_T} -> {keep_T} 步 ({keep_T / float(m['framerate']):.2f}s)")
    print(f"  居中平移 : dx={-shift_xy[0]:+.2f}m, dy={-shift_xy[1]:+.2f}m")
    print(f"  地形范围 : min={fitted_mesh.bounds[0].round(2).tolist()}, max={fitted_mesh.bounds[1].round(2).tolist()} (三角形 {len(fitted_mesh.faces)} 个)")
    print(f"  输出目录 : {out_dir}")


if __name__ == "__main__":
    main()