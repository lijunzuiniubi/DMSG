import os
import cv2
import numpy as np
import open3d as o3d
from tqdm import tqdm


def load_intrinsics(file):
    return np.loadtxt(file)

def load_pose(file):
    return np.loadtxt(file)

def depth_to_point_cloud(depth, color, K, pose=None):
    """ 将深度和彩色图像转为点云（不删减） """
    if depth.shape[:2] != color.shape[:2]:
        color_resized = cv2.resize(color, (depth.shape[1], depth.shape[0]), interpolation=cv2.INTER_NEAREST)
    else:
        color_resized = color

    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]
    h, w = depth.shape
    u, v = np.meshgrid(np.arange(w), np.arange(h))

    Z = depth.astype(np.float32) / 1000.0
    X = (u - cx) * Z / fx
    Y = (v - cy) * Z / fy

    points = np.stack((X, Y, Z), axis=-1).reshape(-1, 3)
    colors = color_resized.reshape(-1, 3) / 255.0

    mask = (Z > 0)
    points = points[mask.reshape(-1)]
    colors = colors[mask.reshape(-1)]

    if pose is not None:
        ones = np.ones((points.shape[0], 1))
        points_h = np.hstack((points, ones))
        points = (pose @ points_h.T).T[:, :3]

    return points, colors


def build_scene(scene_path, save_file="scene.ply", step=5):
    """ 多帧融合（不做删减） """
    intrinsic_file = os.path.join(scene_path, "intrinsics_depth.txt")
    K = load_intrinsics(intrinsic_file)

    color_dir = os.path.join(scene_path, "color")
    depth_dir = os.path.join(scene_path, "depth")
    pose_dir = os.path.join(scene_path, "pose")

    frame_ids = sorted([int(f[:-4]) for f in os.listdir(color_dir) if f.endswith(".jpg")])
    all_points, all_colors = [], []

    for i in tqdm(frame_ids[::step], desc="Building scene"):
        color_file = os.path.join(color_dir, f"{i:06d}.jpg")
        depth_file = os.path.join(depth_dir, f"{i:06d}.png")
        pose_file = os.path.join(pose_dir, f"{i:06d}.txt")
        if not (os.path.exists(color_file) and os.path.exists(depth_file) and os.path.exists(pose_file)):
            continue

        color = cv2.cvtColor(cv2.imread(color_file), cv2.COLOR_BGR2RGB)
        depth = cv2.imread(depth_file, -1)
        pose = load_pose(pose_file)

        pts, cols = depth_to_point_cloud(depth, color, K, pose)
        all_points.append(pts)
        all_colors.append(cols)

    all_points = np.vstack(all_points)
    all_colors = np.vstack(all_colors)

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(all_points)
    pcd.colors = o3d.utility.Vector3dVector(all_colors)

    o3d.io.write_point_cloud(save_file, pcd)
    print(f"Saved full point cloud to {save_file}")
    return pcd


def interactive_crop_viewer(pcd):
    """ 打开交互窗口，支持裁剪与视角同步 """
    print("""
    === 操作说明 ===
    Y - 对齐Y轴
    K - 进入选择模式 (绘制多边形)
    C - 获取裁剪后的几何体
    S - 保存裁剪结果为 cropped_output.ply
    ESC - 退出窗口
    =================
    """)

    vis = o3d.visualization.VisualizerWithEditing()
    vis.create_window(window_name="Interactive 3D Scene", width=1280, height=720)
    vis.add_geometry(pcd)
    vis.run()
    vis.destroy_window()

    # 获取用户的选择区域（Open3D保存为json）
    selection_file = "selection.json"
    if os.path.exists(selection_file):
        volume = o3d.visualization.read_selection_polygon_volume(selection_file)
        cropped_geometry = volume.crop_point_cloud(pcd)
        print("裁剪完成，可通过 'S' 保存。")
    else:
        cropped_geometry = None

    # 获取当前视角参数
    vis2 = o3d.visualization.Visualizer()
    vis2.create_window(visible=False)
    vis2.add_geometry(pcd)
    view_params = vis2.get_view_control().convert_to_pinhole_camera_parameters()
    vis2.destroy_window()

    # 保存裁剪结果
    if cropped_geometry is not None:
        o3d.io.write_point_cloud("cropped_output.ply", cropped_geometry)
        print("已保存裁剪点云：cropped_output.ply")

    return cropped_geometry, view_params

#save_dir = os.path.join(pred_path, f"{query_name}_{support_name}")
if __name__ == "__main__":
    scene_path = "/home/user/li/scannet_frames_25k/scene0424_00"
    pcd = build_scene(scene_path, save_file="scene0118_full.ply", step=1)
    cropped_geometry, view_params = interactive_crop_viewer(pcd)
