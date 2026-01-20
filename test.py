import open3d as o3d
import numpy as np
import argparse
import os
import sys


class ConservativePreprocessor:
    def __init__(self, filepath):
        self.filepath = filepath
        self.pcd = None
        self.original_count = 0

    def load(self):
        """加载点云文件"""
        if not os.path.exists(self.filepath):
            print(f"[Error] 文件不存在: {self.filepath}")
            sys.exit(1)

        print(f"正在加载: {self.filepath} ...")
        try:
            self.pcd = o3d.io.read_point_cloud(self.filepath)
            if self.pcd.is_empty():
                print("[Error] 文件为空或格式不支持。")
                sys.exit(1)
            self.original_count = len(self.pcd.points)
            print(f"原始点数: {self.original_count}")
        except Exception as e:
            print(f"[Error] 加载失败: {e}")
            sys.exit(1)

    def remove_invalid_points(self):
        """保守操作1: 移除 NaN 和 Infinite 值"""
        # Open3D 的 remove_non_finite_points 会移除 NaN 和 +/-Inf
        self.pcd = self.pcd.remove_non_finite_points(remove_nan=True, remove_infinite=True)
        new_count = len(self.pcd.points)
        diff = self.original_count - new_count
        if diff > 0:
            print(f"[清洗] 移除了 {diff} 个无效点 (NaN/Inf)")

    def remove_duplicates(self):
        """保守操作2: 移除完全重合的点"""
        # 这是一个非常安全的操作，不会丢失几何细节
        prev_count = len(self.pcd.points)
        self.pcd = self.pcd.remove_duplicated_points()
        curr_count = len(self.pcd.points)
        if prev_count - curr_count > 0:
            print(f"[去重] 移除了 {prev_count - curr_count} 个重复点")

    def remove_outliers_conservative(self, nb_neighbors=20, std_ratio=3.0):
        """
        保守操作3: 统计式离群点去除

        参数解释:
        - std_ratio=3.0: 这是一个保守的设置（通常默认是 2.0）。
          这意味着只有当一个点与其邻居的平均距离超过 标准差的3倍 时才会被删除。
          这相当于保留了正态分布下 99.7% 的数据，只杀掉极端的噪点。
        """
        prev_count = len(self.pcd.points)

        # 统计式移除
        cl, ind = self.pcd.remove_statistical_outlier(
            nb_neighbors=nb_neighbors,
            std_ratio=std_ratio
        )

        # 执行筛选
        self.pcd = self.pcd.select_by_index(ind)
        curr_count = len(self.pcd.points)

        removed = prev_count - curr_count
        print(f"[去噪] 移除了 {removed} 个离群点 (保留率: {curr_count / prev_count:.2%})")

    def estimate_normals(self):
        """
        保守操作4: 重新计算法线 (可选)
        如果原始文件没有法线，或者法线混乱，这步很有用。
        """
        if not self.pcd.has_normals():
            print("[信息] 原始数据无法线，正在估算...")
            self.pcd.estimate_normals(
                search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.1, max_nn=30)
            )
            # 统一法线方向 (尝试向外)
            self.pcd.orient_normals_consistent_tangent_plane(100)

    def save(self, output_path):
        """保存处理后的文件"""
        # 保存为二进制 ply 格式以节省空间 (write_ascii=False)
        o3d.io.write_point_cloud(output_path, self.pcd, write_ascii=False)
        print(f"处理完成。已保存至: {output_path}")
        print(f"最终点数: {len(self.pcd.points)} (总减少: {self.original_count - len(self.pcd.points)})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="保守的点云预处理脚本")
    parser.add_argument("input_file", help="输入的 .ply 文件路径")
    parser.add_argument("--output", help="输出文件路径 (默认在原文件名后加 _cleaned)", default=None)
    parser.add_argument("--std_ratio", type=float, default=1.0, help="离群点去除的标准差倍数 (越大越保守，默认 3.0)")

    args = parser.parse_args()

    # 设置输出路径
    if args.output is None:
        base, ext = os.path.splitext(args.input_file)
        args.output = f"{base}_cleaned{ext}"

    processor = ConservativePreprocessor(args.input_file)

    # 执行流水线
    processor.load()
    processor.remove_invalid_points()  # 1. 拿掉坏数据
    processor.remove_duplicates()  # 2. 拿掉重复数据
    processor.remove_outliers_conservative(std_ratio=args.std_ratio)  # 3. 轻轻地拿掉噪点
    # processor.estimate_normals()    # 4. 可选：如果后续需要法线信息，取消注释此行

    processor.save(args.output)