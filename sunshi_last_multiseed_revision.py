#随机性太大，DDQN算法实现
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque
import math
try:
    from torch.utils.tensorboard import SummaryWriter
except Exception:
    class SummaryWriter:
        def __init__(self, *args, **kwargs):
            pass
        def add_scalar(self, *args, **kwargs):
            pass
        def close(self):
            pass

import random, numpy as np
import matplotlib
import matplotlib.pyplot as plt
matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
matplotlib.rcParams['axes.unicode_minus'] = False


c_km_s = 299792.458  # 光速, km/s
ISL_Ravg = 5      # 星间链路平均速率, Gbps
S2G_Ravg = 0.2      # 星地链路平均速率, Gbps
S2G_UL_Ravg = S2G_Ravg # 星地链路上传速率, Gbps

# 业务数据量（与 dijkstra1.py 保持一致）
L_raw_Gb = 0.1 #设置数据量为0.1Gb
compression_ratio = 0.10 #数据压缩比
L_comp_Gb = L_raw_Gb * compression_ratio #压缩后数据量
COMPUTE_DEMAND_TOPS_PER_GBPS = 20.0 # 计算需求：20 TOPS/(Gb/s)


# ==== 几何常量 ====
Re_km = 6378.137                # 地球赤道半径
mu_km3_s2 = 398600.4418         # 地心引力常数
omega_e_rad_s = 7.2921159e-5    # 地球自转角速度

# ==== 轨道：卫星 ECI 位置（圆轨道，arg_perigee = 0）====
def Rz(theta):#绕z轴旋转矩阵
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[ c, -s, 0],
                     [ s,  c, 0],
                     [ 0,  0, 1]], dtype=float)
def Rx(theta): #绕x轴旋转矩阵
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[1, 0,  0],
                     [0, c, -s],
                     [0, s,  c]], dtype=float)
def sat_eci_position(plane_idx, slot_idx, t_sec, P, S, r_km, incl_rad, mean_motion_rad_s, F=0):
    #计算某颗卫星在某一时刻的地心惯性坐标系（ECI）下的位置
    r_pf = np.array([r_km, 0.0, 0.0], dtype=float)    # 轨道平面：从近地点沿 x 轴
    raan = 2.0 * math.pi * (plane_idx / P)
    # Walker 相位项（F 可设 0；需要相位推进时可改）
    u = 2.0 * math.pi * (slot_idx / S) + mean_motion_rad_s * float(t_sec) + 2.0*math.pi * (F * plane_idx) / (P * S)
    R = Rz(raan) @ Rx(incl_rad) @ Rz(u)               # R3(RAAN) * R1(i) * R3(u)
    return (R @ r_pf).astype(float)                   # ECI
def eci_to_ecef(r_eci, t_sec):
    #将ECI（地心惯性坐标系）下的坐标转换为ECEF（地心地固坐标系）下的坐标
    theta = -omega_e_rad_s * float(t_sec)
    R = Rz(theta)
    if r_eci.ndim == 1:
        return (R @ r_eci).astype(float)
    return (r_eci @ R.T).astype(float)
def ground_ecef_from_ll(lat_deg, lon_deg, radius_km=Re_km):
    #根据地面站的经纬度，计算其在ECEF坐标系下的位置
    lat, lon = math.radians(lat_deg), math.radians(lon_deg)
    cl, sl = math.cos(lat), math.sin(lat)
    cln, sln = math.cos(lon), math.sin(lon)
    x = radius_km * cl * cln
    y = radius_km * cl * sln
    z = radius_km * sl
    return np.array([x, y, z], dtype=float)
def visible_with_mask(r_sat_ecef, r_gs_ecef, elev_mask_deg=0.0):
   #判断卫星与地面站之间是否可见（即仰角是否大于设定阈值），并返回仰角值
    los = r_sat_ecef - r_gs_ecef
    los_norm = np.linalg.norm(los)
    if los_norm <= 0:
        return False, -90.0
    rghat = r_gs_ecef / np.linalg.norm(r_gs_ecef)
    sin_el = float(np.dot(los, rghat)) / los_norm
    sin_el = max(-1.0, min(1.0, sin_el))
    elev = math.degrees(math.asin(sin_el))
    return elev >= float(elev_mask_deg), elev
def link_delays(self, u, v, has_compute, data_factor):
    #计算两个节点之间的时延（传播时延 + 传输时延）
    hop_size = L_raw_Gb * float(data_factor)   # ← 只看 data_factor
    dkm, rate = self.link_meta.get((u, v), (None, None))
    if dkm is None or rate is None or rate <= 0:
        return 0.0, 0.0, float('inf')
    prop = dkm / c_km_s
    tx   = hop_size / rate
    return prop, tx, prop + tx


#卫星网络环境
class FixedGridSatelliteNetwork:
    def __init__(self, grid_size=10):
        self.grid_size = grid_size # 网格大小
        self.num_sats = grid_size * grid_size # 卫星总数
        # 添加地面站
        self.ground_stations = self._init_ground_stations()#初始化地面站
        self.num_ground = len(self.ground_stations)#地面站总数
        self.total_nodes = self.num_sats + self.num_ground#节点总数

        self.actions = ['up', 'right', 'down', 'left', 'compute']  # 0,1,2,3 计算

        # 构建网格邻接关系
        self.adjacency = self._build_grid_adjacency() #构建网格邻接关系
        self.link_meta = {} # 链路信息
        self.t0 = 0.0  # 静态快照，可后续扩展为随时间更新
        self.h_km = 500.0  # LEO 高度
        self.incl_deg = 53.0  # 轨道倾角
        self.P = self.grid_size  # 轨道面数
        self.S = self.grid_size  # 每轨道卫星数
        # 用真实几何坐标生成所有卫星/地面站位置
        self.r_eci, self.r_ecef = self._all_sat_positions(self.t0)#生成所有卫星位置
        self.r_gs = self._all_ground_positions(self.t0)#生成所有地面站位置
        self._rebuild_gs_links(elev_mask_deg=10.0)#构建地面站与卫星之间的可见性关系，仰角限制10度
        self._pending_compute_target = None # 待处理的计算任务目标节点

        self._pending_compute_saving = 0.0 # 待处理的计算任务保存量
        # 链路权重
        self.link_weights = self._init_link_weights()#初始化链路权重，以时延作为链路权重
        self._compute_mean_link_costs()#统计更新卫星网络中不同类型链路的平均时延，用于后续评估

        # 任务参数
        self.poisson_lambda = 0.3  # 任务到达率
        self.task_id_counter = 0#任务ID计数器
        self.active_tasks = []#当前活跃任务列表
        self.completed_tasks = []#已完成任务列表
        self._init_compute_capacity()   # 初始化计算能力
        self.compression_ratio = 0.1  # 计算后数据压缩到10%

    def link_cost(self, u, v):#链路权重
        dkm, rate = self.link_meta.get((u, v), (None, None))
        if dkm is not None and rate not in (None, 0):
            return dkm / c_km_s + L_raw_Gb / rate  # 未压缩载荷的单跳时延
        return self.link_weights.get((u, v), 5.0)
    def _init_compute_capacity(self):
        """
        为节点初始化计算能力：
        - 所有卫星：100
        - 地面站：0
        """
        # 若其他地方会用到这两个字段，也同步为 100
        self.capacity_high = 100.0
        self.capacity_low  = 100.0

        # 初始化并一次性写入
        self.compute_capacity = np.zeros(self.total_nodes, dtype=np.float32)
        self.compute_capacity[:self.num_sats] = 100.0  # 所有卫星=100
        # 地面站保持 0.0（默认）

    def _init_ground_stations(self):
        """初始化地面站（模拟主要城市位置）"""
        ground_stations = [
            {"name": "Tokyo", "lat": 35.7, "lon": 139.7},
            {"name": "Berlin", "lat": 52.5, "lon": 13.4},
            {"name": "SF", "lat": 37.8, "lon": -122.4},
            {"name": "Sydney", "lat": -33.9, "lon": 151.2},
            {"name": "Mumbai", "lat": 19.1, "lon": 72.9},
            {"name": "NYC", "lat": 40.7, "lon": -74.0},
        ]
        return ground_stations

    def _build_grid_adjacency(self):
        """构建网格邻接关系，包括地面站"""
        adjacency = {}

        # 卫星节点邻接关系
        for i in range(self.grid_size):
            for j in range(self.grid_size):
                node_id = i * self.grid_size + j
                neighbors = []

                # 上
                if i > 0:
                    neighbors.append((i - 1) * self.grid_size + j)
                # 右
                if j < self.grid_size - 1:
                    neighbors.append(i * self.grid_size + (j + 1))
                # 下
                if i < self.grid_size - 1:
                    neighbors.append((i + 1) * self.grid_size + j)
                # 左
                if j > 0:
                    neighbors.append(i * self.grid_size + (j - 1))

                adjacency[node_id] = neighbors

        # 地面站节点（连接到最近的卫星）
        for g in range(self.num_ground):
            adjacency[self.num_sats + g] = []

        return adjacency
    def _init_link_weights(self):
        # 初始化链路权重（以时延作为链路权重）
        link_weights = {}
        sat_link_list = []
        # 先写卫星↔卫星边的 meta
        for u in range(self.num_sats):
            for v in self.adjacency[u]:
                if v < self.num_sats:
                    d_km = float(np.linalg.norm(self.r_eci[u] - self.r_eci[v]))
                    self.link_meta[(u, v)] = (d_km, ISL_Ravg)

        # 对所有现存邻接边计算权重（prop + L_raw_Gb/rate）
        for u in range(self.total_nodes):
            for v in self.adjacency[u]:
                dkm, rate = self.link_meta.get((u, v), (None, None))
                if dkm is None or rate in (None, 0):
                    continue
                prop = dkm / c_km_s
                tx = L_raw_Gb / max(1e-6, rate)
                w = prop + tx
                link_weights[(u, v)] = w
                if u < self.num_sats and v < self.num_sats:
                    sat_link_list.append(w)

        self.mean_sat_link_cost = float(np.mean(sat_link_list)) if sat_link_list else 5.0
        self.delay_norm = np.median(list(link_weights.values())) if link_weights else 1.0
        if self.delay_norm <= 0:
            self.delay_norm = 1.0
        return link_weights

    def generate_tasks(self, current_time):
        """生成泊松分布的任务"""
        num_tasks = np.random.poisson(self.poisson_lambda)

        for _ in range(num_tasks):
            # 随机选择源和目的地面站
            g_src = np.random.randint(0, self.num_ground)
            g_dst = np.random.randint(0, self.num_ground)
            while g_dst == g_src and self.num_ground > 1:
                g_dst = np.random.randint(0, self.num_ground)

            src_node = self.num_sats + g_src
            dst_node = self.num_sats + g_dst

            # 创建任务 - 只关注路由
            task = {
                'id': self.task_id_counter,
                'gen_time': current_time,
                'src_ground': g_src,
                'dst_ground': g_dst,
                'src_node': src_node,
                'dst_node': dst_node,
                'current_node': src_node,
                'current_path': [],
                'visited_nodes': set([src_node]),
                'start_time': current_time,
                'completion_time': None,
                'data_size': np.random.uniform(2.0, 8.0),  # 每个任务初始数据量
                'data_factor': 1.0,
            }

            self.task_id_counter += 1
            self.active_tasks.append(task)
            print(
                f"Generated task {task['id']}: {self.ground_stations[g_src]['name']} -> {self.ground_stations[g_dst]['name']}")

    def process_tasks_with_dqn(self, current_time, agent):
        """使用DQN智能体处理任务路由（含按需计算与压缩以最小化总时延）。"""
        completed_this_step = []# 用于保存已完成的任务

        for task in self.active_tasks[:]:
            # 初始化计算相关
            if 'compute_node' not in task:  # 计算节点
                task['compute_node'] = None
            if 'compute_target' not in task:  # 计算目标
                task['compute_target'] = None
            if 'data_factor' not in task or task['data_factor'] is None:  # 数据压缩因子
                task['data_factor'] = 1.0
            if 'has_compute' not in task or task['has_compute'] is None:
                task['has_compute'] = False

            if 'compute_latency' not in task or task['compute_latency'] is None:
                task['compute_latency'] = 0.0
            if 'tx_latency' not in task or task['tx_latency'] is None:
                task['tx_latency'] = 0.0
            if 'prop_latency' not in task or task['prop_latency'] is None:
                task['prop_latency'] = 0.0

            current_node = task['current_node']

            # 已达目标：直接结算
            if current_node == task['dst_node']:
                task['completion_time'] = current_time
                completed_this_step.append(task)
                self.active_tasks.remove(task)
                total = task['prop_latency'] + task['tx_latency'] + task['compute_latency']
                print(f"Task {task['id']}: completed! Path length: {len(task['current_path'])} | "
                      f"prop={task['prop_latency']:.2f}, tx={task['tx_latency']:.2f}, "
                      f"comp={task['compute_latency']:.2f}, total={total:.2f}")

                continue

            # 选择动作（state 带 has_compute & data_factor）
            state = self.get_state(current_node, task['dst_node'], task['visited_nodes'],
                                   len(task['current_path']),
                                   has_compute=task['has_compute'],
                                   data_factor=task['data_factor'])
            valid = _valid_actions(self, current_node, task['has_compute'], task['data_factor'])
            action = agent.act(state, training=False, valid=valid)


            old_node = task['current_node']
            old_has = task['has_compute']
            old_df = task['data_factor']
            # 环境步进
            (next_state, reward, done, next_node, new_visited,
             has_compute, compute_node, comp_lat_step, link_lat_step, data_factor) = self.step(
                current_node, action, task['dst_node'], task['visited_nodes'], len(task['current_path']),
                has_compute=task['has_compute'],
                compute_node=task['compute_node'],
                data_factor=task['data_factor'])


            # 更新任务状态 & 真实时延累计
            task['current_node'] = next_node
            task['visited_nodes'] = new_visited
            task['current_path'].append(next_node)

            # —— 用老状态 + 新节点拆分本步传播/传输 ——  (新增/替换)
            if (old_node, next_node) in self.link_meta and next_node != old_node:
                prop_s, tx_s, _ = link_delays(self, old_node, next_node, old_has, old_df)
                task['prop_latency'] += prop_s
                task['tx_latency'] += tx_s
            # 否则：没移动（比如 action=4 就地计算）/或动态断链，就不加链路时延

            # —— 计算时延累计（只在真的发生计算时） ——  (保留，但确保只用 comp_lat_step)
            if comp_lat_step > 0 and has_compute:
                task['compute_latency'] += comp_lat_step
                task['compute_node'] = compute_node

            # 更新压缩状态
            task['data_factor'] = data_factor
            task['has_compute'] = has_compute

            # 循环检测
            if len(task['current_path']) > 100:
                print(f"Task {task['id']} failed: path too long")
                self.active_tasks.remove(task)
            elif len(task['current_path']) >= 8 and len(set(task['current_path'][-6:])) <= 2:
                print(f"Task {task['id']} failed: oscillation detected")
                self.active_tasks.remove(task)

        self.completed_tasks.extend(completed_this_step)
        return completed_this_step

    def get_state(self, current_node, destination_node, visited_nodes=None, step_count=0,
                  has_compute=False, data_factor=1.0):
        """状态表示 - 节点类型/相对方向/邻居链路/算力/是否已算/数据量系数 共21维"""

        current_is_ground = 1.0 if current_node >= self.num_sats else 0.0
        dest_is_ground = 1.0 if destination_node >= self.num_sats else 0.0

        # 位置（地面站用其相连卫星的位置）
        current_i, current_j = self._get_grid_position(current_node)
        dest_i, dest_j = self._get_grid_position(destination_node)

        # 相对位置信息
        rel_i = (dest_i - current_i) / self.grid_size
        rel_j = (dest_j - current_j) / self.grid_size

        # 邻居链路质量（归一化）
        neighbor_weights = []
        for nb in self.adjacency[current_node]:
            _, _, step_cost = link_delays(self, current_node, nb, has_compute, data_factor)
            if not np.isfinite(step_cost):
                step_cost = 10.0  # 一个大的兜底
            neighbor_weights.append(step_cost / self.delay_norm)
        while len(neighbor_weights) < 4:
            neighbor_weights.append(2.0)

        # 历史与步数（recent_penalty 设为0，避免恒为1的噪声）
        recent_penalty = 0.0
        step_penalty = min(step_count / 30.0, 1.0)

        # 方向偏好,朝目标前进的提示特征
        direction_preference = [0.0] * 4
        if dest_i > current_i:#目的地在当前节点下方，将偏好设置为向下
            direction_preference[2] = 1.0
        elif dest_i < current_i:
            direction_preference[0] = 1.0
        if dest_j > current_j:
            direction_preference[1] = 1.0
        elif dest_j < current_j:
            direction_preference[3] = 1.0

       # 算力、是否已算、数据量系数
        if hasattr(self, "compute_capacity") and 0 <= current_node < len(self.compute_capacity):
            cur_compute_capacity = float(self.compute_capacity[current_node])
        else:
            cur_compute_capacity = 0.0

        # capacity_high 可能在动态环境中被重新设置；若不存在，则用卫星最大算力兜底
        if hasattr(self, "capacity_high"):
            cap_base = float(self.capacity_high)
        elif hasattr(self, "compute_capacity") and len(self.compute_capacity) > 0:
            cap_base = float(np.max(self.compute_capacity[:self.num_sats]))
        else:
            cap_base = 1.0

        cap_base = max(1e-6, cap_base)

        # 归一化当前节点算力，地面站一般为0
        capacity_norm = cur_compute_capacity / cap_base

        has_compute_selected = 1.0 if has_compute else 0.0
        data_factor_norm = float(data_factor)

        # 21 维
        state = np.array([
            current_i / self.grid_size,
            current_j / self.grid_size,
            dest_i / self.grid_size,
            dest_j / self.grid_size,
            rel_i,
            rel_j,
            recent_penalty,
            step_penalty,
            neighbor_weights[0],
            neighbor_weights[1],
            neighbor_weights[2],
            neighbor_weights[3],
            direction_preference[0],
            direction_preference[1],
            direction_preference[2],
            direction_preference[3],
            current_is_ground,
            dest_is_ground,
            capacity_norm,  # 19
            has_compute_selected,  # 20
            data_factor_norm  # 21
        ], dtype=np.float32)

        return state

    def step(self, current_node, action, destination_node, visited_nodes=None, step_count=0,
             has_compute=False, compute_node=None, data_factor=1.0):
        """
        动作：0上/1右/2下/3左/4选择计算。
        - 计算动作(4)：仅在“确实更省时”时触发本地计算或预约到目标节点计算；否则给轻微正奖励鼓励探索（不移动）。
        - 传输时延按 (链路真实时延 * data_factor) 计入奖励。
        - 奖励：与原尺度兼容，链路扣 (link/5)，计算扣 (comp/5)，加入“进度势能奖励”和“回退惩罚”稳定策略。
        返回：
          next_state, reward, done, new_node, new_visited, has_compute, compute_node,
          comp_lat_step, link_lat_step, data_factor
        """
        import numpy as np

        if visited_nodes is None:
            visited_nodes = set()

        neighbors = self.adjacency[current_node]
        reward = -1.0  # 基础步惩罚
        comp_lat_step = 0.0
        link_lat_step = 0.0

        # —— 读取上一/上上步的节点（用于检测 A↔B 震荡）——
        prev1 = getattr(self, "_prev_node", None)  # 上一步所在节点（通常等于 current_node）
        prev2 = getattr(self, "_prev2_node", None)  # 上上步所在节点
        backtrack_penalty = 2.0  # 立即回退强惩罚（可调 1.0~3.0）

        # ====================== 计算动作（不移动） ======================
        if action == 4:
            new_node = current_node
            can_compute_here = (not has_compute) and (current_node < self.num_sats) and \
                               (self.compute_capacity[current_node] > 0)

            # 估计最优计算点
            best_node, best_time, T_no = self.pick_best_compute_node(
                current_node, destination_node, data_factor, k_hop=2, topk=5
            )

            if best_node is not None and (T_no - best_time) > 0.01:  # 降阈值到 0.01s，更容易触发计算
                if best_node == current_node and can_compute_here:
                    # —— 就地计算 ——（本步只发生计算，不移动）
                    comp_lat_step = self.compute_time_here(current_node, data_factor)
                    has_compute = True
                    compute_node = current_node
                    data_factor = float(data_factor) * float(self.compression_ratio)
                    reward -= (comp_lat_step / 5.0)
                    saving = max(0.0, T_no - best_time)
                    reward += saving / 5.0
                else:
                    # —— 预约到 best_node 去计算，并朝它走一步 ——（本步只发生传输）
                    self._pending_compute_target = int(best_node)
                    self._pending_compute_saving = max(0.0, T_no - best_time)

                    # 选一个“朝 best_node 更近”的邻居；若没有更近者，则选链路代价最小者
                    candidates = self.adjacency[current_node]

                    def md(u, v):
                        iu, ju = self._get_grid_position(u)
                        iv, jv = self._get_grid_position(v)
                        return abs(iu - iv) + abs(ju - jv)

                    closer = [n for n in candidates if md(n, best_node) < md(current_node, best_node)]
                    pick_set = closer if closer else list(candidates)

                    best_n, best_cost = None, None
                    for n in pick_set:
                        if (current_node, n) not in self.link_meta:
                            continue
                        _, _, total = link_delays(self, current_node, n, has_compute=False, data_factor=data_factor)
                        if not np.isfinite(total):
                            continue
                        if best_cost is None or total < best_cost:
                            best_cost = total
                            best_n = n

                    if best_n is not None:
                        new_node = best_n
                        link_lat_step = best_cost
                        reward -= (link_lat_step / 5.0)
                    else:
                        reward -= 0.2  # 实在走不动，轻罚
            else:
                # 计算不划算：给轻微正奖励，鼓励探索计算动作（保持不移动）
                reward += 0.1

        # ======================== 移动动作（0/1/2/3） ========================
        else:
            # 若已预约到目标计算节点，且当前恰到达：本步触发计算（不移动）
            if getattr(self, "_pending_compute_target", None) is not None \
                    and current_node == self._pending_compute_target \
                    and (not has_compute) and (current_node < self.num_sats) \
                    and (self.compute_capacity[current_node] > 0):
                comp_lat_step = self.compute_time_here(current_node, data_factor)
                has_compute = True
                compute_node = current_node
                data_factor = float(data_factor) * float(self.compression_ratio)
                reward -= (comp_lat_step / 5.0)
                saving = getattr(self, "_pending_compute_saving", 0.0) + 5.0
                reward += (saving / 5.0)
                # 清掉预约
                self._pending_compute_target = None
                # 不移动：直接返回下一状态
                next_state = self.get_state(current_node, destination_node, visited_nodes, step_count + 1,
                                            has_compute=has_compute, data_factor=data_factor)
                return (next_state, reward, False, current_node, visited_nodes,
                        has_compute, compute_node, comp_lat_step, 0.0, data_factor)

            # 地面站：直接到相连卫星
            if current_node >= self.num_sats:
                sat_neighbors = [n for n in neighbors if n < self.num_sats]
                new_node = sat_neighbors[0] if sat_neighbors else current_node
            else:
                # 四邻域移动
                if action == 0:  # 上
                    new_node = current_node - self.grid_size if current_node >= self.grid_size else current_node
                elif action == 1:  # 右
                    new_node = current_node + 1 if (current_node + 1) % self.grid_size != 0 else current_node
                elif action == 2:  # 下
                    new_node = current_node + self.grid_size if current_node < self.num_sats - self.grid_size else current_node
                elif action == 3:  # 左
                    new_node = current_node - 1 if current_node % self.grid_size != 0 else current_node
                else:
                    new_node = current_node

                # 目标若在相邻地面站，则可直接进站
                if destination_node >= self.num_sats and destination_node in neighbors:
                    new_node = destination_node

            # —— 无效移动检查 ——（仅移动动作进入这里）
            if new_node not in neighbors:
                new_node = current_node
                reward -= 2.0  # 无效移动惩罚
            else:
                if (current_node, new_node) not in self.link_meta:
                    new_node = current_node
                    reward -= 2.0
                    link_lat_step = 0.0
                else:
                    prop, tx, total = link_delays(self, current_node, new_node,
                                                  has_compute=has_compute, data_factor=data_factor)
                    if not np.isfinite(total) or total <= 0:
                        new_node = current_node
                        reward -= 2.0
                        link_lat_step = 0.0
                    else:
                        link_lat_step = total
                        reward -= (link_lat_step / 5.0)

                # —— 进度（势能）奖励：按“预计链路时间”下降量给正奖 ——
                cur_i, cur_j = self._get_grid_position(current_node)
                new_i, new_j = self._get_grid_position(new_node)
                dst_i, dst_j = self._get_grid_position(destination_node)
                old_hops = abs(cur_i - dst_i) + abs(cur_j - dst_j)
                new_hops = abs(new_i - dst_i) + abs(new_j - dst_j)
                mean_link = getattr(self, "mean_sat_link_cost", 0.6)  # 经验均值（秒）
                old_est = old_hops * mean_link * float(data_factor)
                new_est = new_hops * mean_link * float(data_factor)
                delta = old_est - new_est  # >0 表示更接近
                reward += (delta / 5.0)

            # —— 循环/原地惩罚（仅移动动作）——
            cycle_penalty = 0.0
            if new_node in visited_nodes:
                cycle_penalty += 2.0
            if new_node == current_node:
                cycle_penalty += 3.0
            reward -= cycle_penalty

            # —— 立即回退惩罚：检测 A↔B 来回（上一跳回退到上上个节点）——
            if (prev2 is not None) and (new_node == prev2):
                reward -= backtrack_penalty

        # ======================== 终止与终奖 ========================
        done = (new_node == destination_node)
        if done:
            reward += 5.0

        # 长步数惩罚（防拖延）
        if step_count > 20:
            reward -= 0.5

        # ======================== 更新访问历史/内部指针 ========================
        new_visited = visited_nodes.copy()
        new_visited.add(new_node)

        # 仅在“发生了移动”时更新 A↔B 检测指针
        if new_node != current_node:
            self._prev2_node = prev1
            self._prev_node = new_node
        # 计算动作或原地不动则不更新，保留历史用于下一步判断

        # ======================== 构造下一状态并返回 ========================
        next_state = self.get_state(new_node, destination_node, new_visited, step_count + 1,
                                    has_compute=has_compute, data_factor=data_factor)

        # （可选）奖励裁剪，若你想进一步稳一点：开启下面一行
        # reward = max(-2.0, min(2.0, reward))

        return (next_state, reward, done, new_node, new_visited,
                has_compute, compute_node, comp_lat_step, link_lat_step, data_factor)

    def _get_attached_sat(self, gs_index: int):
        """返回地面站当前绑定的卫星id；若无绑定，返回 None。"""
        # 需要 _rebuild_gs_links() 已经设置了 self.gs_attached_sat
        return getattr(self, "gs_attached_sat", {}).get(gs_index, None)

    def _nearest_sat(self, gs_index: int):
        """当地面站当前未绑定时，用最近卫星的编号仅用于'状态近似'（不给拓扑连边）。"""
        dmin, best = None, None
        # 可增加一个仰角门限过滤；此处只用距离近似提示方向
        for s in range(self.num_sats):
            d = float(np.linalg.norm(self.r_ecef[s] - self.r_gs[gs_index]))
            if dmin is None or d < dmin:
                dmin, best = d, s
        return best

    def _get_grid_position(self, node: int):
        """返回节点在网格中的(i,j)。卫星 -> 自己的格点；地面站 -> 当前绑定卫星(或最近卫星)的格点。"""
        if node < self.num_sats:
            return divmod(node, self.grid_size)
        # 地面站节点
        gs_index = node - self.num_sats
        sat = self._get_attached_sat(gs_index)
        if sat is None:
            sat = self._nearest_sat(gs_index)
        return divmod(sat, self.grid_size)

    def get_task_statistics(self):
        completed = len(self.completed_tasks)
        active = len(self.active_tasks)
        failed = len(getattr(self, "failed_tasks", []))

        finalized = completed + failed
        success_rate_finalized = completed / finalized if finalized > 0 else 0.0

        total_created = completed + failed + active
        return {
            "total": total_created,
            "completed": completed,
            "failed": failed,
            "active": active,
            "success_rate_finalized": success_rate_finalized,
            # 为兼容旧打印
            "completion_rate": success_rate_finalized
        }

    def _rebuild_gs_links(self, elev_mask_deg=10.0):
        # 1) 清空旧星地边
        for g in range(self.num_ground):
            gid = self.num_sats + g
            for nb in list(self.adjacency[gid]):
                if nb < self.num_sats and gid in self.adjacency[nb]:
                    self.adjacency[nb].remove(gid)
            self.adjacency[gid].clear()

        self.gs_attached_sat = {}

        # 2) 给每个地面站单独挑“最好的一颗卫星”
        for g in range(self.num_ground):
            gid = self.num_sats + g

            best_sid = None
            best_score = None
            best_dist = None

            # (a) 先在可见集合里选仰角最高（或你也可以改成距离最小）
            for s in range(self.num_sats):
                ok, elev = visible_with_mask(self.r_ecef[s], self.r_gs[g], elev_mask_deg)
                if not ok:
                    continue
                dist = float(np.linalg.norm(self.r_ecef[s] - self.r_gs[g]))
                score = elev  # 也可以用 score = elev - 0.001*dist

                if best_score is None or score > best_score:
                    best_score = score
                    best_sid = s
                    best_dist = dist

            # (b) 如果一个可见卫星都没有：强制连最近卫星（保证可达）
            if best_sid is None:
                dmin = None
                sid = None
                for s in range(self.num_sats):
                    dist = float(np.linalg.norm(self.r_ecef[s] - self.r_gs[g]))
                    if dmin is None or dist < dmin:
                        dmin = dist
                        sid = s
                best_sid = sid
                best_dist = dmin

            # 3) 写 adjacency（无向）
            self.gs_attached_sat[g] = best_sid
            if best_sid not in self.adjacency[gid]:
                self.adjacency[gid].append(best_sid)
            if gid not in self.adjacency[best_sid]:
                self.adjacency[best_sid].append(gid)

            # 4) 写 link_meta（上下行）
            self.link_meta[(gid, best_sid)] = (best_dist, S2G_UL_Ravg)  # UL
            self.link_meta[(best_sid, gid)] = (best_dist, S2G_Ravg)  # DL

        # 5) 更新统计量（均值链路时延、归一化因子等）
        self._compute_mean_link_costs()
        # 可选：重新计算 delay_norm（否则还用旧值，状态里邻居代价归一化会偏）
        weights = []
        for (u, v), (dkm, rate) in self.link_meta.items():
            if dkm is None or rate in (None, 0):
                continue
            weights.append(dkm / c_km_s + L_raw_Gb / rate)
        self.delay_norm = float(np.median(weights)) if weights else 1.0
        if self.delay_norm <= 0:
            self.delay_norm = 1.0

    def _all_sat_positions(self, t_sec: float):
        """返回 (r_eci[N,3], r_ecef[N,3])，N=self.num_sats，使用 Walker 简化几何"""
        N = self.num_sats
        P, S = self.P, self.S
        assert P * S == N, "P*S 必须等于卫星总数"
        r_km = Re_km + float(self.h_km)
        incl_rad = math.radians(self.incl_deg)
        n_rad_s = math.sqrt(mu_km3_s2 / (r_km ** 3))  # 平均运动 n

        r_eci = np.zeros((N, 3), dtype=float)
        for idx in range(N):
            plane = idx // S
            slot  = idx %  S
            r_eci[idx] = sat_eci_position(plane, slot, t_sec, P, S, r_km, incl_rad, n_rad_s, F=0)

        r_ecef = eci_to_ecef(r_eci, t_sec)
        return r_eci, r_ecef

    def _all_ground_positions(self, t_sec: float):
        """把 ground_stations 中的 (lat, lon) 转为 ECEF，返回 [G,3]"""
        G = len(self.ground_stations)
        rgs = np.zeros((G, 3), dtype=float)
        for g, gs in enumerate(self.ground_stations):
            rgs[g] = ground_ecef_from_ll(gs["lat"], gs["lon"], radius_km=Re_km)
        # 如果你要把地球自转对地面站经度推进也算进去，可在这里按 t_sec 调整 lon；
        # 本简化版本把地面站固定在 ECEF 框架即可。
        return rgs

    def compute_time_here(self, node: int, data_factor: float) -> float:
        cur_data_gb = L_raw_Gb * float(data_factor)
        cap_tops = max(1e-6, float(self.compute_capacity[node]))
        delay_s = (COMPUTE_DEMAND_TOPS_PER_GBPS * cur_data_gb) / cap_tops
        return float(delay_s)

    def est_path_time(self, node_a, node_b, data_factor):
        ia, ja = self._get_grid_position(node_a)
        ib, jb = self._get_grid_position(node_b)
        sat_hops = abs(ia - ib) + abs(ja - jb)

        df = float(data_factor)

        # ISL 段（只在卫星网里走，地—星转换不算在 sat_hops 里）
        t_sat = sat_hops * self.mean_sat_link_cost * df

        # 需要的星地段（按端点类型来加）
        t_s2g = 0.0
        if node_a >= self.num_sats and node_b < self.num_sats:
            # ground -> sat：需要 UL
            t_s2g += self.mean_s2g_ul_cost * df
        elif node_a < self.num_sats and node_b >= self.num_sats:
            # sat -> ground：需要 DL
            t_s2g += self.mean_s2g_dl_cost * df
        elif node_a >= self.num_sats and node_b >= self.num_sats:
            # ground -> ground：UL + DL
            t_s2g += (self.mean_s2g_ul_cost + self.mean_s2g_dl_cost) * df

        return t_sat + t_s2g

    def pick_best_compute_node(self, current, dest, data_factor, k_hop=6, topk=20):
        """
        在 {当前节点 + k跳邻域} 的高算力卫星里，估计
        T(c) = T(current->c, 未压缩) + compute_time_here(c) + T(c->dest, 压缩后)
        并与 T(no_comp) = T(current->dest, 未压缩) 比较。
        返回: (best_node, best_time, T_no_comp)
        """
        cand = {current}
        frontier = {current}
        for _ in range(k_hop):
            new_frontier = set()
            for u in frontier:
                for v in self.adjacency.get(u, []):
                    if v < self.num_sats:  # 只考虑卫星节点
                        cand.add(v)
                        new_frontier.add(v)
            frontier = new_frontier

        # 选算力最高的 topk 个候选，减少估算量
        cand = sorted(list(cand), key=lambda x: -float(self.compute_capacity[x]))[:topk]

        best_node, best_time = None, None
        for c in cand:
            t1 = self.est_path_time(current, c, data_factor)  # 先到 c（未压缩）
            t2 = self.compute_time_here(c, data_factor)  # 在 c 计算
            t3 = self.est_path_time(c, dest, data_factor * self.compression_ratio)  # 压缩后到终点
            T = t1 + t2 + t3
            if (best_time is None) or (T < best_time):
                best_time, best_node = T, c

        T_no = self.est_path_time(current, dest, data_factor)
        return best_node, best_time, T_no

    def _compute_mean_link_costs(self):
        sat_costs, ul_costs, dl_costs = [], [], []
        for (u, v), (dkm, rate) in self.link_meta.items():
            if dkm is None or rate in (None, 0):
                continue
            prop = dkm / c_km_s
            tx = L_raw_Gb / rate  # 估计用“未压缩”的数据量
            total = prop + tx
            if u < self.num_sats and v < self.num_sats:
                sat_costs.append(total)
            elif u >= self.num_sats and v < self.num_sats:
                # ground -> sat  (UL)
                ul_costs.append(total)
            elif u < self.num_sats and v >= self.num_sats:
                # sat -> ground  (DL)
                dl_costs.append(total)

        # 没数据时兜底
        self.mean_sat_link_cost = float(np.mean(sat_costs)) if sat_costs else 0.5
        self.mean_s2g_ul_cost = float(np.mean(ul_costs)) if ul_costs else 2.5
        self.mean_s2g_dl_cost = float(np.mean(dl_costs)) if dl_costs else 2.5

# ====== module-level valid-actions helper ======
def _valid_actions(env, u, has_compute, data_factor, prev2=None):
    val = []
    neighs = env.adjacency.get(u, [])
    link_meta = getattr(env, "link_meta", {})

    # 地面站：保持原逻辑
    if u >= env.num_sats:
        sat_nei = [v for v in neighs if v < env.num_sats and (u, v) in link_meta]
        return [0] if sat_nei else [0]

    def ok(v):
        return (v in neighs) and ((u, v) in link_meta)

    g = env.grid_size

    # 先列出候选 (action, next_node)
    cand = []
    if u >= g and ok(u - g): cand.append((0, u - g))
    if (u + 1) % g != 0 and ok(u + 1): cand.append((1, u + 1))
    if u < env.num_sats - g and ok(u + g): cand.append((2, u + g))
    if u % g != 0 and ok(u - 1): cand.append((3, u - 1))

    # ✅ 屏蔽“立即回退到 prev2”
    for a, v in cand:
        if prev2 is not None and v == prev2:
            continue
        val.append(a)

    # 计算动作
    has_cap = (u < env.num_sats) and (getattr(env, "compute_capacity", [0]*env.num_sats)[u] > 0)
    if (not has_compute) and has_cap and (data_factor > 0.6):
        val.append(4)

    # 兜底：至少返回一个移动动作（别只剩 compute 或空）
    if not val:
        if cand:
            val = [cand[0][0]]
        else:
            val = [0]
    return val


# ==============================
# 2. DDQN网络结构 - 21维输入，5个动作
# ==============================
class FixedQNet(nn.Module):
    def __init__(self, state_size, action_size):
        super(FixedQNet, self).__init__()
        self.fc1 = nn.Linear(state_size, 256)#全连接层
        self.fc2 = nn.Linear(256, 128)#全连接层
        self.fc3 = nn.Linear(128, 64)#输出层
        self.fc4 = nn.Linear(64, action_size)
        self.relu = nn.ReLU()


    def forward(self, x):
        x = self.relu(self.fc1(x))#第一层激活函数
        x = self.relu(self.fc2(x))
        x = self.relu(self.fc3(x))
        return self.fc4(x)

# ==============================
# 3. Double DQN 智能体
#   - 仅区别在 replay() 里的目标值计算：
#     a* = argmax_a Q_online(s', a)
#     target = r + gamma * Q_target(s', a*) * (1-done)
# ==============================
class FixedDDQNAgent:
    def __init__(self,
                 state_size: int,
                 action_size: int,
                 lr: float = 5e-5,
                 gamma: float = 0.95,
                 eps_start: float = 1.0,
                 eps_min: float = 0.02,
                 eps_decay: float = 0.9998,
                 batch_size: int = 256,
                 tau: float = 0.005,
                 comp_oversample_ratio: float = 0.4):
        from collections import deque

        self.state_size = state_size
        self.action_size = action_size

        self.gamma = gamma
        self.epsilon = eps_start
        self.epsilon_min = eps_min
        self.epsilon_decay = eps_decay
        self.batch_size = batch_size
        self.tau = tau
        self.comp_oversample_ratio = float(comp_oversample_ratio)

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[CTDDQN] Using device: {self.device}")

        # Q 网络（复用你工程里的 FixedQNet）
        self.q_network = FixedQNet(state_size, action_size).to(self.device)
        self.target_network = FixedQNet(state_size, action_size).to(self.device)
        self.target_network.load_state_dict(self.q_network.state_dict())
        self.optimizer = optim.Adam(self.q_network.parameters(), lr=lr)

        # 经验池：总池 + “发生过计算”的子池（用于过采样）
        self.memory = deque(maxlen=100000)
        self.memory_comp = deque(maxlen=20000)

    def update_target_network(self, hard=True):
        """hard=True: 硬同步；hard=False 且 tau 不为 None: 软更新"""
        if hard or self.tau is None:
            self.target_network.load_state_dict(self.q_network.state_dict())
        else:
            tau = float(self.tau)
            with torch.no_grad():
                for t_param, q_param in zip(self.target_network.parameters(), self.q_network.parameters()):
                    t_param.copy_(tau * q_param + (1.0 - tau) * t_param)

    def act(self, state, training: bool = True, valid=None) -> int:
        import random as pyrand
        # ε-贪心：只在合法动作中探索
        if training and pyrand.random() <= self.epsilon:
            if valid and len(valid) > 0:
                return int(pyrand.choice(valid))
            return pyrand.randrange(self.action_size)

        # 贪心：前向后掩码再 argmax（纯 torch，不依赖 numpy）
        s = torch.as_tensor(state, dtype=torch.float32, device=self.device)
        if s.dim() == 1:
            s = s.unsqueeze(0)
        with torch.no_grad():
            q = self.q_network(s)[0]      # 形状 [A]
        if valid and len(valid) > 0:
            q_masked = torch.full_like(q, -1e9)
            q_masked[valid] = q[valid]
            return int(torch.argmax(q_masked).item())
        return int(torch.argmax(q).item())

    # ---------- 写经验：把“下一步掩码”也存起来 ----------
    def remember(self, state, action, reward, next_state, done,
                 comp_flag: bool, valid_next):
        """
        comp_flag: 是否在当前转移中发生了计算（用于过采样）
        valid_next: 下一步状态下的合法动作索引列表（用于目标计算时的掩码）
        """
        self.memory.append((state, action, reward, next_state, done, valid_next))
        if comp_flag:
            self.memory_comp.append((state, action, reward, next_state, done, valid_next))

    # ---------- 软更新 ----------
    def _soft_update(self):
        with torch.no_grad():
            for t, q in zip(self.target_network.parameters(), self.q_network.parameters()):
                t.copy_(self.tau * q + (1.0 - self.tau) * t)

    # ---------- 经验回放（带掩码的一致性 Double DQN） ----------
    def replay(self) -> float:
        if len(self.memory) < self.batch_size:
            return 0.0

        import random, numpy as np

        # 计算相关样本过采样（混采）
        k = min(int(self.batch_size * self.comp_oversample_ratio), len(self.memory_comp))
        batch = (random.sample(self.memory_comp, k) if k > 0 else []) + \
                random.sample(self.memory, self.batch_size - k)

        states, actions, rewards, next_states, dones, vnext = zip(*batch)

        states      = torch.tensor(np.array(states),      dtype=torch.float32, device=self.device)
        actions     = torch.tensor(actions,               dtype=torch.long,    device=self.device)
        rewards     = torch.tensor(rewards,               dtype=torch.float32, device=self.device)
        next_states = torch.tensor(np.array(next_states), dtype=torch.float32, device=self.device)
        dones       = torch.tensor(dones,                 dtype=torch.bool,    device=self.device)

        # Q(s,a)
        q_sa = self.q_network(states).gather(1, actions.unsqueeze(1)).squeeze(1)

        # 目标：Double DQN + 掩码
        with torch.no_grad():
            qn = self.q_network(next_states)   # online(s')
            qt = self.target_network(next_states)

            # 逐样本掩码（非法动作置为 -1e9）
            qn_masked = torch.full_like(qn, -1e9)
            qt_masked = torch.full_like(qt, -1e9)
            for i, acts in enumerate(vnext):
                if acts:
                    qn_masked[i, acts] = qn[i, acts]
                    qt_masked[i, acts] = qt[i, acts]

            next_actions = torch.argmax(qn_masked, dim=1)  # online 选
            next_q = qt_masked.gather(1, next_actions.unsqueeze(1)).squeeze(1)  # target 评
            target = rewards + self.gamma * next_q * (~dones)

        loss = torch.nn.SmoothL1Loss()(q_sa, target)

        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q_network.parameters(), 1.0)
        self.optimizer.step()
        self._soft_update()

        # ε 衰减
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay

        return float(loss.item())



# ==============================
# 4. 训练过程（DDQN 版本）
#   - 状态/动作/奖励 完全复用你的 DQN 逻辑
#   - 只把 Agent 换成 FixedDDQNAgent
# ==============================
def train_fixed_ddqn(
        episodes: int = 3000,
        update_target_interval: int = 50,   # 每隔多少个 episode 硬同步一次 target
        max_steps: int = 150,               # 单个 episode 最大步数
        print_every: int = 10,              # 打印间隔
        smooth_window: int = 30,            # 趋势曲线平滑窗口（建议比你原来 20 大一点）
        grid_size: int = 10,
        seed: int = 0,
        use_tensorboard: bool = True,
        tb_logdir: str = "runs/ctddqn"
    ):
    """
    训练 CTDDQN（Double DQN + 动作掩码 + 过采样）。
    输出图片：
      - convergence_steps.png
      - convergence_return.png
      - convergence_loss.png
      - convergence_return_per_step.png
    """

    import random, numpy as np, matplotlib.pyplot as plt
    from collections import deque

    # ---------- 1) 随机种子 & 尽可能确定性 ----------
    random.seed(seed); np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        # 下面两行会让 GPU 某些算子更确定，但可能略慢
        try:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
        except Exception:
            pass
    except Exception:
        pass

    # ---------- 2) 环境与 Agent ----------
    env = FixedGridSatelliteNetwork(grid_size=grid_size)
    state_size, action_size = 21, 5
    agent = FixedDDQNAgent(state_size=state_size, action_size=action_size, tau=0.001)

    print("Starting CTDDQN training (routing + compute, masked DDQN)...")
    print(f"State size: {state_size}, Action size: {action_size}")
    print(f"Total nodes: {env.total_nodes} (Sats: {env.num_sats}, Ground: {env.num_ground})")

    # ---------- 3) TensorBoard ----------
    writer = SummaryWriter(log_dir=tb_logdir) if use_tensorboard else None

    # ---------- 4) 统计工具：nan-safe 滑动平均 ----------
    def moving_average_nan(x, w):
        x = np.asarray(x, dtype=np.float64)
        w = max(1, int(w))
        out = np.full_like(x, np.nan, dtype=np.float64)

        last = np.nan
        for i in range(len(x)):
            lo = max(0, i - w + 1)
            window = x[lo:i + 1]
            m = np.nanmean(window) if np.isfinite(window).any() else np.nan
            if np.isfinite(m):
                last = m
                out[i] = m
            else:
                # 窗口全 NaN：用上一次有效值（没有就保持 NaN）
                out[i] = last
        return out

    ep_returns, ep_steps, ep_losses, ep_eps = [], [], [], []
    upd_losses = []
    upd_steps  = []   # x轴：更新次数(1,2,3,...)
    global_upd = 0
    success_history = deque(maxlen=100)

    # ---------- 5) 训练主循环 ----------
    for episode in range(episodes):
        # 清理跨 episode 的环境内部标记
        env._pending_compute_target = None
        env._pending_compute_saving = 0.0
        env._prev_node = None
        env._prev2_node = None

        # ✅ 正确的“硬同步 target 网络”（你原来误调用了 _soft_update）
        #if episode % update_target_interval == 0:
            #agent.update_target_network(hard=True)
        if episode == 0:
            agent.update_target_network(hard=True)  # 只在开头对齐一次

        # 任务采样：0.5 G2G / 0.25 S2G / 0.25 G2S
        r = random.random()
        if r < 0.5:
            g1 = random.randint(0, env.num_ground-1)
            g2 = random.randint(0, env.num_ground-1)
            while g2 == g1 and env.num_ground > 1:
                g2 = random.randint(0, env.num_ground-1)
            start_node, end_node = env.num_sats + g1, env.num_sats + g2
        elif r < 0.75:
            start_node = random.randint(0, env.num_sats-1)
            g2 = random.randint(0, env.num_ground-1)
            end_node  = env.num_sats + g2
        else:
            g1 = random.randint(0, env.num_ground-1)
            start_node, end_node = env.num_sats + g1, random.randint(0, env.num_sats-1)

        cur = start_node
        visited = {start_node}
        has_compute = False
        compute_node = None
        data_factor = 1.0

        state = env.get_state(cur, end_node, visited, 0,
                              has_compute=has_compute, data_factor=data_factor)

        total_reward = 0.0
        total_loss = 0.0
        n_updates = 0
        steps = 0
        success = False

        while steps < max_steps and not success:
            prev2 = getattr(env, "_prev2_node", None)
            valid = _valid_actions(env, cur, has_compute, data_factor, prev2=prev2)
            action = agent.act(state, training=True, valid=valid)

            (next_state, reward, done, cur, visited,
             has_compute, compute_node, comp_lat_step, link_lat_step, data_factor) = env.step(
                cur, action, end_node, visited, steps,
                has_compute=has_compute, compute_node=compute_node, data_factor=data_factor
            )

            comp_flag = (comp_lat_step > 0.0)
            prev2_next = getattr(env, "_prev2_node", None)
            valid_next = _valid_actions(env, cur, has_compute, data_factor, prev2=prev2_next)

            agent.remember(state, action, reward, next_state, done, comp_flag, valid_next)

            state = next_state
            total_reward += float(reward)
            steps += 1

            if len(agent.memory) >= agent.batch_size:
                loss_val = agent.replay()
                global_upd += 1
                upd_losses.append(float(loss_val))
                upd_steps.append(global_upd)

                if loss_val is not None and np.isfinite(loss_val):
                    total_loss += float(loss_val)
                    n_updates += 1
            
                    # ✅ 关键：更新级别的 loss 轨迹
                    global_upd += 1
                    upd_losses.append(float(loss_val))
                    upd_steps.append(global_upd)

                    # （可选）TensorBoard 也按 update 记
                    if writer is not None:
                        writer.add_scalar("train/loss_update", float(loss_val), global_upd)
            

            if done:
                success = (cur == end_node)
                break

        # episode 统计
        success_history.append(1 if success else 0)
        ep_returns.append(total_reward)
        ep_steps.append(steps)
        ep_losses.append((total_loss / n_updates) if n_updates > 0 else float("nan"))
        ep_eps.append(agent.epsilon)

        # TensorBoard 写入
        if writer is not None:
            ep_idx = episode + 1
            writer.add_scalar("train/return", ep_returns[-1], ep_idx)
            writer.add_scalar("train/steps", ep_steps[-1], ep_idx)
            if np.isfinite(ep_losses[-1]):
                writer.add_scalar("train/loss", ep_losses[-1], ep_idx)
            writer.add_scalar("train/epsilon", ep_eps[-1], ep_idx)
            writer.add_scalar("train/success_rate_100", float(np.mean(success_history)), ep_idx)

        if (episode + 1) % print_every == 0 or episode == 0:
            succ_rate = float(np.mean(success_history)) if success_history else 0.0
            print(f"[CTDDQN] Ep {episode+1:4d}/{episodes} | "
                  f"Return {ep_returns[-1]:7.2f} | Steps {steps:3d} | "
                  f"Loss {ep_losses[-1]:.4f} | eps {ep_eps[-1]:.3f} | "
                  f"Succ(100) {succ_rate:.3f}")

    if writer is not None:
        writer.close()

    # ---------- 6) 训练结束：可视化（修复 x 轴长度 + 新增 loss 图） ----------
    try:
        x = np.arange(1, episodes + 1)

        # (1) Steps
        plt.figure(figsize=(8, 6))
        plt.plot(x, ep_steps, linewidth=0.7, label="Steps/Episode")
        plt.plot(x, moving_average_nan(ep_steps, smooth_window), linewidth=1.8, label=f"MA({smooth_window})")
        plt.xlabel("Episodes"); plt.ylabel("Steps")
        plt.grid(True, alpha=0.3); plt.legend()
        plt.tight_layout(); plt.savefig("convergence_steps2.png", dpi=500)
        print("已保存：convergence_steps.png")

        # (2) Return
        plt.figure(figsize=(8, 6))
        plt.plot(x, ep_returns, linewidth=0.7, label="Return/Episode")
        plt.plot(x, moving_average_nan(ep_returns, smooth_window), linewidth=1.8, label=f"MA({smooth_window})")
        plt.xlabel("Episodes"); plt.ylabel("Return")
        plt.grid(True, alpha=0.3); plt.legend()
        plt.tight_layout(); plt.savefig("convergence_return2.png", dpi=500)
        print("已保存：convergence_return.png")

        # (3) Loss  ✅新增
        plt.figure(figsize=(8, 6))
        plt.plot(x, ep_losses, linewidth=0.7, label="Loss/Episode")
        #plt.plot(x, moving_average_nan(ep_losses, smooth_window), linewidth=1.8,label=f"MA({smooth_window})")
        plt.xlabel("训练回合"); plt.ylabel("损失")
        plt.grid(True, alpha=0.3); plt.legend()
        plt.tight_layout(); plt.savefig("convergence_loss2.png", dpi=500)
        print("已保存：convergence_loss1.png")

        # (X) Loss per Update ✅最接近论文那种“更新次数-损失值”
        plt.figure(figsize=(8, 6), dpi=500)
        plt.plot(upd_steps, upd_losses, linewidth=0.6, marker='o', markersize=1.2, alpha=0.9)
        
        w = 200
        if len(upd_losses) >= w:
            smooth = np.convolve(upd_losses, np.ones(w)/w, mode="valid")
            plt.plot(upd_steps[w-1:], smooth, linewidth=1.2, alpha=0.9)
        
        plt.xlabel("更新次数")
        plt.ylabel("损失值")
        plt.grid(True, alpha=0.25)
        plt.tight_layout()
        plt.savefig("loss_per_update.png", dpi=500)
        plt.show()
        print("已保存：loss_per_update.png")



        # (4) Return per step
        reward_per_step = []
        for rwd, st in zip(ep_returns, ep_steps):
            if st and np.isfinite(rwd):
                reward_per_step.append(rwd / float(st))
            else:
                reward_per_step.append(float("nan"))

        plt.figure(figsize=(8, 6))
        plt.plot(x, reward_per_step, linewidth=0.7, label="Return/Step")
        plt.plot(x, moving_average_nan(reward_per_step, smooth_window), linewidth=1.8, label=f"MA({smooth_window})")
        plt.xlabel("Episodes"); plt.ylabel("Return/Step")
        plt.grid(True, alpha=0.3); plt.legend()
        plt.tight_layout(); plt.savefig("convergence_return_per_step2.png", dpi=500)
        print("已保存：convergence_return_per_step.png")

    except Exception as e:
        print(f"绘图失败（不影响训练）：{e}")


    
    def plot_loss_3panels(loss_runs, out_png="loss_3panels.png"):
        """
        loss_runs: list of dict
          [
            {"steps": upd_steps1, "loss": upd_losses1, "color":"r"},
            {"steps": upd_steps2, "loss": upd_losses2, "color":"orange"},
            {"steps": upd_steps3, "loss": upd_losses3, "color":"g"},
          ]
        """
        import matplotlib.pyplot as plt
    
        fig, axes = plt.subplots(1, 3, figsize=(9.2, 2.6), dpi=300)
        for ax, run in zip(axes, loss_runs):
            ax.plot(run["steps"], run["loss"],
                    linewidth=0.6, marker='o', markersize=1.0,
                    alpha=0.9, color=run.get("color", None))
            ax.set_xlabel("更新次数")
            ax.set_ylabel("损失值")
            ax.grid(True, alpha=0.25)
    
        plt.tight_layout()
        plt.savefig(out_png)
        print(f"已保存：{out_png}")
    return agent, env, upd_steps, upd_losses


# ==============================
# 5. 测试函数
# ==============================

def test_fixed_agent(agent, env, test_episodes=10):
    print("\n=== Testing Fixed Agent (Routing + Compute, min-latency) ===")

    success_count = 0
    task_success_count = 0  # 仍然沿用你原来的统计框架

    for test_ep in range(test_episodes):
        env._pending_compute_target = None
        env._pending_compute_saving = 0.0
        env._prev_node = None
        env._prev2_node = None
        print(f"\n--- Test {test_ep + 1} ---")

        # 生成一些任务并处理（可选）
        env.generate_tasks(test_ep)
        completed_tasks = env.process_tasks_with_dqn(test_ep, agent)
        task_success_count += len(completed_tasks)

        # 随机挑一个地面站到地面站的端到端测试
        gs_start = random.randint(0, env.num_ground - 1)
        gs_end = random.randint(0, env.num_ground - 1)
        while gs_end == gs_start and env.num_ground > 1:
            gs_end = random.randint(0, env.num_ground - 1)

        start_node = env.num_sats + gs_start
        end_node = env.num_sats + gs_end

        print(f"Testing route: {env.ground_stations[gs_start]['name']} -> {env.ground_stations[gs_end]['name']}")

        current_node = start_node
        visited_nodes = {start_node}

        # 测试时同样需要“传算融合”的4个变量
        has_compute = False
        compute_node = None
        data_factor = 1.0  # 当前数据量倍率

        # 初始化状态要带 has_compute & data_factor
        state = env.get_state(current_node, end_node, visited_nodes, 0,
                              has_compute=has_compute, data_factor=data_factor)

        path = [current_node]
        steps = 0
        max_steps = 150

        # 分别累计传播/传输/计算时延
        prop_latency_sum = 0.0
        tx_latency_sum = 0.0
        comp_latency_sum = 0.0

        while steps < max_steps and current_node != end_node:
            prev2 = getattr(env, "_prev2_node", None)
            valid = _valid_actions(env, current_node, has_compute, data_factor, prev2=prev2)
            action = agent.act(state, training=False, valid=valid)
            # —— 调用 step() 前“拍照”旧状态，用于拆分本步prop/tx ——
            old_node = current_node
            old_has = has_compute
            old_df  = data_factor

            # 环境步进
            (next_state, reward, done, current_node, visited_nodes,
             has_compute, compute_node, comp_lat_step, link_lat_step, data_factor) = env.step(
                old_node, action, end_node, visited_nodes, steps,
                has_compute=old_has,
                compute_node=compute_node, data_factor=old_df
            )

            # 记录路径
            path.append(current_node)

            # —— 用“旧状态 + 新节点”拆分本步 传播/传输 （避免把 link_lat_step 当作tx再加一遍）——
            if (old_node, current_node) in env.link_meta and current_node != old_node:
                prop_s, tx_s, _ = link_delays(env, old_node, current_node, old_has, old_df)
                prop_latency_sum += prop_s
                tx_latency_sum   += tx_s

            # 计算时延：只在本步确实发生计算时累加一次
            if comp_lat_step > 0 and has_compute:
                comp_latency_sum += comp_lat_step

            state = next_state
            steps += 1

            # 循环检测（保持你原来的逻辑）
            if len(path) >= 6 and len(set(path[-4:])) == 2:
                break

            if done:
                break

        success = (current_node == end_node)
        success_count += 1 if success else 0

        print(f"Path: {path}")
        print(f"Steps: {len(path) - 1}, Success: {success}")
        total = prop_latency_sum + tx_latency_sum + comp_latency_sum
        print(f"  prop_latency={prop_latency_sum:.2f}, tx_latency={tx_latency_sum:.2f}, "
              f"comp_latency={comp_latency_sum:.2f}, total={total:.2f}")
        if not success and len(path) > 5:
            print(f"  Last 5 nodes: {path[-5:]}")

        print(f"  Tasks completed this step: {len(completed_tasks)}")

    print(f"\n=== Summary ===")
    print(f"Routing+Compute Success Rate: {success_count}/{test_episodes} = {success_count / test_episodes * 100:.1f}%")
    print(f"Task Completion Count: {task_success_count}")

    return success_count / test_episodes

# ==============================
# 6. 主程序
# ==============================


# ==============================
# 6. 多随机种子统计实验（审稿意见修改版）
# ==============================
from pathlib import Path
import json
import pandas as pd
from scipy import stats


def set_global_seed(seed: int):
    """统一设置随机种子，保证每次独立重复实验可复现。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    try:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except Exception:
        pass


def moving_average_safe(values, window: int = 30):
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return arr
    window = max(1, int(window))
    out = np.empty_like(arr, dtype=np.float64)
    for i in range(arr.size):
        lo = max(0, i - window + 1)
        segment = arr[lo:i + 1]
        valid = segment[np.isfinite(segment)]
        out[i] = np.mean(valid) if valid.size else np.nan
    return out


def calc_mean_std_ci(values, confidence: float = 0.95):
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return {
            'n': 0, 'mean': float('nan'), 'std': float('nan'),
            'ci_low': float('nan'), 'ci_high': float('nan'), 'ci_half_width': float('nan')
        }
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
    if arr.size > 1:
        alpha = 1.0 - confidence
        t_value = float(stats.t.ppf(1 - alpha / 2, df=arr.size - 1))
        half = float(t_value * std / np.sqrt(arr.size))
    else:
        half = 0.0
    return {
        'n': int(arr.size),
        'mean': mean,
        'std': std,
        'ci_low': mean - half,
        'ci_high': mean + half,
        'ci_half_width': half,
    }


def compute_convergence_episode(returns, smooth_window: int = 50, ratio: float = 0.90, patience: int = 30):
    """
    用“达到最终改进幅度的90%并持续patience轮”定义收敛回合。
    该定义比简单阈值更稳健，适合写入论文说明。
    """
    curve = moving_average_safe(returns, smooth_window)
    curve = np.asarray(curve, dtype=np.float64)
    curve = curve[np.isfinite(curve)]
    if curve.size < max(smooth_window, patience) + 5:
        return int(len(returns))

    start_ref = float(np.mean(curve[:smooth_window]))
    end_ref = float(np.mean(curve[-smooth_window:]))
    target = start_ref + ratio * (end_ref - start_ref)

    increasing = (end_ref >= start_ref)
    max_idx = len(curve) - patience + 1
    for i in range(max_idx):
        segment = curve[i:i + patience]
        if increasing:
            if np.all(segment >= target):
                return i + 1
        else:
            if np.all(segment <= target):
                return i + 1
    return int(len(returns))


def evaluate_fixed_agent_stats(agent, grid_size: int = 10, eval_episodes: int = 100, eval_seed: int = 2026):
    """固定评测流程：返回成功率、平均时延、步数等统计量。"""
    set_global_seed(eval_seed)
    env = FixedGridSatelliteNetwork(grid_size=grid_size)

    delays = []
    steps_list = []
    success_flags = []
    compute_flags = []

    for _ in range(eval_episodes):
        env._pending_compute_target = None
        env._pending_compute_saving = 0.0
        env._prev_node = None
        env._prev2_node = None

        # 与训练保持一致：0.5 G2G / 0.25 S2G / 0.25 G2S
        r = random.random()
        if r < 0.5:
            g1 = random.randint(0, env.num_ground - 1)
            g2 = random.randint(0, env.num_ground - 1)
            while g2 == g1 and env.num_ground > 1:
                g2 = random.randint(0, env.num_ground - 1)
            start_node, end_node = env.num_sats + g1, env.num_sats + g2
        elif r < 0.75:
            start_node = random.randint(0, env.num_sats - 1)
            g2 = random.randint(0, env.num_ground - 1)
            end_node = env.num_sats + g2
        else:
            g1 = random.randint(0, env.num_ground - 1)
            start_node, end_node = env.num_sats + g1, random.randint(0, env.num_sats - 1)

        current_node = start_node
        visited_nodes = {start_node}
        has_compute = False
        compute_node = None
        data_factor = 1.0
        state = env.get_state(current_node, end_node, visited_nodes, 0,
                              has_compute=has_compute, data_factor=data_factor)

        prop_latency_sum = 0.0
        tx_latency_sum = 0.0
        comp_latency_sum = 0.0
        steps = 0
        max_steps = 150

        while steps < max_steps and current_node != end_node:
            prev2 = getattr(env, '_prev2_node', None)
            valid = _valid_actions(env, current_node, has_compute, data_factor, prev2=prev2)
            action = agent.act(state, training=False, valid=valid)

            old_node = current_node
            old_has = has_compute
            old_df = data_factor

            (next_state, reward, done, current_node, visited_nodes,
             has_compute, compute_node, comp_lat_step, link_lat_step, data_factor) = env.step(
                old_node, action, end_node, visited_nodes, steps,
                has_compute=old_has, compute_node=compute_node, data_factor=old_df
            )

            if (old_node, current_node) in env.link_meta and current_node != old_node:
                prop_s, tx_s, _ = link_delays(env, old_node, current_node, old_has, old_df)
                prop_latency_sum += prop_s
                tx_latency_sum += tx_s

            if comp_lat_step > 0 and has_compute:
                comp_latency_sum += comp_lat_step

            state = next_state
            steps += 1

            if done:
                break
            if steps >= 6 and len(visited_nodes) <= 2:
                break

        success = (current_node == end_node)
        success_flags.append(1 if success else 0)
        steps_list.append(steps)
        compute_flags.append(1 if has_compute else 0)
        if success:
            delays.append(prop_latency_sum + tx_latency_sum + comp_latency_sum)

    return {
        'eval_success_rate': float(np.mean(success_flags)) if success_flags else 0.0,
        'eval_avg_delay_success': float(np.mean(delays)) if delays else float('nan'),
        'eval_std_delay_success': float(np.std(delays, ddof=1)) if len(delays) > 1 else 0.0,
        'eval_median_delay_success': float(np.median(delays)) if delays else float('nan'),
        'eval_avg_steps': float(np.mean(steps_list)) if steps_list else float('nan'),
        'eval_compute_ratio': float(np.mean(compute_flags)) if compute_flags else 0.0,
        'eval_num_success': int(np.sum(success_flags)),
        'eval_num_total': int(len(success_flags)),
    }


def train_fixed_ddqn_stats(
    episodes: int = 3000,
    max_steps: int = 150,
    print_every: int = 50,
    smooth_window: int = 30,
    grid_size: int = 10,
    seed: int = 0,
    use_tensorboard: bool = False,
    tb_logdir: str = None,
):
    """面向多随机种子统计的训练函数。"""
    set_global_seed(seed)

    env = FixedGridSatelliteNetwork(grid_size=grid_size)
    state_size, action_size = 21, 5
    agent = FixedDDQNAgent(state_size=state_size, action_size=action_size, tau=0.001)

    writer = SummaryWriter(log_dir=tb_logdir) if (use_tensorboard and tb_logdir is not None) else None

    ep_returns, ep_steps, ep_losses, ep_eps, ep_success = [], [], [], [], []
    upd_losses, upd_steps = [], []
    success_history = deque(maxlen=100)
    global_update = 0

    for episode in range(episodes):
        env._pending_compute_target = None
        env._pending_compute_saving = 0.0
        env._prev_node = None
        env._prev2_node = None

        if episode == 0:
            agent.update_target_network(hard=True)

        r = random.random()
        if r < 0.5:
            g1 = random.randint(0, env.num_ground - 1)
            g2 = random.randint(0, env.num_ground - 1)
            while g2 == g1 and env.num_ground > 1:
                g2 = random.randint(0, env.num_ground - 1)
            start_node, end_node = env.num_sats + g1, env.num_sats + g2
        elif r < 0.75:
            start_node = random.randint(0, env.num_sats - 1)
            g2 = random.randint(0, env.num_ground - 1)
            end_node = env.num_sats + g2
        else:
            g1 = random.randint(0, env.num_ground - 1)
            start_node, end_node = env.num_sats + g1, random.randint(0, env.num_sats - 1)

        cur = start_node
        visited = {start_node}
        has_compute = False
        compute_node = None
        data_factor = 1.0

        state = env.get_state(cur, end_node, visited, 0,
                              has_compute=has_compute, data_factor=data_factor)

        total_reward = 0.0
        total_loss = 0.0
        n_updates = 0
        steps = 0
        success = False

        while steps < max_steps and not success:
            prev2 = getattr(env, '_prev2_node', None)
            valid = _valid_actions(env, cur, has_compute, data_factor, prev2=prev2)
            action = agent.act(state, training=True, valid=valid)

            (next_state, reward, done, cur, visited,
             has_compute, compute_node, comp_lat_step, link_lat_step, data_factor) = env.step(
                cur, action, end_node, visited, steps,
                has_compute=has_compute, compute_node=compute_node, data_factor=data_factor
            )

            comp_flag = (comp_lat_step > 0.0)
            prev2_next = getattr(env, '_prev2_node', None)
            valid_next = _valid_actions(env, cur, has_compute, data_factor, prev2=prev2_next)
            agent.remember(state, action, reward, next_state, done, comp_flag, valid_next)

            state = next_state
            total_reward += float(reward)
            steps += 1

            if len(agent.memory) >= agent.batch_size:
                loss_val = agent.replay()
                global_update += 1
                upd_losses.append(float(loss_val))
                upd_steps.append(global_update)
                if loss_val is not None and np.isfinite(loss_val):
                    total_loss += float(loss_val)
                    n_updates += 1
                if writer is not None:
                    writer.add_scalar('train/loss_update', float(loss_val), global_update)

            if done:
                success = (cur == end_node)
                break

        success_history.append(1 if success else 0)
        ep_returns.append(total_reward)
        ep_steps.append(steps)
        ep_losses.append((total_loss / n_updates) if n_updates > 0 else float('nan'))
        ep_eps.append(agent.epsilon)
        ep_success.append(1 if success else 0)

        if writer is not None:
            idx = episode + 1
            writer.add_scalar('train/return', ep_returns[-1], idx)
            writer.add_scalar('train/steps', ep_steps[-1], idx)
            if np.isfinite(ep_losses[-1]):
                writer.add_scalar('train/loss', ep_losses[-1], idx)
            writer.add_scalar('train/epsilon', ep_eps[-1], idx)
            writer.add_scalar('train/success_rate_100', float(np.mean(success_history)), idx)

        if (episode + 1) % print_every == 0 or episode == 0:
            succ_rate = float(np.mean(success_history)) if success_history else 0.0
            print(f'[Seed {seed}] Ep {episode + 1:4d}/{episodes} | Return {ep_returns[-1]:8.3f} | '
                  f'Steps {steps:3d} | Loss {ep_losses[-1]:.5f} | eps {ep_eps[-1]:.4f} | '
                  f'Succ(100) {succ_rate:.3f}')

    if writer is not None:
        writer.close()

    history = {
        'seed': int(seed),
        'episodes': int(episodes),
        'returns': ep_returns,
        'steps': ep_steps,
        'losses': ep_losses,
        'epsilons': ep_eps,
        'episode_success': ep_success,
        'update_losses': upd_losses,
        'update_steps': upd_steps,
        'convergence_episode': int(compute_convergence_episode(ep_returns, smooth_window=smooth_window)),
        'final_return_mean_last100': float(np.mean(ep_returns[-100:])) if len(ep_returns) >= 100 else float(np.mean(ep_returns)),
        'final_return_std_last100': float(np.std(ep_returns[-100:], ddof=1)) if len(ep_returns) >= 101 else 0.0,
        'final_loss_mean_last100': float(np.nanmean(ep_losses[-100:])) if len(ep_losses) >= 100 else float(np.nanmean(ep_losses)),
        'final_success_rate_last100': float(np.mean(ep_success[-100:])) if len(ep_success) >= 100 else float(np.mean(ep_success)),
    }
    return agent, env, history


def plot_seed_loss_panels(histories, out_png='loss_3panels.png'):
    if not histories:
        return
    fig, axes = plt.subplots(1, len(histories), figsize=(3.2 * len(histories), 2.8), dpi=300)
    if len(histories) == 1:
        axes = [axes]
    for ax, hist in zip(axes, histories):
        ax.plot(hist['update_steps'], hist['update_losses'], linewidth=0.6, alpha=0.9)
        ax.set_title(f"seed={hist['seed']}")
        ax.set_xlabel('更新次数')
        ax.set_ylabel('损失值')
        ax.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(out_png, dpi=300)
    plt.close()
    print(f'已保存：{out_png}')


def plot_multiseed_curve(histories, key, ylabel, out_png, smooth_window=30, use_ci=True):
    if not histories:
        return
    series = []
    for hist in histories:
        arr = np.asarray(hist[key], dtype=np.float64)
        if key in ('returns', 'losses', 'episode_success'):
            arr = moving_average_safe(arr, smooth_window)
        series.append(arr)
    min_len = min(len(arr) for arr in series)
    data = np.vstack([arr[:min_len] for arr in series])
    mean = np.nanmean(data, axis=0)
    std = np.nanstd(data, axis=0, ddof=1) if data.shape[0] > 1 else np.zeros(min_len)
    if use_ci and data.shape[0] > 1:
        t_value = float(stats.t.ppf(0.975, df=data.shape[0] - 1))
        band = t_value * std / np.sqrt(data.shape[0])
    else:
        band = std

    x = np.arange(1, min_len + 1)
    plt.figure(figsize=(8, 6), dpi=300)
    plt.plot(x, mean, linewidth=1.8)
    plt.fill_between(x, mean - band, mean + band, alpha=0.22)
    plt.xlabel('训练回合' if key != 'update_losses' else '更新次数')
    plt.ylabel(ylabel)
    plt.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(out_png, dpi=300)
    plt.close()
    print(f'已保存：{out_png}')


def plot_final_metric_bars(df, out_png='final_metrics_errorbar.png'):
    metric_specs = [
        ('eval_avg_delay_success', '平均端到端时延'),
        ('eval_success_rate', '服务成功率'),
        ('convergence_episode', '收敛回合'),
        ('final_return_mean_last100', '后100回合平均累计奖励'),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), dpi=300)
    axes = axes.flatten()
    for ax, (col, title) in zip(axes, metric_specs):
        vals = df[col].to_numpy(dtype=np.float64)
        stats_info = calc_mean_std_ci(vals)
        ax.bar([0], [stats_info['mean']], yerr=[stats_info['ci_half_width']], capsize=8, width=0.45)
        ax.set_xticks([0])
        ax.set_xticklabels(['CTDDQN'])
        ax.set_title(title)
        ax.grid(True, axis='y', alpha=0.25)
    plt.tight_layout()
    plt.savefig(out_png, dpi=300)
    plt.close()
    print(f'已保存：{out_png}')


def save_aggregate_report(df, out_json='multiseed_summary.json'):
    report = {}
    for col in df.columns:
        if col == 'seed':
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            report[col] = calc_mean_std_ci(df[col].to_numpy(dtype=np.float64))
    Path(out_json).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'已保存：{out_json}')
    return report


def run_multiseed_ctddqn(
    seeds=(0, 1, 2, 3, 4),
    episodes: int = 3000,
    grid_size: int = 10,
    eval_episodes: int = 100,
    out_dir: str = 'ctddqn_multiseed_results',
    use_tensorboard: bool = False,
):
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    histories = []
    rows = []

    for seed in seeds:
        print('\n' + '=' * 80)
        print(f'开始独立重复实验：seed={seed}')
        print('=' * 80)

        agent, env, history = train_fixed_ddqn_stats(
            episodes=episodes,
            grid_size=grid_size,
            seed=seed,
            use_tensorboard=use_tensorboard,
            tb_logdir=str(out_path / f'runs_seed{seed}') if use_tensorboard else None,
        )
        eval_metrics = evaluate_fixed_agent_stats(
            agent,
            grid_size=grid_size,
            eval_episodes=eval_episodes,
            eval_seed=10000 + int(seed),
        )
        history.update(eval_metrics)
        histories.append(history)

        row = {
            'seed': int(seed),
            'convergence_episode': history['convergence_episode'],
            'final_return_mean_last100': history['final_return_mean_last100'],
            'final_return_std_last100': history['final_return_std_last100'],
            'final_loss_mean_last100': history['final_loss_mean_last100'],
            'final_success_rate_last100': history['final_success_rate_last100'],
            'eval_success_rate': history['eval_success_rate'],
            'eval_avg_delay_success': history['eval_avg_delay_success'],
            'eval_std_delay_success': history['eval_std_delay_success'],
            'eval_median_delay_success': history['eval_median_delay_success'],
            'eval_avg_steps': history['eval_avg_steps'],
            'eval_compute_ratio': history['eval_compute_ratio'],
            'eval_num_success': history['eval_num_success'],
            'eval_num_total': history['eval_num_total'],
        }
        rows.append(row)

        # 保存每个 seed 的模型与历史
        torch.save({
            'model_state_dict': agent.q_network.state_dict(),
            'optimizer_state_dict': agent.optimizer.state_dict(),
            'epsilon': agent.epsilon,
            'history': history,
        }, out_path / f'ctddqn_seed{seed}.pth')
        Path(out_path / f'history_seed{seed}.json').write_text(
            json.dumps(history, ensure_ascii=False, indent=2), encoding='utf-8'
        )

    df = pd.DataFrame(rows)
    csv_path = out_path / 'multiseed_metrics.csv'
    df.to_csv(csv_path, index=False, encoding='utf-8-sig')
    print(f'已保存：{csv_path}')

    plot_seed_loss_panels(histories, out_png=str(out_path / 'loss_3panels.png'))
    plot_multiseed_curve(histories, 'returns', '累计奖励（均值±95%CI）', str(out_path / 'return_mean_ci.png'))
    plot_multiseed_curve(histories, 'losses', 'TD损失（均值±95%CI）', str(out_path / 'loss_mean_ci.png'))
    plot_multiseed_curve(histories, 'episode_success', '训练成功率（均值±95%CI）', str(out_path / 'success_mean_ci.png'))
    plot_final_metric_bars(df, out_png=str(out_path / 'final_metrics_errorbar.png'))
    report = save_aggregate_report(df, out_json=str(out_path / 'multiseed_summary.json'))

    # 方便论文直接引用的一段控制台摘要
    print('\n多随机种子统计结果摘要：')
    for key in ['eval_avg_delay_success', 'eval_success_rate', 'convergence_episode', 'final_return_mean_last100']:
        info = report[key]
        print(f"{key}: mean={info['mean']:.6f}, std={info['std']:.6f}, "
              f"95%CI=[{info['ci_low']:.6f}, {info['ci_high']:.6f}]")

    return histories, df, report


def welch_ttest_from_arrays(name_a, values_a, name_b, values_b):
    """若后续拿到基线算法结果，可直接做显著性检验。"""
    a = np.asarray(values_a, dtype=np.float64)
    b = np.asarray(values_b, dtype=np.float64)
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    if a.size < 2 or b.size < 2:
        return {
            'group_a': name_a, 'group_b': name_b,
            't_stat': float('nan'), 'p_value': float('nan'),
            'note': '样本数不足，无法进行 Welch t 检验'
        }
    t_stat, p_value = stats.ttest_ind(a, b, equal_var=False)
    return {
        'group_a': name_a,
        'group_b': name_b,
        't_stat': float(t_stat),
        'p_value': float(p_value),
        'note': 'Welch t-test',
    }


if __name__ == '__main__':
    # 建议正式论文使用 5 个独立种子；若算力允许，可扩展到 10 个。
    histories, metrics_df, report = run_multiseed_ctddqn(
        seeds=(0, 1, 2, 3, 4),
        episodes=3000,
        grid_size=10,
        eval_episodes=100,
        out_dir='ctddqn_multiseed_results',
        use_tensorboard=False,
    )
