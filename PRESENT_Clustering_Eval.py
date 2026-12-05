from gurobipy import *  # type: ignore
import math
import sys
import os

class Logger(object):
    def __init__(self, filename="log.txt"):
        self.terminal = sys.stdout
        self.log = open(filename, "w", encoding="utf-8")

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)

    def flush(self):
        pass

class PRESENT_Clustering:
    P = [0, 16, 32, 48, 1, 17, 33, 49, 2, 18, 34, 50, 3, 19, 35, 51,
         4, 20, 36, 52, 5, 21, 37, 53, 6, 22, 38, 54, 7, 23, 39, 55,
         8, 24, 40, 56, 9, 25, 41, 57, 10, 26, 42, 58, 11, 27, 43, 59,
         12, 28, 44, 60, 13, 29, 45, 61, 14, 30, 46, 62, 15, 31, 47, 63]
    
    SBOX = [0xC, 0x5, 0x6, 0xB, 0x9, 0x0, 0xA, 0xD, 0x3, 0xE, 0xF, 0x8, 0x4, 0x7, 0x1, 0x2]
    
    VALID_TRANSITIONS = []

    @classmethod
    def initialize_ddt(cls):
        if cls.VALID_TRANSITIONS:
            return
        ddt = [[0]*16 for _ in range(16)]
        for dx in range(16):
            for x in range(16):
                dy = cls.SBOX[x] ^ cls.SBOX[x ^ dx]
                ddt[dx][dy] += 1
        for dx in range(1, 16):
            for dy in range(1, 16):
                if ddt[dx][dy] > 0:
                    prob = ddt[dx][dy] / 16.0
                    weight = -math.log2(prob)
                    cls.VALID_TRANSITIONS.append((dx, dy, weight))

def evaluate_clustering(rounds, input_diff, output_diff, max_gap=4.0, max_solutions=2000):
    PRESENT_Clustering.initialize_ddt()
    
    # input_diff / output_diff format: dictionary {sbox_idx: diff_val}
    # Example: {0: 0x4, 3: 0x4}
    
    model = Model("PRESENT_Clustering")
    model.setParam('OutputFlag', 1)
    
    # 启用解池 (Solution Pool) 功能
    model.setParam('PoolSearchMode', 2) # 2: 系统地搜索 N 个最优解
    model.setParam('PoolSolutions', max_solutions) # 最大保留解的数量
    model.setParam('PoolGap', max_gap) # 只保留目标函数与最优解差距在 max_gap 以内的解

    # 变量定义
    x_vars = {} # 轮输入
    y_vars = {} # S盒输出
    A_vars = {} # S盒活跃状态
    
    for r in range(rounds + 1):
        for i in range(64):
            x_vars[(r, i)] = model.addVar(vtype=GRB.BINARY, name=f"x_{r}_{i}")
        if r < rounds:
            for i in range(64):
                y_vars[(r, i)] = model.addVar(vtype=GRB.BINARY, name=f"y_{r}_{i}")
            for j in range(16):
                A_vars[(r, j)] = model.addVar(vtype=GRB.BINARY, name=f"A_{r}_{j}")
                
    prob_vars_all = []
    # T_vars
    for r in range(rounds):
        for j in range(16):
            for dx, dy, w in PRESENT_Clustering.VALID_TRANSITIONS:
                var = model.addVar(vtype=GRB.BINARY, name=f"T_{r}_{j}_{dx}_{dy}")
                prob_vars_all.append((var, w, r, j, dx, dy))
    model.update()
    
    # 约束生成
    for r in range(rounds):
        for j in range(16):
            in_v = [x_vars[(r, j*4+k)] for k in range(4)]
            out_v = [y_vars[(r, j*4+k)] for k in range(4)]
            a_v = A_vars[(r, j)]
            
            # S盒约束
            trans_vars_for_this_sbox = [t for t in prob_vars_all if t[2] == r and t[3] == j]
            
            # 活跃性
            t_names = [t[0] for t in trans_vars_for_this_sbox]
            model.addConstr(quicksum(t_names) - a_v == 0)
            
            # 输入
            for k in range(4):
                terms = [t[0] for t in trans_vars_for_this_sbox if (t[4] >> k) & 1]
                if terms:
                    model.addConstr(quicksum(terms) - in_v[k] == 0)
                else:
                    model.addConstr(in_v[k] == 0)
            # 输出
            for k in range(4):
                terms = [t[0] for t in trans_vars_for_this_sbox if (t[5] >> k) & 1]
                if terms:
                    model.addConstr(quicksum(terms) - out_v[k] == 0)
                else:
                    model.addConstr(out_v[k] == 0)

        # P层置换
        for i in range(64):
            model.addConstr(x_vars[(r+1, PRESENT_Clustering.P[i])] == y_vars[(r, i)])
            
    # 固定输入输出差分约束
    # 1. 强制所有不需要活跃的比特为 0
    in_active_bits = []
    for s_idx, val in input_diff.items():
        for k in range(4):
            if (val >> k) & 1:
                in_active_bits.append(s_idx * 4 + k)
    for i in range(64):
        if i in in_active_bits:
            model.addConstr(x_vars[(0, i)] == 1)
        else:
            model.addConstr(x_vars[(0, i)] == 0)
            
    out_active_bits = []
    for s_idx, val in output_diff.items():
        for k in range(4):
            if (val >> k) & 1:
                out_active_bits.append(s_idx * 4 + k)
    for i in range(64):
        if i in out_active_bits:
            model.addConstr(x_vars[(rounds, i)] == 1)
        else:
            model.addConstr(x_vars[(rounds, i)] == 0)
            
    # 目标函数：最小化总概率代价
    obj = LinExpr()
    for var, w, _, _, _, _ in prob_vars_all:
        obj += w * var
    model.setObjective(obj, GRB.MINIMIZE)
    
    # 求解
    model.optimize()
    
    if model.Status in [GRB.OPTIMAL, GRB.TIME_LIMIT] or model.SolCount > 0:
        nSolutions = model.SolCount
        print("="*50)
        print(f"聚类搜索完成。共找到 {nSolutions} 条有效路径 (特征)。")
        
        total_prob = 0.0
        best_prob_weight = None
        grouped_counts = {}
        
        for e in range(nSolutions):
            model.setParam(GRB.Param.SolutionNumber, e)
            obj_val = model.PoolObjVal
            
            if e == 0:
                best_prob_weight = obj_val
                
            path_prob = pow(2, -obj_val)
            total_prob += path_prob
            key = round(obj_val, 2)
            grouped_counts[key] = grouped_counts.get(key, 0) + 1
        
        print("按路径概率分组统计：")
        for k in sorted(grouped_counts.keys()):
            print(f"路径概率为 2^-{k:.2f} 的解有 {grouped_counts[k]} 个")
                
        real_prob_weight = -math.log2(total_prob)
        print("="*50)
        print(f"最优单路径特征概率: 2^-{best_prob_weight:.2f}")
        print(f"聚类后真实差分概率: 2^-{real_prob_weight:.2f}")
        print(f"概率提升幅度: 2^{best_prob_weight - real_prob_weight:.2f} 倍")
        print("="*50)

        # === 新增：最优路径可视化展示 ===
        print("\n" + "最优单路径特征可视化 (Maximum Probability Path):")
        model.setParam(GRB.Param.SolutionNumber, 0) # 切换到最优解
        
        for r in range(rounds):
            # 提取当前轮输入状态 (Hex)
            state_bits = [model.getVarByName(f"x_{r}_{i}").Xn for i in range(64)]
            state_hex = ""
            for s in range(15, -1, -1):
                val = 0
                for k in range(4):
                    if state_bits[s*4 + k] > 0.5:
                        val |= (1 << k)
                state_hex += hex(val)[2:]
            
            print(f"Round {r:2d} 输入状态: {state_hex}")
            
            # 提取当前轮活跃 S 盒的转换
            active_sboxes = []
            round_prob = 0.0
            for j in range(16):
                # 寻找该 S 盒对应的活跃 T 变量
                for var, w, row_r, col_j, dx, dy in prob_vars_all:
                    if row_r == r and col_j == j and var.Xn > 0.5:
                        active_sboxes.append((j, dx, dy, w))
                        round_prob += w
                        break
            
            for idx, dx, dy, w in active_sboxes:
                print(f"  S{idx:2d}: {dx:x} -> {dy:x} (p=2^-{w:.2f})")
            print(f"  本轮概率损耗: 2^-{round_prob:.2f}")
            print("-" * 40)
            
        # 打印最后一轮输出状态
        last_state_bits = [model.getVarByName(f"x_{rounds}_{i}").Xn for i in range(64)]
        last_state_hex = ""
        for s in range(15, -1, -1):
            val = 0
            for k in range(4):
                if last_state_bits[s*4 + k] > 0.5:
                    val |= (1 << k)
            last_state_hex += hex(val)[2:]
        print(f"最终输出状态 (Round {rounds}): {last_state_hex}")
        print("="*50)
    else:
        print("未找到解。请检查输入输出差分是否连通。")

if __name__ == "__main__":
    def _normalize_hex16(s):
        s = s.replace(" ", "").replace("_", "")
        if s.startswith("0x") or s.startswith("0X"):
            s = s[2:]
        if len(s) != 16:
            raise ValueError("DIST hex must be exactly 16 hex characters")
        return s
    # ==========================================
    # PRESENT 区分器聚类分析 (Differential Effect)
    # ==========================================

    # 配置需要聚类的区分器轮数
    DistRound = 14

    # TODO: 请将基准解中的区分器输入/输出差分填入此处
    # 格式为 16 个 Hex 字符，对应 S15 到 S0 (从左到右，高位到低位)
    DIST_IN_HEX  = "0900000000000090"  # Round 2 的输入 (S14=9, S2=9)
    DIST_OUT_HEX = "0000090000000900"  # Round 13 的输出 (S9=c, S8=c)

    # 聚类配置
    MAX_SOLUTIONS = 10000  # 收集的最大路径数
    MAX_RUNTIME = 1200    # 最大搜索时间 (秒)
    
    DIST_IN_HEX = _normalize_hex16(DIST_IN_HEX)
    DIST_OUT_HEX = _normalize_hex16(DIST_OUT_HEX)
    
    # === 新增：自动创建保存结果的目录和日志文件 ===
    output_dir = f"results_clustering_{DistRound}round"
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    log_file = os.path.join(output_dir, "clustering_result.txt")
    sys.stdout = Logger(log_file)
    
    input_diff = {}
    for i, c in enumerate(reversed(DIST_IN_HEX)):
        val = int(c, 16)
        if val != 0:
            input_diff[i] = val
            
    output_diff = {}
    for i, c in enumerate(reversed(DIST_OUT_HEX)):
        val = int(c, 16)
        if val != 0:
            output_diff[i] = val
    
    print(f"开始搜索 {DistRound} 轮区分器的聚类概率...")
    print(f"输入差分 (S盒索引: 差分值): {input_diff}")
    print(f"输出差分 (S盒索引: 差分值): {output_diff}")
    
    # max_gap: 搜索与最优解差距在 2^max_gap 以内的所有路径
    # max_solutions: 解池最大容量
    evaluate_clustering(DistRound, input_diff, output_diff, max_gap=6.0, max_solutions=MAX_SOLUTIONS)
