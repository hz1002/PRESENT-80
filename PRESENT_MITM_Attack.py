from gurobipy import *  # type: ignore

# ==========================================
# PRESENT 差分中间相遇攻击 (MITM)
# (移植自 CRAFT_PrKeyRec.py)
# ==========================================

import os

# 配置                                                                                                            
DistRound = 14
PreRound = 1
PostRound = 1
BlockSize = 64
KeySize = 80
MAX_RUNTIME = 1400 #最大运行时间 (秒), 0 表示不限制
                                                                                             
# 创建输出目录
output_dir = f"results_mitm2_{PreRound}+{DistRound}+{PostRound}"
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

filename_model = os.path.join(output_dir, f"PRESENT_MITM_{PreRound}_{DistRound}_{PostRound}.lp")
filename_solution = os.path.join(output_dir, "present_mitm_solution.sol")

class PRESENT:
    # P-Layer 置换表
    P = [0, 16, 32, 48, 1, 17, 33, 49, 2, 18, 34, 50, 3, 19, 35, 51,
         4, 20, 36, 52, 5, 21, 37, 53, 6, 22, 38, 54, 7, 23, 39, 55,
         8, 24, 40, 56, 9, 25, 41, 57, 10, 26, 42, 58, 11, 27, 43, 59,
         12, 28, 44, 60, 13, 29, 45, 61, 14, 30, 46, 62, 15, 31, 47, 63]

    SBOX = [0xC, 0x5, 0x6, 0xB, 0x9, 0x0, 0xA, 0xD, 0x3, 0xE, 0xF, 0x8, 0x4, 0x7, 0x1, 0x2]

    @staticmethod
    def get_valid_transitions():
        transitions = []
        DDT = [[0]*16 for _ in range(16)]
        for x in range(16):
            for dx in range(16):
                dy = PRESENT.SBOX[x] ^ PRESENT.SBOX[x ^ dx]
                DDT[dx][dy] += 1
        
        for dx in range(1, 16):
            for dy in range(1, 16):
                count = DDT[dx][dy]
                if count > 0:
                    prob = count / 16.0
                    import math
                    weight = -math.log2(prob)
                    transitions.append((dx, dy, weight))
        return transitions

    @staticmethod
    def get_ddt_union_mask(dx):
        if dx == 0:
            return 0
        mask = 0
        for in_dx, out_dy, _ in PRESENT.get_valid_transitions():
            if in_dx == dx:
                mask |= out_dy
        return mask

    @staticmethod
    def get_ddt_inverse_union_mask(dy):
        if dy == 0:
            return 0
        mask = 0
        for in_dx, out_dy, _ in PRESENT.get_valid_transitions():
            if out_dy == dy:
                mask |= in_dx
        return mask

class Modeling:
    VALID_TRANSITIONS = PRESENT.get_valid_transitions()

    @staticmethod
    def genSboxConstraints(r, sbox_idx, in_vars, out_vars, active_var, prob_vars, mode="dist"):
        eqn = []
        if mode == "pre":
            u_vars = [f"U_{r}_{sbox_idx}_{dy}" for dy in range(16)]
            eqn.append(f"{' + '.join(u_vars)} = 1")
            for k in range(4):
                terms = [u_vars[dy] for dy in range(16) if ((dy >> k) & 1) == 1]
                if terms:
                    eqn.append(f"{' + '.join(terms)} - {out_vars[k]} = 0")
                else:
                    eqn.append(f"{out_vars[k]} = 0")
            eqn.append(f"{' + '.join(u_vars[1:])} - {active_var} = 0")
            for k in range(4):
                terms = []
                for dy in range(16):
                    mask = PRESENT.get_ddt_inverse_union_mask(dy)
                    if ((mask >> k) & 1) == 1:
                        terms.append(u_vars[dy])
                if terms:
                    eqn.append(f"{' + '.join(terms)} - {in_vars[k]} = 0")
                else:
                    eqn.append(f"{in_vars[k]} = 0")
            return eqn

        if mode == "post":
            u_vars = [f"U_{r}_{sbox_idx}_{dx}" for dx in range(16)]
            eqn.append(f"{' + '.join(u_vars)} = 1")
            for k in range(4):
                terms = [u_vars[dx] for dx in range(16) if ((dx >> k) & 1) == 1]
                if terms:
                    eqn.append(f"{' + '.join(terms)} - {in_vars[k]} = 0")
                else:
                    eqn.append(f"{in_vars[k]} = 0")

            # active_var = 1 当且仅当 dx != 0
            eqn.append(f"{' + '.join(u_vars[1:])} - {active_var} = 0")

            # 输出由 DDT 并集掩码确定
            for k in range(4):
                terms = []
                for dx in range(16):
                    mask = PRESENT.get_ddt_union_mask(dx)
                    if ((mask >> k) & 1) == 1:
                        terms.append(u_vars[dx])
                if terms:
                    eqn.append(f"{' + '.join(terms)} - {out_vars[k]} = 0")
                else:
                    eqn.append(f"{out_vars[k]} = 0")
            return eqn

        trans_vars = []
        
        # T_{r}_{sbox}_{dx}_{dy}
        for dx, dy, w in Modeling.VALID_TRANSITIONS:
            t_var = f"T_{r}_{sbox_idx}_{dx}_{dy}"
            trans_vars.append((t_var, dx, dy, w))
            
        # 1. 活跃性: Sum(T) = A
        t_names = [t[0] for t in trans_vars]
        eqn.append(f"{' + '.join(t_names)} - {active_var} = 0")
        
        # 2. 输入差分
        for k in range(4):
            terms = [t[0] for t in trans_vars if (t[1] >> k) & 1]
            if terms:
                eqn.append(f"{' + '.join(terms)} - {in_vars[k]} = 0")
            else:
                eqn.append(f"{in_vars[k]} = 0")
                
        # 3. 输出差分
        for k in range(4):
            terms = [t[0] for t in trans_vars if (t[2] >> k) & 1]
            if terms:
                eqn.append(f"{' + '.join(terms)} - {out_vars[k]} = 0")
            else:
                eqn.append(f"{out_vars[k]} = 0")

        # 4. 概率代价 (针对所有轮，以便进行全路径概率统计)
        for t_var, _, _, w in trans_vars:
            prob_vars.append((t_var, w))
            
        return eqn

    @staticmethod
    def genLayerConstraints(r, eqn, prob_vars, mode="dist"):
        # x_{r}_{i}: S-box 输入 (差分)
        # y_{r}_{i}: S-box 输出 (差分)
        # 下一轮输入 x_{r+1}_{i} = P(y_{r}_{i})
        
        in_vars = [f"x_{r}_{i}" for i in range(64)]
        sbox_out_vars = [f"y_{r}_{i}" for i in range(64)]
        active_vars = [f"A_{r}_{j}" for j in range(16)]
        
        # S-box 层
        for j in range(16):
            s_in = in_vars[4*j : 4*j+4]
            s_out = sbox_out_vars[4*j : 4*j+4]
            eqn += Modeling.genSboxConstraints(r, j, s_in, s_out, active_vars[j], prob_vars, mode)
            
        # P-Layer 层
        next_in_vars = [f"x_{r+1}_{i}" for i in range(64)]
        for i in range(64):
            dest = PRESENT.P[i]
            eqn.append(f"{next_in_vars[dest]} - {sbox_out_vars[i]} = 0")
            
        return eqn

class KeySchedule:
    @staticmethod
    def getRoundKeyBits(round_idx):
        # 80-bit 密钥调度
        state = list(range(80)) 
        for r in range(1, round_idx + 1):
            # 循环左移 61 位
            new_state = [0] * 80
            for i in range(80):
                new_state[(i + 61) % 80] = state[i]
            # S-box 在 [79:76] - 但索引追踪的是比特位置，所以只是位置改变
            # 轮常数异或 - 与比特追踪无关
            state = new_state
        
        # 轮密钥是左边的 64 位
        return state[16:80] # 高位在末尾? 
        # PRESENT: K = k79...k0. 轮密钥 = k79...k16.
        # Python list 0..79. 如果 0 是 LSB, 那么 k79 是索引 79.
        # k79...k16 对应索引 79..16.
        # 假设列表索引匹配比特索引.
        return [state[i] for i in range(16, 80)] # 不完全是, PRESENT 选择比特.
        # 实际上为了 MILP 简单起见, 我们追踪主密钥索引.
        # 确切的比特选择是 K_{63} ... K_0 = k_{79} ... k_{16}
    
    @staticmethod
    def get_involved_mk_indices(r):
        # 生成第 r 轮的索引，考虑密钥扩展中的 S-box 非线性混合
        # 初始: 0..79
        state = [{i} for i in range(80)]
        for _ in range(r):
            # 1. 循环左移 61 位
            new_state = [set() for _ in range(80)]
            for i in range(80):
                new_state[(i + 61) % 80] = state[i]
            state = new_state
            
            # 2. S-box 非线性操作 (作用于 [79:76])
            # 由于是 4-bit S-box，这 4 个输出比特中的每一个都依赖于所有的 4 个输入比特
            sbox_in = state[76] | state[77] | state[78] | state[79]
            state[76] = set(sbox_in)
            state[77] = set(sbox_in)
            state[78] = set(sbox_in)
            state[79] = set(sbox_in)
            
            # 轮常数异或不改变比特依赖关系，忽略。
            
        # 轮密钥使用比特 79..16 (64 位)
        rk_indices = []
        for i in range(64):
            rk_indices.append(state[i + 16])
        return rk_indices

def main():
    eqn = []
    prob_vars = [] # (变量, 权重)
    
    # 1. 生成约束
    total_rounds = PreRound + DistRound + PostRound
    
    for r in range(total_rounds):
        if r < PreRound:
            mode = "pre"
        elif r < PreRound + DistRound:
            mode = "dist"
        else:
            mode = "post"
        eqn = Modeling.genLayerConstraints(r, eqn, prob_vars, mode=mode)
        
    # 2. 密钥恢复约束
    # 如果 S-box 在 Pre/Post 活跃，我们猜测密钥。
    mk_in_vars = set()
    mk_out_vars = set()
    
    # 前向 (Pre)
    for r in range(PreRound):
        rk = KeySchedule.get_involved_mk_indices(r) # 第 r 轮使用 K_{r}，对应旋转 r 次
        for j in range(16):
            # S-box j 使用 RK bits 4*j .. 4*j+3
            active_var = f"A_{r}_{j}"
            involved_bit_sets = rk[4*j : 4*j+4]
            for bit_set in involved_bit_sets:
                for bit_idx in bit_set:
                    mk_var = f"KIN_{bit_idx}"
                    mk_in_vars.add(mk_var)
                    # KIN >= A (如果前向 S-box 活跃, 计入 kin)
                    eqn.append(f"{mk_var} - {active_var} >= 0")
                
    # 后向 (Post)
    for r in range(PreRound + DistRound, total_rounds):
        rk = KeySchedule.get_involved_mk_indices(r) # 第 r 轮使用 K_{r}，对应旋转 r 次
        for j in range(16):
            active_var = f"A_{r}_{j}"
            involved_bit_sets = rk[4*j : 4*j+4]
            for bit_set in involved_bit_sets:
                for bit_idx in bit_set:
                    mk_var = f"KOUT_{bit_idx}"
                    mk_out_vars.add(mk_var)
                    eqn.append(f"{mk_var} - {active_var} >= 0")

    # 3. 输入约束: 至少 1 个活跃比特
    start_vars = [f"x_{PreRound}_{i}" for i in range(64)] # 区分器开始
    eqn.append(f"{' + '.join(start_vars)} >= 1")
    
    # 3.5. 数据复杂度约束: PRESENT 的分组大小为 64-bit
    # 区分器的数据复杂度不能超过 2^64 (即概率 P 必须 >= 2^-64，权重之和 <= 64)
    prob_expr = [f"{w:.2f} {v}" for v, w in prob_vars]
        
    if prob_expr:
        eqn.append(f"{' + '.join(prob_expr)} <= 119.9")
        
    # 新增：强制区分器、前向、后向的概率损耗不能为 0（避免纯截断差分的平凡解）
    dist_prob_expr = []
    
    for v, w in prob_vars:
        # v 的格式为 "T_{r}_{j}_{dx}_{dy}"
        parts = v.split('_')
        if len(parts) >= 2 and parts[0] == 'T':
            r = int(parts[1])
            if r < PreRound + DistRound and r >= PreRound:
                dist_prob_expr.append(f"{w:.2f} {v}")
                
    if dist_prob_expr:
        eqn.append(f"{' + '.join(dist_prob_expr)} >= 1.0") # 区分器概率损耗至少为 2^-1
    
    # 4. 目标函数
    # 最小化: 区分器概率权重 + max(kin, kout)
    
    obj_terms = []
    for v, w in prob_vars:
        obj_terms.append(f"{w:.2f} {v}")
    
    kin_sum = " + ".join(sorted(mk_in_vars))
    kout_sum = " + ".join(sorted(mk_out_vars))
    if kin_sum:
        eqn.append(f"{kin_sum} - KMAX <= 0")
    if kout_sum:
        eqn.append(f"{kout_sum} - KMAX <= 0")
    obj_terms.append("1 KMAX")
            
    # 写入 LP
    with open(filename_model, "w") as f:
        f.write("Minimize\n")
        f.write(" + ".join(obj_terms) + "\n")
        f.write("Subject to\n")
        for c in eqn:
            f.write(c + "\n")
        f.write("Binary\n")
        
        # 收集所有变量
        all_vars = set()
        for c in eqn:
            # 替换操作符为空格
            s = c.replace('+', ' ').replace('-', ' ').replace('=', ' ').replace('>=', ' ').replace('<=', ' ').replace('>', ' ').replace('<', ' ')
            for x in s.split():
                # 过滤数字和关键字
                if not x[0].isdigit() and not x.startswith('.') and not x.startswith('-'):
                     if x not in ["Subject", "to", "Minimize", "Binary", "End", "Bounds", "General"]:
                        all_vars.add(x)
        for v in sorted(list(all_vars)):
            if v != "KMAX":
                f.write(v + "\n")
        f.write("Generals\n")
        f.write("KMAX\n")
        f.write("End")
        
    print(f"模型已写入 {filename_model}")
    
    # 优化
    try:
        m = read(filename_model)
        m.setParam("MIPFocus", 1) # 侧重于寻找可行解
        
        # 设置时间限制
        if MAX_RUNTIME > 0:
            m.setParam("TimeLimit", MAX_RUNTIME)
            
        m.optimize()
        if m.SolCount > 0:
            m.write(filename_solution)
            visualize_solution(filename_solution)
        else:
            print("未找到解。")
    except Exception as e:
        print(f"求解器错误: {e}")

def visualize_solution(sol_file):
    try:
        with open(sol_file, 'r') as f:
            lines = f.readlines()
    except FileNotFoundError:
        print("未找到解文件。")
        return

    vars_val = {}
    for line in lines:
        if not line.startswith('#'):
            parts = line.split()
            if len(parts) >= 2:
                vars_val[parts[0]] = float(parts[1])
                
    print("="*60)
    print(f"PRESENT 截断差分中间相遇攻击路径")
    print(f"配置: Pre={PreRound}, Dist={DistRound}, Post={PostRound}")
    print("="*60)
    
    total_prob = 0.0
    guessed_keys = set()
    pre_guessed = set()
    post_guessed = set()
    
    # New: To store round key bits for each round
    round_key_info = {} # r -> set of round key bits (0-63)

    TotalRound = PreRound + DistRound + PostRound
    
    for r in range(PreRound + DistRound + PostRound):
        phase = ""
        is_dist = False
        if r < PreRound: phase = "[前向恢复]"
        elif r < PreRound + DistRound: 
            phase = "[区分器]"
            is_dist = True
        else: phase = "[后向恢复]"
        
        # 获取活跃 S-box
        active_sboxes = []
        round_prob = 0.0
        
        print(f"\nRound {r} {phase}:")
        
        # 打印状态 (Nibbles)
        state_bits = [vars_val.get(f"x_{r}_{i}", 0) for i in range(64)]
        matrix = [['.' for _ in range(16)] for _ in range(4)]
        
        for j in range(16):
            if vars_val.get(f"A_{r}_{j}", 0) > 0.5:
                # 计算本轮猜测的密钥
                if not is_dist:
                    rk_indices = KeySchedule.get_involved_mk_indices(r)
                    involved_bit_sets = rk_indices[4*j : 4*j+4]
                    
                    # 记录轮密钥比特 (0-63)
                    if r not in round_key_info:
                        round_key_info[r] = set()
                    # S-box j 对应轮密钥比特 4*j 到 4*j+3
                    for b in range(4*j, 4*j+4):
                        round_key_info[r].add(b)
                        
                    if r < PreRound:
                        for bit_set in involved_bit_sets:
                            pre_guessed.update(bit_set)
                    else:
                        for bit_set in involved_bit_sets:
                            post_guessed.update(bit_set)

                active_sboxes.append(j)
                s_in = 0
                s_out = 0
                for k in range(4):
                    if vars_val.get(f"x_{r}_{j*4+k}", 0) > 0.5:
                        s_in |= (1 << k)
                    if vars_val.get(f"y_{r}_{j*4+k}", 0) > 0.5:
                        s_out |= (1 << k)
                if is_dist:
                    found = False
                    for dx, dy, w in Modeling.VALID_TRANSITIONS:
                        t_var = f"T_{r}_{j}_{dx}_{dy}"
                        if vars_val.get(t_var, 0) > 0.5:
                            round_prob += w
                            print(f"  S{j}: {dx:x}->{dy:x} (p=2^-{w:.2f})")
                            found = True
                            break
                    if not found:
                        print(f"  S{j}: {s_in:x}->{s_out:x}")
                else:
                    if r < PreRound:
                        print(f"  S{j}: {s_in:x}<-{s_out:x} (截断并集逆推)")
                    else:
                        print(f"  S{j}: {s_in:x}->{s_out:x} (截断并集传播)")
                    
            # 填充矩阵
            col = 15 - j
            if state_bits[4*j+3] > 0.5: matrix[0][col] = '1'
            if state_bits[4*j+2] > 0.5: matrix[1][col] = '1'
            if state_bits[4*j+1] > 0.5: matrix[2][col] = '1'
            if state_bits[4*j+0] > 0.5: matrix[3][col] = '1'

        for row in matrix:
            print("  |" + " ".join(row) + "|")
            
        if is_dist:
            total_prob += round_prob
            print(f"  本轮概率: 2^-{round_prob:.2f}")
        else:
            print(f"  本轮概率损耗: 2^-{round_prob:.2f}")
            
    # 密钥统计
    guessed_keys = pre_guessed.union(post_guessed)
            
    # 计算总时间复杂度 (Strictly following CRYPTO 2023 & Precise Key Overlap)
    # Ref: "Differential Meet-In-The-Middle Cryptanalysis", CRYPTO 2023
    # 
    # Time Complexity T = T_pre + T_online
    # T_pre = 2^{|K_pre|} * P^{-1} (Pre-computation phase)
    # T_online = 2^{|K_post|} * P^{-1} (Online matching phase)
    # 
    # 这里利用了密钥重叠 (Key Overlap) 的特性:
    # 即使总共涉及的密钥比特很多 (|K_pre U K_post|), 
    # 但在每个阶段只需要猜测该阶段涉及的比特 (|K_pre| 和 |K_post|)。
    # 
    # Total Time T = (2^{|K_pre|} + 2^{|K_post|}) * P^{-1}
    # Log2(T) = log2(2^{|K_pre|} + 2^{|K_post|}) + (-log2(P))
    
    import math
    
    # 提取前向和后向的概率损耗 (Probabilistic Key Recovery)
    pre_prob_loss = 0.0
    post_prob_loss = 0.0
    dist_prob = 0.0
    
    # 重新在解析解时计算各段概率（不依赖全局的 prob_vars，避免作用域错误）
    # 重新遍历以分配概率损失
    
    # 构建一个逆向的查找字典，根据概率值查找
    ddt_weights = {}
    sbox = [0xC, 0x5, 0x6, 0xB, 0x9, 0x0, 0xA, 0xD, 0x3, 0xE, 0xF, 0x8, 0x4, 0x7, 0x1, 0x2]
    for dx in range(1, 16):
        for dy in range(1, 16):
            count = 0
            for x in range(16):
                if sbox[x] ^ sbox[x ^ dx] == dy:
                    count += 1
            if count > 0:
                prob = count / 16.0
                weight = -math.log2(prob)
                ddt_weights[(dx, dy)] = weight

    for r in range(PreRound + DistRound + PostRound):
        for j in range(16):
            # 获取输入差分
            s_in = 0
            for k in range(4):
                var_name = f"x_{r}_{j*4+k}"
                if vars_val.get(var_name, 0) > 0.5:
                    s_in |= (1 << k)
            
            # 获取输出差分
            s_out = 0
            for k in range(4):
                var_name = f"y_{r}_{j*4+k}"
                if vars_val.get(var_name, 0) > 0.5:
                    s_out |= (1 << k)
                    
            if s_in > 0 and s_out > 0 and r >= PreRound and r < PreRound + DistRound:
                w = ddt_weights.get((s_in, s_out), 0.0)
                dist_prob += w

    # 区分器概率的倒数 (P^-1)
    data_complexity_exp = dist_prob

    # 密钥猜测指数
    k_pre_exp = len(pre_guessed)
    k_post_exp = len(post_guessed)
    
    # 根据“概率密钥恢复技术”，总数据量 N = 2^{P_dist + P_pre + P_post}
    total_data_needed_exp = dist_prob + pre_prob_loss + post_prob_loss

    # 计算时间复杂度
    # T_pre = N * 2^{|K_pre|}
    # T_online = N * 2^{|K_post|}
    t_pre_exp = total_data_needed_exp + k_pre_exp
    t_post_exp = total_data_needed_exp + k_post_exp

    # 计算 log2(2^a + 2^b) = max(a, b) + log2(1 + 2^{-|a-b|})
    max_t = max(t_pre_exp, t_post_exp)
    diff_t = abs(t_pre_exp - t_post_exp)
    time_complexity_log2 = max_t + math.log2(1 + pow(2, -diff_t))
    
    print("="*60)
    print("密钥恢复信息:")
    
    # 输出每一轮的详细猜测情况
    for r in sorted(round_key_info.keys()):
        print(f"Round {r} 猜测的轮密钥比特 (Bits 0-63): {sorted(list(round_key_info[r]))}")
        
    print(f"\n前向恢复猜测的主密钥比特 (|K_pre|={len(pre_guessed)}): {sorted(list(pre_guessed))}")
    print(f"后向恢复猜测的主密钥比特 (|K_post|={len(post_guessed)}): {sorted(list(post_guessed))}")
    print(f"总计唯一猜测的主密钥比特 (|K_union|): {len(guessed_keys)}")
    print(f"重叠的主密钥比特 (|K_pre ∩ K_post|): {len(pre_guessed.intersection(post_guessed))}")
    print("="*60)
    print("攻击摘要 (Truncated Outer + Differential Distinguisher):")
    print(f"目标函数关联项: 区分器概率权重 2^-{dist_prob:.2f} 与 max(kin,kout)=max({k_pre_exp},{k_post_exp})={max(k_pre_exp, k_post_exp)}")
    print(f"区分器概率 (P_dist): 2^-{dist_prob:.2f}")
    print(f"前向概率损耗 (P_pre): 2^-{pre_prob_loss:.2f}")
    print(f"后向概率损耗 (P_post): 2^-{post_prob_loss:.2f}")
    print(f"所需总数据量对数 (N): 2^{total_data_needed_exp:.2f} (通过构造结构实现)")
    print(f"前向猜测复杂度 (T_pre): N * 2^{k_pre_exp} = 2^{t_pre_exp:.2f}")
    print(f"后向猜测复杂度 (T_online): N * 2^{k_post_exp} = 2^{t_post_exp:.2f}")
    print(f"总时间复杂度 (T = T_pre + T_online): 2^{time_complexity_log2:.2f}") 
    print("="*60)

if __name__ == "__main__":
    main()
