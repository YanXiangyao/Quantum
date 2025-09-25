import time
import re
import kaiwu as kw
import numpy as np
import networkx as nx
from kaiwu.qubo import binary, make, cim_ising_model

class CIMSolver:
    DAGschedulerName = 'graph_similarity_scheduler'
    DAGexecutorName = 'graph_similarity_executor'
    Owner = 'Yanxy'
    Email = ['yanxiangyao21@mails.ucas.ac.cn']

    def __init__(self, pump=1.5, noise=0, laps=1000, delta_time=0.1, 
                 normalization=0.9, iterations=1000):
        # 模型参数
        self.w_sim = 0.5          # 节点相似性权重系数
        self.min_sim = 0.75        # 相似性阈值
        self.distance_threshold = 3 # 拓扑距离阈值
        self.delta = 0.5           # 最终相似性计算参数
        self.alpha = 3             # 目标函数惩罚项权重
      
    # 拓扑特征提取和相似性计算
    def get_node_features(self, graph):
        #提取节点的拓扑特征：度数 + 聚类系数
        features = {}
        degrees = dict(graph.degree())
        clustering = nx.clustering(graph)
        
        for node in graph.nodes():
            features[node] = {
                'degree': degrees[node],
                'clustering': clustering.get(node, 0)
            }
        return features

    def compute_node_similarity(self, features1, features2):
        #计算节点对的拓扑相似性
        sim_degree = 1 - abs(features1['degree'] - features2['degree'])/max(
            features1['degree'], features2['degree'], 1)
        sim_cluster = 1 - abs(features1['clustering'] - features2['clustering'])
        return (sim_degree + sim_cluster) / 2

    def construct_conflict_graph(self, G1, G2):
        #构建冲突图（基于拓扑特征）
        conflict_graph = nx.Graph()
        
        # 获取节点特征
        features1 = self.get_node_features(G1)
        features2 = self.get_node_features(G2)
        
        # 计算拓扑距离矩阵（最短路径长度）
        all_pairs_shortest_path_G1 = dict(nx.shortest_path_length(G1, weight='weight'))
        all_pairs_shortest_path_G2 = dict(nx.shortest_path_length(G2, weight='weight'))
        
        # 添加可行节点对
        for u in G1.nodes():
            for v in G2.nodes():
                similarity = self.compute_node_similarity(features1[u], features2[v])
                if similarity >= self.min_sim:
                    conflict_graph.add_node((u, v), weight=similarity)
        
        # 添加冲突边（拓扑结构不一致）
        nodes = list(conflict_graph.nodes())
        for i in range(len(nodes)):
            (u1, v1) = nodes[i]
            for j in range(i+1, len(nodes)):
                (u2, v2) = nodes[j]
                
               # 从预计算的字典中获取G1中u1到u2的距离，如果不可达则为inf
                dist_G1 = all_pairs_shortest_path_G1[u1].get(u2, float('inf'))
               # 从预计算的字典中获取G2中v1到v2的距离，如果不可达则为inf
                dist_G2 = all_pairs_shortest_path_G2[v1].get(v2, float('inf'))
                
                distance_diff = abs(dist_G1 - dist_G2)

                if distance_diff > self.distance_threshold:
                    conflict_graph.add_edge(nodes[i], nodes[j], weight=1)
        
        return conflict_graph

    def prepare_model(self, G1, G2):
        #准备QUBO模型
        self.conflict_graph = self.construct_conflict_graph(G1, G2)
        nodes = list(self.conflict_graph.nodes())
        
        # 变量定义
        self.z_set = {n: kw.qubo.Binary(f'z_{n}') for n in nodes}
        
        # 目标函数：最大化权重，最小化冲突
        vertices = kw.qubo.quicksum(
            list(self.z_set[n] * self.conflict_graph.nodes[n]['weight'] for n in nodes))
        edges = kw.qubo.quicksum(
            list(self.z_set[i] * self.z_set[j] * self.conflict_graph[i][j]['weight']
            for i, j in self.conflict_graph.edges()))
        
        self.q_obj = -vertices + self.alpha * edges
        self.q_obj = make(self.q_obj)
        
        # 准备Ising模型
        self.cim = kw.qubo.qubo_model_to_ising_model(self.q_obj)
        self.matrix = np.array(self.cim.get_ising()["ising"])  # 确保是 NumPy 数组
        return len(nodes), self.conflict_graph.number_of_edges()

    def compute_graph_similarity(self, G1, G2, sol_dict):
    # 解析 sol_dict 的键为元组 (u, v)
        matched_pairs = []
        for key, value in sol_dict.items():
            if value == 1:
            # 提取 (u, v) 部分
                u_v_str = key.split('_')[1]  # 例如：'(0, 0)' -> '(0, 0)'
                u_v_str = u_v_str.strip('()')  # 去掉括号
                u, v = map(int, u_v_str.split(','))  # 分割并转换为整数
                matched_pairs.append((u, v))
    
    # 覆盖率计算
        coverage_G1 = len({u for (u, v) in matched_pairs}) / G1.number_of_nodes()
        coverage_G2 = len({v for (u, v) in matched_pairs}) / G2.number_of_nodes()
    
    # 综合相似度
        return self.delta * max(coverage_G1, coverage_G2) + (1 - self.delta) * min(coverage_G1, coverage_G2)

    def sa_solve(self, initial_temperature=100, alpha=0.95, cutoff_temperature=1, iterations_per_t=100, size_limit=100):
    # SA 求解
        start_time = time.time()
    # 确保 self.matrix 是 NumPy 数组
        if not isinstance(self.matrix, np.ndarray):
            self.matrix = np.array(self.matrix)
    
    # 创建优化器实例
        optimizer = kw.classical.SimulatedAnnealingOptimizer(
            initial_temperature=initial_temperature,
            alpha=alpha,
            cutoff_temperature=cutoff_temperature,
            iterations_per_t=iterations_per_t,
            size_limit=size_limit
        )
    
    # 调用 solve 方法
        try:
            output = optimizer.solve(self.matrix)
        except AttributeError as e:
            print(f"Error in solve method: {e}")
            raise
    
    # 解析结果
        sol_dict, best = self.get_solutions(self.cim, self.matrix, output)
        runtime = time.time() - start_time
        print('sa_solve runtime', runtime)
        return sol_dict, best, runtime

    def tabu_solve(self, max_iter, size_limit=1):
    #TS求解
        start_time = time.time()

     # 创建优化器实例
        optimizer = kw.classical.TabuSearchOptimizer(
            max_iter=max_iter,
            size_limit=size_limit
        )
        output = optimizer.solve(self.matrix)
    
    #解析结果
        sol_dict, best = self.get_solutions(self.cim, self.matrix, output)
        runtime = time.time() - start_time
        print('tabu_solve runtime', runtime)
        return sol_dict, best, runtime
    
    def cim_solve(self):
        # 使用 CIMOptimizer 进行求解
        start_time = time.time()
        
        # 创建 CIMOptimizer 实例
        optimizer = kw.cim.CIMOptimizer(
            user_id="57314439803731970",  
            sdk_code="Xgh545OgSSXCx4uOPh1AkySi3VamfE",  
            task_name="graph_similarity_task",  
            machine_name="CPQC-550",  
            wait=True,  
            interval=1   
        )

        precision_reducer = kw.preprocess.PrecisionReducer(optimizer, precision=8)
        # 调用 solve 方法
        output = optimizer.solve(self.matrix)
        
        # 解析结果
        sol_dict, best = self.get_solutions(self.cim, self.matrix, output)
        runtime = time.time() - start_time
        print('cim_solve runtime', runtime)
        return sol_dict, best, runtime
    
    def get_solutions(self, cim, matrix, output):
        the_opt = kw.sampler.optimal_sampler(matrix, output, 0, negtail_ff=True)
        # 检查 the_opt 的格式
        if not isinstance(the_opt, tuple) or len(the_opt) != 2:
            raise ValueError("Invalid output from optimal_sampler: expected a tuple of (states, energies)")

        states, energies = the_opt  # 解包状态矩阵和能量值

        # 找到能量最低的状态（最优解）
        min_energy_index = np.argmin(energies)  # 找到最小能量的索引
        the_best = states[min_energy_index]     # 提取最优状态

        # 获取变量并生成解字典
        the_vars = cim.get_variables()
        the_sol_dict = kw.qubo.get_sol_dict(the_best, the_vars)
        return the_sol_dict, the_best