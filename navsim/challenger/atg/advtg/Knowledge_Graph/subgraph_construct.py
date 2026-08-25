import os
import json
import networkx as nx
from tqdm import tqdm

from http import HTTPStatus
# 建议dashscope SDK 的版本 >= 1.14.0
# from dashscope import Generation
import re
import os
import random
# from rouge_score import rouge_scorer

import logging
# from transformers.utils import logging as transformers_logging
# transformers_logging.set_verbosity_warning()
from networkx.readwrite import json_graph
from collections import deque
from collections import defaultdict



#     return chains
# ############################bfs子图搜索reasoning#######################################
def bfs_max_n_hops(start_nodes, adjacency_list, reverse_adjacency_list, max_hops, direction='downstream'):
    visited = set(start_nodes)  # 用于记录已访问的节点，避免重复访问
    result_links = set()  # 存储所有的边（三元组）

    # 确定使用的邻接表
    adjacency = adjacency_list if direction == 'downstream' else reverse_adjacency_list

    # 对每个起始节点执行 BFS
    for start_node in start_nodes:
        queue = deque([(start_node, 0)])  # 队列中包含节点及其当前跳数
        node_visited = set([start_node])  # 用于记录当前起始节点BFS过程中的已访问节点

        while queue:
            current_node, current_hop = queue.popleft()

            # 如果当前跳数已经达到 max_hops，停止扩展
            if current_hop >= max_hops:
                continue

            # 遍历当前节点的邻居
            for neighbor, reason in adjacency.get(current_node, []):
                if neighbor not in node_visited:  # 确保邻居未被访问
                    node_visited.add(neighbor)
                    if direction == 'downstream':
                        result_links.add((current_node, reason, neighbor))  # 记录三元组边
                        queue.append((neighbor, current_hop + 1))  # 加入队列，继续扩展
                    else :
                        result_links.add((neighbor, reason, current_node))  # 记录三元组边
                        queue.append((neighbor, current_hop + 1))  # 加入队列，继续扩展                        

    return result_links

### 剔除矛盾三元组
def select_links(node_info_list, content_ids, relevant_links):
    node_layer_map = {node['id']: node['layer'] for node in node_info_list}   # 找到关键节点的layer
    content_layers = {node_layer_map.get(node) for node in content_ids}
    # print('=========剔除矛盾的三元组和后=========')
    filtered_links = set()
    for source, relation, target in relevant_links:
        source_layer = node_layer_map.get(source)
        target_layer = node_layer_map.get(target)
        
        # 保留符合条件的链接
        if (
            (source_layer in content_layers and source not in content_ids) or
            (target_layer in content_layers and target not in content_ids)
        ):
            # print('被剔除的矛盾三元组:' , (source, relation, target))
            continue  # 删除该三元组（跳过）
        
        # 保留符合条件的三元组
        filtered_links.add((source, relation, target))  
    return  filtered_links

### 构建链条###############
def find_and_merge(links):
    chains = []
    remaining_links = set(links)

    while remaining_links:
        current_link = next(iter(remaining_links))
        current_chain = [current_link]
        chain_nodes = {current_link[0], current_link[2]}
        remaining_links.remove(current_link)

        extended = True
        while extended:
            extended = False
            for link in list(remaining_links):
                if current_chain[-1][2] == link[0] and link[2] not in chain_nodes:
                    current_chain.append(link)
                    remaining_links.remove(link)
                    chain_nodes.add(link[2])
                    extended = True
                    break
                elif current_chain[0][0] == link[2] and link[0] not in chain_nodes:
                    current_chain.insert(0, link)
                    remaining_links.remove(link)
                    chain_nodes.add(link[0])
                    extended = True
                    break

        chains.append(current_chain)

    return chains
# def find_and_merge(links):
#     chains = []  # 存储所有链条
#     remaining_links = set(links)  # 存储剩余的未合并的三元组
#     # print('nmb')
#     # print(remaining_links)

#     # 循环直到没有剩余三元组
#     for current_link in remaining_links:
#         # print(current_link)
#         remaining_links_1 = remaining_links.copy()
#         current_chain = []  # 当前链条
#         current_chain.append(current_link)
#         remaining_links_1.remove(current_link)  #
        
#         # print('chushi')
#         # print(current_chain)
        
#         # 尝试将链条扩展
#         while True:
#             extended = False  # 标记链条是否被扩展
#             # 尝试连接三元组到链条的头部或尾部
#             for link in list(remaining_links_1):
#                 # 连接到链条的尾部
#                 # print(link)
#                 if current_chain[-1][2] == link[0]:  # 当前链条尾部能与link头部相连
#                     current_chain.append(link)
#                     remaining_links_1.remove(link)
#                     extended = True
#                     # print(current_chain)
#                     break  # 找到一个能连接的三元组后，停止继续寻找
            
#                 # 连接到链条的头部
#                 elif current_chain[0][0] == link[2]:  # 当前链条头部能与link尾部相连
#                     current_chain.insert(0, link)
#                     remaining_links_1.remove(link)
#                     extended = True
#                     # print(current_chain)
#                     break  # 找到一个能连接的三元组后，停止继续寻找

#             # 如果找不到可以扩展的三元组，则停止扩展
#             if not extended:
#                 break
        
#         chains.append(current_chain)  # 将扩展后的链条加入到结果列表中
    
#     return chains

#===============================关键路径搜索====================================
def calculate_expansion_coverage(chain, important_nodes, weight, distance):
    """计算链条的拓展性（即关键节点占所有去重节点的比例）"""
    unique_nodes = set()  # 用于去重所有出现的节点
    
    # 遍历链条中的每个三元组，获取所有节点
    for triple in chain:
        # 将每个三元组的 subject 和 object 添加到 unique_nodes 集合中
        unique_nodes.add(triple[0])  # subject
        unique_nodes.add(triple[2])  # object

    # 计算关键节点出现的次数
    important_node_count = sum(1 for node in unique_nodes if node in important_nodes)
    # print(important_node_count)
    # print(len(unique_nodes))
    # print(unique_nodes)

    # 计算 事件还原性拓展性
    if len(unique_nodes) > 0:
        #还原性
        coverage_ratio = important_node_count / len(important_nodes)
        # print(coverage_ratio)
        expansion_ratio = important_node_count / len(unique_nodes)
        # print(expansion_ratio)
    else:
        expansion_ratio = 0
        coverage_ratio = distance

    return  (1-weight)*(distance - expansion_ratio)  +  weight* coverage_ratio

def apply_pagerank_to_chains(merged_chains, important_nodes, weight, distance):
    """根据链条的还原度和拓展性加权得分对链条进行排序"""
    chain_scores = []

    # 计算每条链条的得分
    for chain in merged_chains:
        # 计算还原度和拓展性
        chain_scores_ratio = calculate_expansion_coverage(chain, important_nodes, weight, distance )
        # print(chain)
        # print(chain_scores_ratio)
        chain_scores.append((chain, chain_scores_ratio))
        # break

    # 按照总得分降序排序链条
    ranked_chains = sorted(chain_scores , key=lambda x: x[1], reverse=True)

    # 返回得分最高的三条链条
    return ranked_chains[:3]
#==================================================================================================================================

# ############################子图搜索reasoning#######################################
# Reasoning Sub-graph 生成逻辑   
def reasoning_subgraph(content_ids, adjacency_list, max_hops):
    all_triples = set()  # 用于存储最终的所有去重三元组
    
    # 遍历 content_ids 中的每一对元素
    for i, v1 in enumerate(content_ids):
        for v2 in content_ids[i+1:]:
            # 获取 v1 和 v2 之间的 n-hop 路径
            triples = bfs_between_v1_and_v2(v1, v2, adjacency_list, max_hops)
            all_triples.update(triples)  # 合并三元组
    
    return all_triples
def bfs_between_v1_and_v2(v1, v2, adjacency_list, max_hops):
    visited = set()  # 用来去重
    result_triples = set()  # 用来存储去重后的三元组

    # Queue for BFS with (current_node, current_hop, path_so_far)
    queue = deque([(v1, 0, [])])  # 从 v1 开始，初始跳数为 0

    while queue:
        current_node, current_hop, path_so_far = queue.popleft()

        # 如果已经超过 max_hops，停止
        if current_hop >= max_hops:
            continue

        # 遍历当前节点的邻居
        for neighbor, reason in adjacency_list.get(current_node, []):
            # 如果到达目标节点，且跳数不超过最大跳数，记录路径
            if neighbor == v2 and current_hop + 1 <= max_hops:
                result_triples.add(tuple(path_so_far + [(current_node, reason, neighbor)]))
            
            # 如果未访问过且当前邻居未到达目标节点，继续扩展
            if neighbor not in visited:
                visited.add(neighbor)
                queue.append((neighbor, current_hop + 1, path_so_far + [(current_node, reason, neighbor)]))

    return result_triples

def remove_contained(chains):
    """
    移除链条列表中完全重复的链条，仅保留一个。
    
    参数:
        chains (list): 包含所有链条的列表，每个链条是一个三元组列表。
        
    返回:
        unique_chains (list): 去重后的链条列表。
    """
    unique_set = set()  # 用于存储唯一的链条（转换为元组形式存储）
    unique_chains = []  # 最终返回的去重链条列表

    for chain in chains:
        chain_tuple = tuple(chain)  # 将链条转换为不可变的元组
        if chain_tuple not in unique_set:  # 如果未出现过
            unique_set.add(chain_tuple)  # 加入集合
            unique_chains.append(chain)  # 加入结果列表

    return unique_chains


# def apply_pagerank_to_chains(merged_chains, important_nodes):
#     # 创建一个有向图
#     G = nx.DiGraph()

#     # 创建链条节点，并加入图中
#     for chain in merged_chains:
#         chain_id = id(chain)  # 使用链条的id作为节点标识
#         G.add_node(chain_id, chain=chain)

#     # 为图添加边，依据链条之间的连接关系
#     for i, chain_a in enumerate(merged_chains):
#         for j, chain_b in enumerate(merged_chains):
#             if i != j:
#                 # 判断链条 A 的末尾三元组的 target 是否与链条 B 的开头三元组的 source 匹配
#                 if chain_a[-1][2] == chain_b[0][0]:
#                     G.add_edge(id(chain_a), id(chain_b))  # 建立边

#                 # 判断链条 A 的 source 是否与链条 B 的 target 匹配
#                 if chain_a[0][0] == chain_b[-1][2]:
#                     G.add_edge(id(chain_b), id(chain_a))  # 反向建立边

#     print("Graph Nodes:")
#     for node_id, node_data in G.nodes(data=True):
#         print(f"Node ID: {node_id}, Chain: {node_data['chain']}")

#     # 打印边信息
#     print("\nGraph Edges:")
#     for edge in G.edges():
#         print(f"Edge from {edge[0]} to {edge[1]}")

#     # 创建一个 personalization 字典，设置初始权重
#     personalization = {node: 1.0 for node in G.nodes}  # 默认所有节点权重为 1.0

#     # 将关键节点的权重放大
#     for node in important_nodes:
#         if node in personalization:
#             personalization[node] = 2.0  # 增大关键节点的权重，可以根据需要调整倍数

#     # 应用 PageRank 算法
#     pagerank_scores = nx.pagerank(G, personalization=personalization)

#     # 获取排名前 3 的链条
#     top_3_chains = sorted(pagerank_scores.items(), key=lambda x: x[1], reverse=True)[:3]
    
#     # 返回排名前 3 的链条
#     return [G.nodes[node_id]['chain'] for node_id, _ in top_3_chains]