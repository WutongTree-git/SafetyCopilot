# NCCL_IB_DISABLE=1 NCCL_P2P_DISABLE=1 CUDA_VISIBLE_DEVICES=0 python qw_subgraph_lora_answer_lei_didi.py

# 1. 找到子图   2. 基于子图信息进行回答  3.优化知识图谱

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
from pathlib import Path
# from transformers.utils import logging as transformers_logging
# transformers_logging.set_verbosity_warning()
from networkx.readwrite import json_graph
from collections import deque
from collections import defaultdict
from subgraph_construct import find_and_merge, bfs_max_n_hops, remove_contained, apply_pagerank_to_chains, select_links

#=================================测试数据加载===============================
MODULE_DIR = Path(__file__).resolve().parent
file_path = os.environ.get('CHALLENGER_KG_QUERY_PATH', str(MODULE_DIR / 'assets/qw-construct-cn.json')) #qw-construct-cnhuman-inference
with open(file_path, 'r') as f:
    data = json.load(f)

#==============================用于将测试阶段的样本保存=======================
import os
# 保存路径和初始化变量
save_folder = os.environ.get('CHALLENGER_KG_OUTPUT_DIR', str(MODULE_DIR / 'sub_graph'))  # 保存 JSON 文件的目录
os.makedirs(save_folder, exist_ok=True)  # 如果目录不存在则创建
batch_data = []  # 用于存储当前的 10 条记录
file_index = 1  # 文件编号
record_count = 0

# 临时文件名
temp_file_path = os.path.join(save_folder, "temp.json")
# 如果临时文件存在，加载已有数据以支持断点续存
if os.path.exists(temp_file_path):
    with open(temp_file_path, "r", encoding="utf-8") as f:
        batch_data = json.load(f)
        record_count = len(batch_data)
else:
    batch_data = []

batch_true_labels = []
batch_predicted_labels = []
rouge_l_scores = []

# ===============================加载知识图谱=============================
file_path_graph = os.environ.get('CHALLENGER_KG_GRAPH_PATH', str(MODULE_DIR / 'assets/original_graph_first_up.json'))
with open(file_path_graph, 'r') as f:
    graph = json.load(f)

# 获取所有节点
id_list = [node['id'] for node in graph.get('nodes', []) if 'id' in node]

# 获取所有节点的layer 
node_info_list = [
    {'id': node['id'], 'layer': node.get('layer')}  # 使用 get 以防没有 'layer' 字段
    for node in graph.get('nodes', []) if 'id' in node
]

# 构建邻接表
adjacency_list = {}  # 下游邻接表
reverse_adjacency_list = {}  # 上游邻接表

for link in graph['links']:
    source, target, reason = link['source'], link['target'], link['reason']

    # 构建下游邻接表
    if source not in adjacency_list:
        adjacency_list[source] = []
    if all(target != t for t, _ in adjacency_list[source]):
        adjacency_list[source].append((target, reason))
    
    # 构建上游邻接表
    if target not in reverse_adjacency_list:
        reverse_adjacency_list[target] = []
    if all(source != s for s, _ in reverse_adjacency_list[target]):
        reverse_adjacency_list[target].append((source, reason))

for i, entry in enumerate(data): #循环测试集每个问题
    ####自己创建几个关键节点
    # content_ids =  set(['本车急变道驶出', '前方施工路段', '上匝道交织区', '邻车变道切入']  )
    # content_ids =  set(['前方施工路段', '上匝道交织区']   )
    # content_ids =  set(['本车急变道切入'] )
    content_ids =  set(['交互对象强行变道'] )
    # content_ids =  set(['城市路段', '信号灯显示不清', '本车急减速', '交互对象未打转向灯变道', '前方轻度拥堵']  )
    print('####关键节点:#### \n ', content_ids)
    ''' 
    1. 基于BFS找到所有2-hops以内的三元组
    2. 剔除与关键节点矛盾的三元组
    3. 首尾相连构建链条
    4. 剔除重复冗余链条
    '''

    #### 1 找到关键节点上下游 n-hops 以内的所有三元组
    downstream_links = bfs_max_n_hops(content_ids, adjacency_list, reverse_adjacency_list, max_hops = 4, direction='downstream')
    upstream_links = bfs_max_n_hops(content_ids, adjacency_list, reverse_adjacency_list, max_hops = 2, direction='upstream')
    relevant_links = downstream_links.union(upstream_links)
    # print('#####原始下n-hops三元组:##### \n', downstream_links)
    # print('#####原始上下n-hops三元组:##### \n', relevant_links)

    #### 2 进一步将找到的三元组中 与关键节点同属于一层的剔除，例如 关键节点是 上匝道交织区，  找到的三元组如果是 下匝道交织区，则不需要考虑
    filtered_links = select_links(node_info_list, content_ids, relevant_links)
    # print('####剔除矛盾后的三元组:#### \n', filtered_links)

    #### 3 生成链条
    merged_chains = find_and_merge(filtered_links)

    ### 4 删除链条
    remove_chains = remove_contained(merged_chains)
    # for chain in remove_chains:
    #     print("remove_chains:", chain[0])

    #### 5 找关键链条
    print('####得分最高的三条路径:####')
    top_3_chains = apply_pagerank_to_chains(remove_chains, list(content_ids), weight = 0.7, distance = 1.5)


    for chain in top_3_chains:
        print("top_3_chains:", chain[0])
        print("top_3_chains_score:", chain[1])
    break

