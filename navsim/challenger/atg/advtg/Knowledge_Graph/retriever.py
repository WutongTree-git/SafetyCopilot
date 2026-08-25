import os
import json
import networkx as nx
from tqdm import tqdm
from http import HTTPStatus
from typing import List, Set, Tuple, Dict, Any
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
# from advtg.Knowledge_Graph.subgraph_construct import find_and_merge, bfs_max_n_hops, remove_contained, apply_pagerank_to_chains, select_links
from .subgraph_construct import find_and_merge, bfs_max_n_hops, remove_contained, apply_pagerank_to_chains, select_links




class KnowledgeGraphRetriever:
    """
    一个封装了知识图谱加载、处理和子链检索功能的类。

    该类初始化时会加载图谱文件，并构建用于高效查询的邻接表。
    核心方法 `retrieve_subchains` 接收一组场景关键要素，
    通过一系列图算法（BFS、过滤、链条构建、排序）返回最相关的事故致因链。
    """

    def __init__(self, graph_path: str):
        """
        初始化检索器，加载图谱并构建内部数据结构。

        Args:
            graph_path (str): 知识图谱JSON文件的路径。
        """
        if not os.path.exists(graph_path):
            raise FileNotFoundError(f"Knowledge graph file not found at: {graph_path}")

        print(f"Loading knowledge graph from {graph_path}...")
        with open(graph_path, 'r', encoding='utf-8') as f:
            graph_data = json.load(f)

        self.node_info_list: List[Dict[str, Any]] = self._extract_node_info(graph_data)
        self.adjacency_list, self.reverse_adjacency_list = self._build_adjacency_lists(graph_data)
        
        print("Knowledge graph loaded and processed successfully.")

    def _extract_node_info(self, graph_data: Dict[str, Any]) -> List[Dict[str, Any]]:
        """从图谱数据中提取节点信息（ID和层级）。"""
        return [
            {'id': node['id'], 'layer': node.get('layer')}
            for node in graph_data.get('nodes', []) if 'id' in node
        ]

    def _build_adjacency_lists(self, graph_data: Dict[str, Any]) -> Tuple[Dict[str, List], Dict[str, List]]:
        """构建下游和上游邻接表以便快速遍历。"""
        adjacency_list = defaultdict(list)
        reverse_adjacency_list = defaultdict(list)

        for link in graph_data.get('links', []):
            source, target, reason = link.get('source'), link.get('target'), link.get('reason')
            if not all([source, target, reason]):
                continue # Skip malformed links

            # 构建下游邻接表: source -> [(target, reason), ...]
            if not any(target == t for t, _ in adjacency_list[source]):
                adjacency_list[source].append((target, reason))
            
            # 构建上游邻接表: target -> [(source, reason), ...]
            if not any(source == s for s, _ in reverse_adjacency_list[target]):
                reverse_adjacency_list[target].append((source, reason))
                
        return dict(adjacency_list), dict(reverse_adjacency_list)

    def retrieve_subchains(self, key_elements: Set[str], max_hops_down: int = 4, max_hops_up: int = 2, top_k: int = 1) -> List[str]:
        """
        根据给定的关键要素，执行完整的子链检索流程。

        Args:
            key_elements (Set[str]): 从场景分析器中提取出的一组关键要素。
            max_hops_down (int): 向下游（原因->结果）进行BFS的最大跳数。
            max_hops_up (int): 向上游（结果->原因）进行BFS的最大跳数。
            top_k (int): 返回排名最高的子链数量。

        Returns:
            List[str]: 一个字符串列表，每个字符串是一条用逗号连接的事故子链。
                       例如：["右前方,切入", "右前方,加速,碰撞"]。
                       如果未找到子链，则返回空列表。
        """
        if not key_elements:
            print("Warning: Received empty set of key elements. No subchains can be retrieved.")
            return []

        # === 步骤 1: 基于BFS找到所有n-hops以内的相关三元组 ===
        downstream_links = bfs_max_n_hops(key_elements, self.adjacency_list, self.reverse_adjacency_list, max_hops=max_hops_down, direction='downstream')
        upstream_links = bfs_max_n_hops(key_elements, self.adjacency_list, self.reverse_adjacency_list, max_hops=max_hops_up, direction='upstream')
        relevant_links = downstream_links.union(upstream_links)

        # === 步骤 2: 剔除与关键节点在同一层级的矛盾三元组 ===
        filtered_links = select_links(self.node_info_list, key_elements, relevant_links)

        # === 步骤 3: 首尾相连构建因果链条 ===
        merged_chains = find_and_merge(filtered_links)

        # === 步骤 4: 剔除被其他更长链条完全包含的冗余链条 ===
        pruned_chains = remove_contained(merged_chains)

        if not pruned_chains:
            print(f"Info: No valid subchains were constructed from key elements: {key_elements}")
            return []
        
        ranked_chains = apply_pagerank_to_chains(pruned_chains, list(key_elements), weight=0.7, distance=1.5)
            
        # === 步骤 5: 使用PageRank思想对链条进行排序，找到最关键的链条 ===
        # apply_pagerank_to_chains 返回一个元组列表 [(chain, score), ...]
        top_chains_str = []
        # ranked_chains 的结构是: [ (chain_of_triples, score), ... ]
        for chain_of_triples, score in ranked_chains[:top_k]:
        
            if not chain_of_triples:
                continue

            # 从三元组列表中提取纯节点路径
            # 例如, from [('A', 'r1', 'B'), ('B', 'r2', 'C')] to ['A', 'B', 'C']
            node_path = []
            # 首先添加第一个三元组的源节点
            node_path.append(chain_of_triples[0][0]) 
            # 然后依次添加每个三元组的目标节点
            for triple in chain_of_triples:
                node_path.append(triple[2])
            
            # 现在 node_path 是一个纯字符串列表, e.g., ['A', 'B', 'C']
            # 我们可以安全地 join 它
            chain_str = ",".join(node_path)
            top_chains_str.append(chain_str)
        
            # 为了调试和验证，可以打印更详细的信息
            # print(f"  - Retrieved Chain (Triples): {chain_of_triples}")
            print(f"  - Retrieved Chain (Nodes): '{chain_str}' with score: {score:.4f}")

        return top_chains_str


if __name__ == '__main__':
    # 这是一个示例，演示如何直接运行此文件进行测试
    
    # 请确保路径正确，或使用相对路径
    # 这里的路径假设脚本在 advtg/knowledge_graph/ 目录下运行
    # 如果在项目根目录运行 `python -m advtg.knowledge_graph.retriever`，这个路径也是对的
    KG_FILE_PATH = os.path.join(os.path.dirname(__file__), 'assets', 'original_graph_first_up.json')

    # 1. 初始化检索器
    try:
        retriever = KnowledgeGraphRetriever(graph_path=KG_FILE_PATH)
    except FileNotFoundError as e:
        print(e)
        print("Please ensure the knowledge graph file exists at the specified path.")
        exit(1)

    # 2. 定义一组模拟的场景要素
    # test_elements = {'交互对象强行变道'}
    test_elements = {'交互对象强行变道'}
    print(f"\n===== Testing with key elements: {test_elements} =====")

    # 3. 调用检索方法
    retrieved_chains = retriever.retrieve_subchains(test_elements, top_k=3)

    # 4. 打印结果
    if retrieved_chains:
        print("\n===== Retrieval Test Result (Top 3) =====")
        for i, chain in enumerate(retrieved_chains):
            print(f"{i+1}: {chain}")
    else:
        print("\n===== Retrieval Test Result =====")
        print("No subchains were found for the given key elements.")