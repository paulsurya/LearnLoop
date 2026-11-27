import networkx as nx
import json
import os
from typing import List, Dict, Set
from config import GRAPH_FILE

class KnowledgeGraphManager:
    def __init__(self, persistence_file: str = GRAPH_FILE):
        self.persistence_file = persistence_file
        self.graph = nx.DiGraph()
        self.load_graph()

    def add_concept(self, concept_id: str, name: str, description: str, prerequisites: List[str]):
        self.graph.add_node(concept_id, name=name, description=description)
        for prereq_id in prerequisites:
            if not self.graph.has_node(prereq_id):
                self.graph.add_node(prereq_id, name=prereq_id, description="")
            self.graph.add_edge(prereq_id, concept_id)
        self.save_graph()

    def get_prerequisites(self, concept_id: str) -> List[str]:
        if not self.graph.has_node(concept_id):
            return []
        return list(self.graph.predecessors(concept_id))

    def get_root_causes(self, weak_concept_ids: List[str]) -> List[str]:
        root_causes: Set[str] = set()
        for cid in weak_concept_ids:
            if not self.graph.has_node(cid):
                continue
            ancestors = nx.ancestors(self.graph, cid)
            if ancestors:
                root_causes.update(ancestors)
            else:
                root_causes.add(cid)
        return list(root_causes)

    def get_graph_data(self) -> Dict:
        nodes = [{"id": n, "label": self.graph.nodes[n].get("name", n), "description": self.graph.nodes[n].get("description", "")} for n in self.graph.nodes()]
        edges = [{"source": u, "target": v} for u, v in self.graph.edges()]
        return {"nodes": nodes, "edges": edges}

    def save_graph(self):
        data = nx.node_link_data(self.graph)
        with open(self.persistence_file, "w") as f:
            json.dump(data, f)

    def load_graph(self):
        if os.path.exists(self.persistence_file):
            try:
                with open(self.persistence_file, "r") as f:
                    data = json.load(f)
                    self.graph = nx.node_link_graph(data)
            except Exception as e:
                print(f"Failed to load graph: {e}")
                self.graph = nx.DiGraph()
