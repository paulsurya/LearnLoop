import json
import traceback
import os
from typing import List, Dict, Any

import networkx as nx


class KnowledgeGraphManager:
    """Manages the prerequisite knowledge graph using networkx.

    Persists the graph to disk so it survives between Streamlit runs.
    All file I/O and graph operations are wrapped in try/except so
    the app never crashes from graph-related errors.
    """

    def __init__(self, persistence_file: str = "knowledge_graph.json"):
        self.persistence_file = persistence_file
        self.graph = nx.DiGraph()
        self.load_graph()

    def load_graph(self):
        """Load the graph from disk if it exists.

        If the file is missing or corrupt, starts with an empty DiGraph.
        """
        try:
            if os.path.exists(self.persistence_file):
                with open(self.persistence_file, "r") as f:
                    data = json.load(f)
                    self.graph = nx.node_link_graph(data)
        except (json.JSONDecodeError, OSError, nx.NetworkXError) as e:
            st.warning(f"Graph load warning (starting fresh): {e}")
            self.graph = nx.DiGraph()
        except Exception as e:
            st.warning(f"Graph load unexpected error (starting fresh): {e}")
            self.graph = nx.DiGraph()

    def add_concept(self, concept_id: str, name: str, description: str, prerequisites: List[str]) -> None:
        """Add a concept and its prerequisite edges to the graph.

        Also persists the updated graph to disk immediately.
        """
        try:
            self.graph.add_node(concept_id, name=name, description=description)
            for prereq_id in prerequisites:
                if not self.graph.has_node(prereq_id):
                    self.graph.add_node(prereq_id, name=prereq_id, description="")
                self.graph.add_edge(prereq_id, concept_id)
            self.save_graph()
        except Exception as e:
            st.error(f"Graph add error: {e}")

    def get_prerequisites(self, concept_id: str) -> List[str]:
        """Return a list of prerequisite concept IDs for the given concept.

        Returns an empty list if the concept doesn't exist in the graph.
        """
        try:
            if not self.graph.has_node(concept_id):
                return []
            return list(self.graph.predecessors(concept_id))
        except Exception as e:
            st.error(f"Graph prerequisites error: {e}")
            return []

    def get_root_causes(self, weak_concept_ids: List[str]) -> List[str]:
        """Find root cause concepts (ancestors) for a list of weak concepts.

        If a concept has no ancestors in the graph, it is treated as a
        root cause itself.
        """
        try:
            root_causes: set = set()
            for cid in weak_concept_ids:
                if not self.graph.has_node(cid):
                    continue
                try:
                    ancestors = nx.ancestors(self.graph, cid)
                    if ancestors:
                        root_causes.update(ancestors)
                    else:
                        root_causes.add(cid)
                except Exception:
                    root_causes.add(cid)
            return list(root_causes)
        except Exception as e:
            st.error(f"Graph root causes error: {e}")
            return []

    def get_graph_data(self) -> Dict[str, Any]:
        """Return node and edge data for JSON serialization.

        Returns a dict with "nodes" and "edges" keys.
        """
        try:
            nodes = [
                {"id": n, "label": self.graph.nodes[n].get("name", n), "description": self.graph.nodes[n].get("description", "")}
                for n in self.graph.nodes()
            ]
            edges = [{"source": u, "target": v} for u, v in self.graph.edges()]
            return {"nodes": nodes, "edges": edges}
        except Exception as e:
            st.error(f"Graph data error: {e}")
            return {"nodes": [], "edges": []}

    def save_graph(self) -> None:
        """Persist the current graph to disk as JSON.

        Writes to the persistence_file path. Errors are caught and
        displayed via st.error; the in-memory graph is unchanged.
        """
        try:
            data = nx.node_link_data(self.graph)
            os.makedirs(os.path.dirname(os.path.abspath(self.persistence_file)), exist_ok=True)
            with open(self.persistence_file, "w") as f:
                json.dump(data, f)
        except Exception as e:
            st.error(f"Graph save error: {e}")