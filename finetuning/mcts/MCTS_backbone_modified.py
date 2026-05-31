from abc import ABC, abstractmethod
from collections import defaultdict
from typing import Dict, List, Optional
import math
import random



class MCTS_Node(ABC):
    """
    A representation of a single board state.
    MCTS works by constructing a tree of these Nodes.
    Could be e.g. a chess or checkers board state.
    """

    def __init__(self, depth=0,node_cnt=None,position=None):
        super().__init__()
        self.depth = depth
        self.id = node_cnt
        self.position=position  
    @abstractmethod
    async def find_child(self, assigned=None):

        raise NotImplementedError

    @abstractmethod
    def is_terminal(self) -> bool:

        raise NotImplementedError

    @abstractmethod
    async def calculate_reward(self) -> float:

        raise NotImplementedError
    

    def has_more_children(self) -> bool:

        raise NotImplementedError


class MCTS_Searcher:
    def __init__(
        self,
        exploration_weight: float,
        weight_scheduler: str,
        num_rollouts: int,
        discount: float,
        verbose: bool = False,
    ):
        self.Q: Dict[MCTS_Node, float] = defaultdict(lambda: 0.0)
        self.N: Dict[MCTS_Node, int] = defaultdict(lambda: 0)
        self.parent2children: Dict[MCTS_Node, List[MCTS_Node]] = dict()

        self.exploration_weight = exploration_weight
        self.weight_scheduler = weight_scheduler
        self.discount = discount
        self.verbose = verbose
        self.num_rollouts = num_rollouts
        self.node_cnt = 0

    # ========================= 对外入口 =========================

    async def do_rollout(self, root_node: MCTS_Node):
        

        
        leaf_num = 0
        while leaf_num < self.num_rollouts:
            path: List[MCTS_Node] = self._select(root_node)
            leaf = path[-1]

            indeed_add_child = False

           
            if (not leaf.is_terminal()) and self._can_expand(leaf):
                new_child = await self._expand(leaf)
                if new_child is not None:
                    path.append(new_child)
                    leaf = new_child
                    indeed_add_child = True

            
            sim_path = self._simulate(leaf)

            is_leaf = 'F'
            
            if leaf.is_terminal() and indeed_add_child:
                leaf_num += 1
                is_leaf = 'T'

            await self._backpropagate(path)

            if self.verbose:
                
                print(
                    f"pos: {leaf.position:<8} is leaf: {is_leaf} "
                    f"node id: {leaf.id}, Node_type: {leaf.node_type.value}"
                )
        pass
            


    def _can_expand(self, node: MCTS_Node) -> bool:

        if node.is_terminal():
            return False

        
        return node.has_more_children()


    def _select(self, node: MCTS_Node) -> List[MCTS_Node]:
        
        path = [node]

        while True:
            if node.is_terminal():
                return path

            if self._can_expand(node):
                return path

            children = self.parent2children.get(node)
            if not children:
                raise ValueError("UCT select called on a node with no children and not expandable.")

            node = self._uct_select(node)
            path.append(node)


    async def _expand(self, node: MCTS_Node) -> Optional[MCTS_Node]:
        
        if node.is_terminal():
            return None

        child = await node.find_child()
        if child is None:
            return None

        if node not in self.parent2children:
            self.parent2children[node] = []
            
        self.parent2children[node].append(child)
        child.id = self.node_cnt
        self.node_cnt += 1
        return child


    def _simulate(self, node: MCTS_Node) -> List[MCTS_Node]:
        
        return [node]


    async def _backpropagate(self, path: List[MCTS_Node]):
       
        if not path:
            raise ValueError("Backpropagation called with empty path.")

        leaf = path[-1]
        
        reward = await leaf.calculate_reward()

        discounted_reward = reward
        for node in reversed(path):
            self.N[node] += 1
            self.Q[node] += discounted_reward
            discounted_reward *= self.discount


    def _get_weight(self) -> float:
        
        if self.weight_scheduler == "exp":
            raise NotImplementedError("Exp weight scheduler is not implemented yet.")
        elif self.weight_scheduler == "lin":
            raise NotImplementedError("Lin weight scheduler is not implemented yet.")
        elif self.weight_scheduler == "const":
            return self.exploration_weight
        else:
            return self.exploration_weight

    def _uct_select(self, node: MCTS_Node) -> MCTS_Node:
        
        children = self.parent2children.get(node)
        if not children:
            raise ValueError("UCT select called on a node with no children.")

        best_child = max(
            children,
            key=lambda child: self._compute_uct(node, child),
        )
        return best_child

    def _compute_uct(self, parent_node: MCTS_Node, node: MCTS_Node) -> float:
        
        if parent_node is None:  # invalid UCT: the node is the root
            return 666
        else:
            if self.N[node] == 0:  # invalid UCT: the node has not been explored yet
                return 999
            else:
                weight = self._get_weight()
                return self.Q[node] / self.N[node] + weight * math.sqrt(
                    math.log(self.N[parent_node]) / self.N[node]
                )


