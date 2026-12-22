"""Compatibility facade for the canonical chapter tree.

The chapter tree used to be rebuilt here.  It is now owned by the chunking
layer (``kb.tree``): same nodes, same parent/children, same global ``sX:bY``
block ids.  This module only keeps old imports working.
"""

from .bridge import block_map, build_tree, node_map, tree_indent

__all__ = ["block_map", "build_tree", "node_map", "tree_indent"]
