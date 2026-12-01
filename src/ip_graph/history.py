"""Extension A: history subgraph (sliding-window attention).

Replaces the single current local graph with a short horizon of past local
graphs joined by temporal edges, to lift the Markovian bottleneck the authors
note. Validate by zeroing the history edges and confirming the loss changes.
"""
