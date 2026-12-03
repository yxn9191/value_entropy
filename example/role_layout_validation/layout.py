"""Role mixing is defined solely by graph edges, never utility or outcomes."""
from collections import Counter
import random
import networkx as nx


def construct(seed, layout):
    graph=nx.connected_watts_strogatz_graph(100,4,.05,seed=600000+seed)
    labels=list('A'*34+'B'*33+'C'*33)
    random.Random(500000+seed).shuffle(labels)
    if layout not in ['mixed','random','segregated']:raise ValueError(layout)
    direction={'mixed':-1,'random':0,'segregated':1}[layout]
    rng=random.Random(700000+seed)
    if direction:
        for _ in range(10000):
            a,b=rng.sample(range(100),2)
            if labels[a]==labels[b]:continue
            edges={tuple(sorted((i,j))) for i in [a,b] for j in graph.neighbors(i)}
            before=sum(labels[i]==labels[j] for i,j in edges)
            labels[a],labels[b]=labels[b],labels[a]
            after=sum(labels[i]==labels[j] for i,j in edges)
            if direction*(after-before)<=0:labels[a],labels[b]=labels[b],labels[a]
    assert Counter(labels)=={'A':34,'B':33,'C':33}
    assert nx.is_connected(graph) and graph.number_of_edges()==200
    stats=dict(cross_role_edge_fraction=sum(labels[i]!=labels[j] for i,j in graph.edges())/graph.number_of_edges(),
        role_counts=dict(Counter(labels)),edge_count=graph.number_of_edges(),
        role_mean_degrees={k:sum(graph.degree(i) for i in graph if labels[i]==k)/labels.count(k) for k in 'ABC'})
    return graph,labels,stats
