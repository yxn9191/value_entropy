def matching_service_order(self):
    k = 0
    T = set()
    W = set()
    for order in self._resource_lookup.values():
        if order.occupied == 0:
            for agent in self._agent_lookup.values():
                if agent.state != 0:
                    continue
                G = set()
                if self.sufficient_constraint(order, agent):
                    G.add(agent)
                    if k + (0 if order in T else 1) <= self.M and len(W.union(G)) <= self.N:
                        k += (0 if order in T else 1)
                        W.update(G)
                        T.add(order)
                    else:
                        break
    return (list(T), list(W))
