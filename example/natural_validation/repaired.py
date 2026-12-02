"""Opt-in lifecycle repair, preserving original reward/utility/policy parameters.

The original source files stay untouched. A single-model context injects the
audited service subclass only into the original environment's factory binding.
All cash charges below correspond to explicit original ServiceAgent operations;
no amount is inferred from an energy/asset balance.
"""
from contextlib import contextmanager
from unittest.mock import patch
import math
import numpy as np
import pandas as pd
from example.cloudManufacturing_network import env as original_env
from example.cloudManufacturing_network.serviceAgent import ServiceAgent as OriginalService
from example.cloudManufacturing_network import generateOrders as order_generator
from .common import save_json, sha256

LEGACY_ORDERS_LIST = order_generator.orders_list


class AuditedService(OriginalService):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._contract_order = None
        self._contract_serial = 0

    def process_order(self):
        if self.state != 0 or self._contract_order is not None:
            raise RuntimeError("A busy service cannot start a second contract")
        value, cost = super().process_order()
        processing = movement = 0.
        if value != 0:
            booked_order = self.model._resource_lookup[str(self.order)]
            processing = booked_order.cost / len(booked_order.services)
            movement = self.move_cost * self.distance(booked_order)
        self.model.booked_components.append(dict(step=self.model.schedule.steps,
            agent_id=str(self.unique_id), processing=processing, movement=movement,
            operating=cost-processing-movement, reward=value, cost=cost))
        if value != 0:
            order = self.model._resource_lookup[str(self.order)]
            if self.done or self.unique_id not in [int(i) for i in order.services]:
                raise RuntimeError("Contract started by dead/unassigned service")
            self._contract_order = str(order.unique_id)
            self._contract_serial += 1
            self.model.audit_charge(self, order, "processing", order.cost / len(order.services), "process_order: energy -= processing share")
            self.model.audit_event(order, "service_start", self.model.schedule.steps, self.unique_id)
        return value, cost

    def step(self):
        model = self.model
        if self.state in (1, 2) and str(self.order) != self._contract_order:
            raise RuntimeError("In-flight order ID differs from accepted contract")
        order = model._resource_lookup.get(str(self.order))
        idle = not self.order
        before_count = len(self.last_orders)
        deferred = self.daily_cost_total
        movement = self.move_cost * self.distance(order) if order is not None else 0.
        super().step()
        if idle:
            model.audit_charge(self, None, "operating_idle", self.daily_cost, "step: energy -= daily_cost when no order")
        if len(self.last_orders) > before_count:
            if order is None or str(order.unique_id) != self._contract_order:
                raise RuntimeError("Completion not linked to the accepted contract")
            model.audit_charge(self, order, "movement", movement, "step completion: energy -= movement cost")
            model.audit_charge(self, order, "operating_deferred", deferred, "step completion: energy -= daily_cost_total")
            model.realized_revenues.append({"run_id": model.audit_run_id, "event_id": len(model.realized_revenues),
                "step": model.schedule.steps, "agent_id": str(self.unique_id), "order_id": str(order.unique_id),
                "amount": order.bonus / len(order.services), "source": "step completion: energy += bonus share"})
            model.audit_service_completion(order, self)
            self._contract_order = None


class LifecycleRepairedNetwork(original_env.CloudManufacturing_network):
    """Fresh current-step actions plus eligibility guards; no score-based control."""
    name = "CloudManufacturing_network_lifecycle_repaired"

    def __init__(self, *args, **kwargs):
        self.operating_cost_events = []
        self.realized_revenues = []
        self.lifecycle_events = []
        self.booked_components = []
        self._audit_keys = set()
        self._completed_services = {}
        self._assigned_types = {}
        self.audit_run_id = "pending"
        super().__init__(*args, **kwargs)

    def audit_event(self, order, event, step, service_id=None):
        key = (str(order.unique_id), event, str(service_id) if service_id is not None else None)
        if key in self._audit_keys:
            if event == "service_completion":
                raise RuntimeError("Repeated fulfillment event by one service")
            return
        self._audit_keys.add(key)
        self.lifecycle_events.append({"run_id": self.audit_run_id, "order_id": str(order.unique_id),
            "event": event, "step": int(step), "agent_id": str(service_id) if service_id is not None else None})

    def audit_charge(self, service, order, category, amount, source):
        if not math.isfinite(float(amount)) or amount < 0:
            raise RuntimeError("Invalid actual charge")
        self.operating_cost_events.append({"run_id": self.audit_run_id, "event_id": len(self.operating_cost_events),
            "step": int(self.schedule.steps), "agent_id": str(service.unique_id),
            "order_id": str(order.unique_id) if order is not None else None, "category": category,
            "amount": float(amount), "source": source})

    def audit_service_completion(self, order, service):
        oid, sid = str(order.unique_id), str(service.unique_id)
        if sid not in {str(i) for i in order.services} or service.service_type not in order.order_type:
            raise RuntimeError("Completion by an unassigned service/type")
        finished = self._completed_services.setdefault(oid, set())
        if sid in finished:
            raise RuntimeError("Duplicate service fulfillment")
        finished.add(sid)
        self.audit_event(order, "service_completion", self.schedule.steps, sid)
        if order.process_times != len(finished):
            raise RuntimeError("Original completion counter differs from unique fulfillment events")
        required = {str(i) for i in order.services}
        if finished == required:
            if len(required) != len(order.order_type):
                raise RuntimeError("Incomplete cooperative assignment")
            actual_types = set(self._assigned_types[oid].values())
            if actual_types != set(order.order_type):
                raise RuntimeError("Required service types were not all fulfilled")
            self.audit_event(order, "completion", self.schedule.steps)

    def generate_orders(self):
        result = super().generate_orders()
        for order in self.new_orders:
            self.audit_event(order, "arrival", order.time_start)
        return result

    def compute_rl_step(self):
        # get_actions already populated current non-RL actions. Keep only those;
        # the original implementation below writes fresh current RL decisions.
        current_non_rl = {str(a.unique_id) for a in self.match_agent if a.intelligence_level != 2}
        self.actions = {str(k): v for k, v in self.actions.items() if str(k) in current_non_rl}
        return super().compute_rl_step()

    def order_select(self):
        busy = {str(a.unique_id): (a.order, a.arrive_pos_time, a.order_end_time)
                for a in self.all_agents if a.state != 0}
        current = {str(a.unique_id) for a in self.match_agent}
        fresh = {}
        for aid, action in self.actions.items():
            aid = str(aid)
            agent = self._agent_lookup.get(aid)
            if agent is None or aid not in current or agent.state != 0 or agent.done or agent.energy < 0:
                continue
            if not isinstance(action, (int, np.integer)) or not 0 <= int(action) < len(self.match_order):
                continue
            order = self.match_order[int(action)]
            if order.done or order.occupied or not self.sufficient_constraint(order, agent):
                continue
            fresh[aid] = int(action)
        self.actions = fresh
        before = {str(o.unique_id): bool(o.occupied) for o in self.all_resources}
        result = super().order_select()
        for aid, values in busy.items():
            agent = self._agent_lookup[aid]
            if (agent.order, agent.arrive_pos_time, agent.order_end_time) != values:
                raise RuntimeError("Busy contract was reassigned")
        for order in self.all_resources:
            if order.occupied and not before[str(order.unique_id)]:
                self._assigned_types[str(order.unique_id)] = {str(s): self._agent_lookup[str(s)].service_type for s in order.services}
                self.audit_event(order, "match", self.schedule.steps)
        return result

    def step(self):
        result = super().step()
        for order in self.all_resources:
            if order.done and order.left_duration == 0 and not order.occupied:
                self.audit_event(order, "expiry", self.schedule.steps - 1)
        return result


def consistent_price_orders(order_num, graph):
    """Use the actual type for price, preserving every legacy RNG draw."""
    orders = []
    for _ in range(order_num):
        task_type = order_generator.get_order_type()
        order_generator.get_order_type()  # Consume the original second type draw.
        orders.append([task_type, order_generator.order_money(task_type), order_generator.order_process(),
                       order_generator.order_difficulty(), order_generator.order_position(graph)])
    return orders


def legacy_task_reference(graph):
    """Counterfactual task list without advancing any live random stream."""
    import random
    state = random.getstate()
    try:
        with patch.object(order_generator, "orders_list", LEGACY_ORDERS_LIST):
            return order_generator.all_orders_list(graph, False)
    finally:
        random.setstate(state)


@contextmanager
def repaired_runtime(consistent_prices=False):
    """One corrected model per process; restore the original binding on exit."""
    with patch.object(original_env, "ServiceAgent", AuditedService):
        if consistent_prices:
            with patch.object(order_generator, "orders_list", consistent_price_orders):
                yield LifecycleRepairedNetwork
        else:
            yield LifecycleRepairedNetwork


def export_audit(model, output, run_id):
    """Persist genuine cost events and exact lifecycle counters after the run."""
    for rows in (model.operating_cost_events, model.realized_revenues, model.lifecycle_events):
        for row in rows:
            row["run_id"] = run_id
    pd.DataFrame(model.operating_cost_events, columns=["run_id", "event_id", "step", "agent_id", "order_id", "category", "amount", "source"]).to_csv(output / "operating_cost_events.csv", index=False)
    pd.DataFrame(model.realized_revenues, columns=["run_id", "event_id", "step", "agent_id", "order_id", "amount", "source"]).to_csv(output / "realized_revenues.csv", index=False)
    pd.DataFrame(model.lifecycle_events, columns=["run_id", "order_id", "event", "step", "agent_id"]).to_csv(output / "lifecycle_events.csv", index=False)
    events = pd.DataFrame(model.lifecycle_events)
    report = {"run_id": run_id, "contract_id_mismatches": 0, "duplicate_fulfillments": 0,
              "actual_completed_orders": int((events.event == "completion").sum()),
              "matched_orders": int((events.event == "match").sum()),
              "actual_operating_cost": sum(e["amount"] for e in model.operating_cost_events),
              "realized_revenue": sum(e["amount"] for e in model.realized_revenues)}
    save_json(output / "audit_integrity.json", report)
    coverage = {"complete": True, "start_step": 0, "end_step_inclusive": int(model.schedule.steps),
                "categories": ["processing", "movement", "operating_idle", "operating_deferred", "other"],
                "zero_other_cost_reason": "Original ServiceAgent has only four explicit operating debit operations",
                "source_files": [{"path": name, "sha256": sha256(output / name)} for name in
                                 ("operating_cost_events.csv", "lifecycle_events.csv", "realized_revenues.csv", "simulation.log")]}
    return report, coverage
