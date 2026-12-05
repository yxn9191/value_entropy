"""Online common operating-expense recognition, without changing utility functions."""

def service_class(original,enabled=True):
    class UniformService(original):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs);self._paid_idle_steps=set()
            if not hasattr(self.model,'uniform_contracts'):
                self.model.uniform_contracts=[];self.model.uniform_records={}

        def _book_idle(self,t):
            model=self.model;aid=str(self.unique_id);key=(int(t),aid)
            current=model.agent_matrix.setdefault(str(t),{}).get(aid)
            if current is not None and current[0]!=0:raise RuntimeError('Idle expense overlaps accepted contract forecast')
            model.agent_matrix[str(t)][aid]=[0.,float(self.daily_cost)]
            record=model.uniform_records.get(key)
            if record is None:
                record=dict(step=int(t),agent_id=aid,processing=0.,movement=0.,operating=float(self.daily_cost),reward=0.,cost=float(self.daily_cost))
                model.booked_components.append(record);model.uniform_records[key]=record
            else:record.update(processing=0.,movement=0.,operating=float(self.daily_cost),reward=0.,cost=float(self.daily_cost))

        def _pay_standby(self,t,reason):
            if t in self._paid_idle_steps:raise RuntimeError('Repeated same-day idle expense')
            self.energy-=self.daily_cost
            self.model.audit_charge(self,None,'operating_idle',self.daily_cost,reason)
            self._paid_idle_steps.add(t)

        def process_order(self):
            value,cost=super().process_order()
            if not enabled:return value,cost
            t=self.model.schedule.steps;key=(int(t),str(self.unique_id));record=self.model.booked_components[-1]
            assert record['agent_id']==str(self.unique_id) and record['step']==t
            self.model.uniform_records[key]=record
            if value:
                self.model.uniform_contracts.append(dict(agent_id=str(self.unique_id),order_id=str(self.order),start=int(t),end=int(self.order_end_time),daily_cost=float(self.daily_cost),forecast_operating=float(self.daily_cost_total)))
            elif t in self._paid_idle_steps:self._book_idle(t)
            else:
                # Keep native cost returned to the reward API, but do not invent an
                # expense for a future phase that has not physically occurred.
                self.model.agent_matrix[str(t)][str(self.unique_id)]=[0.,0.]
                record.update(processing=0.,movement=0.,operating=0.,reward=0.,cost=0.)
            return value,cost

        def step(self):
            if not enabled:return super().step()
            t=int(self.model.schedule.steps);completed=len(self.last_orders)
            # Original process_order would clear this failed candidate only after
            # the original step's idle-cash check. Clear it before that same check.
            if self.state==0 and self._contract_order is None and self.order and self.action==-1:self.order=None
            if not self.order:self._paid_idle_steps.add(t)  # Native step performs the cash debit.
            elif self.state==0 and self._contract_order is None and self.intelligence_level==2:
                self._pay_standby(t,'uniform idle: assigned RL contract starts only after next clock increment')
            super().step()
            if len(self.last_orders)>completed and t not in self._paid_idle_steps:
                self._pay_standby(t,'uniform idle: completion boundary is outside contract [start,end) forecast')
            if t in self._paid_idle_steps:self._book_idle(t)
    return UniformService
