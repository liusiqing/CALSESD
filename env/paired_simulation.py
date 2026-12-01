"""Place in env/paired_simulation.py. Fixed-z, batch-one continuations."""
from dataclasses import dataclass
from types import SimpleNamespace
import numpy as np
import torch
from .batch_env import BatchCVRPEnv
from .traffic import generate_traffic_matrix

PUBLIC = ('current_nodes', 'vehicle_loads', 'dones', 'terminated',
          'truncated', 'steps', 'visited_masks', 'revealed_masks',
          'expected_demands_tensor')

@dataclass(frozen=True)
class Rollout:
    cost: float
    completed: bool
    actions: tuple[int, ...]

    @property
    def steps(self):
        return len(self.actions)

class TrafficTape:
    def __init__(self, state, generator):
        self.state = state
        self.generator = generator
        self.matrices = [state.distance_matrix.copy()]

    def at(self, clock):
        s = self.state
        i = clock // s.traffic_update_interval - s.step_count // s.traffic_update_interval
        while len(self.matrices) <= i:
            self.matrices.append(generate_traffic_matrix(
                self.matrices[-1], s.baseline_distance_matrix,
                beta=s.traffic_transition_beta, noise_std=s.traffic_noise_std,
                trend=s.traffic_trend, generator=self.generator,
                mode=s.traffic_trend_mode, ratio=s.traffic_trend_ratio))
        return self.matrices[i]

class BranchWorld(SimpleNamespace):
    def _advance_traffic_if_due(self):
        self.step_count += 1
        self.distance_matrix = self.tape.at(self.step_count)

class Scenario:
    def __init__(self, public, demand, generator):
        self.public = public
        self.demand = demand
        self.tape = TrafficTape(public.world, generator)

    def branch(self):
        p = self.public
        world = BranchWorld(**vars(p.world), tape=self.tape)
        b = BatchCVRPEnv(world, 1, max_steps=p.max_steps)
        b.norm_capacity, b.norm_dist = p.norm_capacity, p.norm_dist
        b.failure_penalty = p.failure_penalty
        b.customer_mask = p.customer_mask.clone()
        for name, value in p.tensors.items():
            setattr(b, name, value.clone())
        b.actual_demands_tensor = self.demand.clone()
        b.total_costs = torch.zeros_like(b.vehicle_loads)
        b._update_edge_attr()
        return b

def _public(live, row):
    if live.max_steps is None or live.max_steps < 1:
        raise ValueError('A finite positive max_steps is required')
    if not 0 <= row < live.batch_size or bool(live.dones[row]):
        raise ValueError('Expected an active row')
    w = live.env
    keys = ('device', 'num_nodes', 'vehicle_capacity', 'grid_size', 'depot',
            'step_count', 'traffic_update_interval', 'traffic_transition_beta',
            'traffic_noise_std', 'traffic_trend', 'traffic_trend_mode',
            'traffic_trend_ratio', 'demand_noise_std')
    world = SimpleNamespace(**{k: getattr(w, k) for k in keys},
        max_steps=live.max_steps, demand_mode=getattr(w, 'demand_mode', None),
        edge_index=w.edge_index.clone(), coords=w.coords.copy(),
        baseline_distance_matrix=w.baseline_distance_matrix.copy(),
        distance_matrix=w.distance_matrix.copy())
    tensors = {k: getattr(live, k)[row:row+1].clone() for k in PUBLIC}
    # Index before reading: no copy of unrevealed demand or live RNG state.
    known = tensors['revealed_masks'][0] & live.customer_mask
    revealed = tensors['expected_demands_tensor'].clone()
    revealed[0, known] = live.actual_demands_tensor[row, known]
    return SimpleNamespace(world=world, tensors=tensors, revealed=revealed,
        customer_mask=live.customer_mask.clone(), max_steps=live.max_steps,
        norm_capacity=live.norm_capacity, norm_dist=live.norm_dist,
        failure_penalty=live.failure_penalty)

class OnlineFutures:
    """Only public fields survive capture; no reference to the live simulator."""
    def __init__(self, live, row, *, seed):
        if seed < 0:
            raise ValueError('seed must be nonnegative')
        self.public = _public(live, row)
        self.seed = seed

    def _scenario(self, stream, scenario_id):
        if scenario_id < 0:
            raise ValueError('scenario_id must be nonnegative')
        demand_seed, traffic_seed = np.random.SeedSequence(
            self.seed, spawn_key=(stream, scenario_id)).spawn(2)
        p = self.public
        demand = p.revealed.clone()
        hidden = p.customer_mask & ~p.tensors['revealed_masks'][0]
        if p.world.demand_mode != 'uchoa':
            means = demand[0, hidden].cpu().numpy()
            draws = np.random.default_rng(demand_seed).normal(means, p.world.demand_noise_std)
            draws = np.clip(np.rint(draws), 1, p.world.vehicle_capacity)
            demand[0, hidden] = torch.as_tensor(draws, device=demand.device, dtype=demand.dtype)
        g = torch.Generator(device='cpu').manual_seed(int(traffic_seed.generate_state(1, dtype=np.uint64)[0]))
        return Scenario(p, demand, g)

    def selection(self, scenario_id):
        return self._scenario(0, scenario_id)

    def evaluation(self, scenario_id):
        return self._scenario(1, scenario_id)

def offline_counterfactual(live, row):
    """Privileged path. Never pass its Scenario to the online selector."""
    p = _public(live, row)
    g = torch.Generator(device='cpu')
    g.set_state(live.env._torch_generator.get_state())
    return Scenario(p, live.actual_demands_tensor[row:row+1].clone(), g)

@torch.inference_mode()
def rollout(scenario, z, act):
    """act(state, legal_mask, z) returns one greedy node. Set actor.eval()."""
    b = scenario.branch()
    actions = []
    state = b.get_batch_state()
    while not bool(b.dones[0]):
        mask = b.action_mask()
        action = int(act(state, mask, z))
        state, _, _ = b.step([action], action_mask=mask)
        actions.append(action)
    completed = bool(b.terminated[0])
    cost = float(b.total_costs[0])
    if not completed:
        remaining = int((~b.visited_masks[0] & b.customer_mask).sum())
        cost += b.norm_dist * b.failure_penalty * (remaining + 1)
    return Rollout(cost, completed, tuple(actions))

def paired_rollouts(scenario, z0, candidates, act):
    """One baseline per scenario. Positive gain means lower remaining cost."""
    baseline = rollout(scenario, z0, act)
    results = [rollout(scenario, z, act) for z in candidates]
    return baseline, results, [baseline.cost - r.cost for r in results]

def select_online(futures, z0, candidates, act, *, n_selection, min_gain=0.0):
    """Uniform allocation reference; return None for keep, else candidate index."""
    candidates = tuple(candidates)
    if n_selection < 1 or not np.isfinite(min_gain) or min_gain < 0:
        raise ValueError('Invalid selection count or gain threshold')
    if not candidates:
        return None, [], 0
    gains, steps = [], 0
    for i in range(n_selection):
        old, new, delta = paired_rollouts(futures.selection(i), z0, candidates, act)
        gains.append(delta)
        steps += old.steps + sum(r.steps for r in new)
    means = np.mean(gains, axis=0)
    best = int(means.argmax())
    return (best if means[best] > min_gain else None), means.tolist(), steps

def evaluate_online(futures, z0, chosen_z, act, *, n_evaluation):
    """Call only after selection is fixed. None means keep."""
    if n_evaluation < 1:
        raise ValueError('n_evaluation must be positive')
    output = []
    for i in range(n_evaluation):
        scenario = futures.evaluation(i)
        old = rollout(scenario, z0, act)
        new = old if chosen_z is None else rollout(scenario, chosen_z, act)
        output.append((old, new, old.cost - new.cost))
    return output
