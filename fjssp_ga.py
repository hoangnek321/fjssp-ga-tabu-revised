"""Genetic algorithm and append-only schedule decoder for the specified FJSSP."""
from __future__ import annotations
from collections import Counter, defaultdict
from dataclasses import dataclass
import random, time
from typing import Callable
import pandas as pd
from fjssp_data import OPS, MACHINES, ProblemData


@dataclass
class Individual:
    os: list[str]
    ms: dict[tuple[str,str],str]
    z: float = float("inf")


@dataclass
class Evaluation:
    schedule: pd.DataFrame
    jobs: pd.DataFrame
    z: float


@dataclass
class GAResult:
    best: Individual
    evaluation: Evaluation
    history: pd.DataFrame
    generations: int
    elapsed: float
    seed: int
    reason: str


def decode_os_to_operations(os: list[str], data: ProblemData) -> list[tuple[str,str]]:
    count=Counter(); operations=[]
    for j in os:
        count[j]+=1
        if j not in data.routes or count[j]>len(data.routes[j]): raise ValueError(f"OS không hợp lệ tại {j}.")
        operations.append((j,data.routes[j][count[j]-1]))
    return operations


def initialize_ms(data: ProblemData, rng: random.Random) -> dict[tuple[str,str],str]:
    return {(j,o):rng.choice(data.eligible[o]) for j in data.jobs for o in OPS}


def evaluate_objective(completion: dict[str,float], data: ProblemData):
    rows=[]; z=0.0
    for j in data.jobs:
        c=completion[j]; a,b=data.due[j]
        early=max(0.0,a-c); tardy=max(0.0,c-b)
        contribution=float(data.weights.get(j,1.0))*(float(data.weights["w_T"])*tardy+float(data.weights["w_E"])*early)
        z+=contribution
        rows.append({"job_id":j,"C_j":c,"a_j":a,"b_j":b,"E_j":early,"T_j":tardy,"Z_contribution":contribution,"status":"Early" if early>0 else ("Late" if tardy>0 else "On time")})
    return float(z),pd.DataFrame(rows)


def decode_schedule(ind: Individual, data: ProblemData) -> Evaluation:
    ops=decode_os_to_operations(ind.os,data)
    job_ready={j:0.0 for j in data.jobs}; machine_ready={m:0.0 for m in MACHINES}; previous={m:None for m in MACHINES}
    completion_by_op={}; rows=[]; order=defaultdict(int)
    for position,(j,o) in enumerate(ops,1):
        m=ind.ms[(j,o)]
        if m not in data.eligible[o]: raise ValueError(f"Máy {m} không khả thi cho {j}-{o}.")
        ss=max(job_ready[j],machine_ready[m]); prev=previous[m]
        st=float(data.initial_setup) if prev is None else float(data.setup[(prev,data.families[j])])
        ps=ss+st; pt=float(data.processing[(j,o,m)]); end=ps+pt
        order[m]+=1
        rows.append({"OS_position":position,"job_id":j,"operation_type":o,"family":data.families[j],"machine_id":m,"machine_order":order[m],"setup_start":ss,"processing_start":ps,"completion":end,"setup_time":st,"processing_time":pt})
        job_ready[j]=end; machine_ready[m]=end; previous[m]=data.families[j]; completion_by_op[(j,o)]=end
    last={j:data.routes[j][-1] for j in data.jobs}; completion={j:completion_by_op[(j,last[j])] for j in data.jobs}
    z,jobs=evaluate_objective(completion,data)
    return Evaluation(pd.DataFrame(rows),jobs,z)


def validate_schedule(ind: Individual, ev: Evaluation, data: ProblemData) -> list[str]:
    errors=[]
    expected_genes={j:len(data.routes[j]) for j in data.jobs}
    expected_ops={(j,o) for j in data.jobs for o in OPS}
    expected_count=sum(expected_genes.values())
    if len(ind.os)!=expected_count or Counter(ind.os)!=Counter(expected_genes): errors.append(f"OS phải có {expected_count} gene; mỗi công việc đã chọn xuất hiện 3 lần.")
    if set(ind.ms)!=expected_ops: errors.append(f"MS phải có đúng {len(expected_ops)} khóa cho các công việc đã chọn.")
    for (j,o),m in ind.ms.items():
        if o in (data.eligible or {}) and m not in data.eligible[o]: errors.append(f"MS không khả thi: {j}-{o} -> {m}.")
    sch=ev.schedule
    if len(sch)!=expected_count: errors.append(f"Lịch phải có {expected_count} công đoạn."); return errors
    for j in data.jobs:
        jobops=sch[sch.job_id==j]
        for a,b in zip(data.routes[j],data.routes[j][1:]):
            ra=jobops[jobops.operation_type==a]; rb=jobops[jobops.operation_type==b]
            if ra.empty or rb.empty or float(rb.iloc[0].setup_start)<float(ra.iloc[0].completion)-1e-9: errors.append(f"Vi phạm tuyến công nghệ {j}: {a} trước {b}.")
    for m, group in sch.groupby("machine_id"):
        group=group.sort_values("machine_order")
        prior_end=None
        for _,r in group.iterrows():
            if prior_end is not None and float(r.setup_start)<prior_end-1e-9: errors.append(f"Lịch máy {m} bị chồng lấn.")
            prior_end=float(r.completion)
    if abs(ev.z-evaluate_objective(dict(zip(ev.jobs.job_id,ev.jobs.C_j)),data)[0])>1e-8: errors.append("Z không nhất quán với bảng công việc.")
    return errors


def initialize_population(n: int,data: ProblemData,rng: random.Random):
    population=[]
    for _ in range(n):
        os=[j for j in data.jobs for _ in range(len(data.routes[j]))]; rng.shuffle(os)
        ind=Individual(os,initialize_ms(data,rng)); ind.z=decode_schedule(ind,data).z; population.append(ind)
    return population


def tournament_selection(population, k:int, rng:random.Random, exclude=None):
    candidates=[x for x in population if x is not exclude]
    return min(rng.sample(candidates,min(k,len(candidates))),key=lambda x:x.z)


def repair_os(os:list[str], origins:list[str], rng:random.Random, jobs:list[str]):
    while True:
        counts=Counter(os)
        excess_jobs=[j for j in jobs if counts[j]>3]
        deficits=[j for j in jobs for _ in range(max(0,3-counts[j]))]
        if not excess_jobs: break
        job=rng.choice(excess_jobs)
        position=rng.choice([i for i,value in enumerate(os) if value==job])
        os[position]=rng.choice(deficits); origins[position]="REPAIR"
    return os,origins


def crossover_os_one_point(p1:Individual,p2:Individual,pc:float,rng:random.Random,jobs:list[str]):
    if rng.random()<pc and len(p1.os)>1:
        size=len(p1.os); c=rng.randint(1,size-1)
        children=[(p1.os[:c]+p2.os[c:],["P1"]*c+["P2"]*(size-c)),(p2.os[:c]+p1.os[c:],["P2"]*c+["P1"]*(size-c))]
    else: children=[(p1.os.copy(),["P1"]*len(p1.os)),(p2.os.copy(),["P2"]*len(p2.os))]
    return [repair_os(os,org,rng,jobs) for os,org in children]


def inherit_ms_by_gene_origin(os,origins,p1,p2,data,rng):
    counts=Counter(); ms={}
    for j,origin in zip(os,origins):
        counts[j]+=1; o=data.routes[j][counts[j]-1]; key=(j,o)
        if origin=="P1": ms[key]=p1.ms[key]
        elif origin=="P2": ms[key]=p2.ms[key]
        else: ms[key]=rng.choice(data.eligible[o])
    return ms


def mutate_os(os,origins,pm,rng):
    if rng.random()<pm:
        pairs=[(i,j) for i in range(len(os)) for j in range(i+1,len(os)) if os[i]!=os[j]]
        if pairs:
            i,j=rng.choice(pairs); os[i],os[j]=os[j],os[i]; origins[i],origins[j]=origins[j],origins[i]


def mutate_ms(ms,pm,rng,data):
    if rng.random()<pm:
        j,o=rng.choice(list(ms)); choices=[m for m in data.eligible[o] if m!=ms[(j,o)]]
        if choices: ms[(j,o)]=rng.choice(choices)


def tabu_improve(individual, data, iterations: int, tenure: int, rng: random.Random,
                 candidate_limit: int = 30):
    """Apply a short tabu search to one feasible OS/MS individual."""
    current=Individual(individual.os.copy(),individual.ms.copy(),individual.z)
    best=Individual(current.os.copy(),current.ms.copy(),current.z)
    tabu_until={}

    for step in range(1,iterations+1):
        moves=[]
        # Swapping different order IDs preserves each order's count and route order.
        for i in range(len(current.os)):
            for j in range(i+1,len(current.os)):
                if current.os[i]!=current.os[j]:
                    moves.append(("OS",i,j,current.os[i],current.os[j]))
        # Machine reassignment is restricted to eligible alternatives.
        for (job,operation),machine in current.ms.items():
            for alternative in data.eligible[operation]:
                if alternative!=machine:
                    moves.append(("MS",job,operation,machine,alternative))
        if not moves:
            break
        if len(moves)>candidate_limit:
            moves=rng.sample(moves,candidate_limit)

        candidates=[]
        for move in moves:
            if move[0]=="OS":
                _,i,j,job_i,job_j=move
                os=current.os.copy(); os[i],os[j]=os[j],os[i]
                ms=current.ms.copy()
                signature=("OS",i,j,job_i,job_j)
            else:
                _,job,operation,old_machine,new_machine=move
                os=current.os.copy(); ms=current.ms.copy()
                ms[(job,operation)]=new_machine
                signature=("MS",job,operation,old_machine,new_machine)
            candidate=Individual(os,ms)
            candidate.z=decode_schedule(candidate,data).z
            is_tabu=tabu_until.get(signature,0)>step
            if is_tabu and candidate.z>=best.z-1e-12:
                continue  # Aspiration: a new best may override the tabu restriction.
            candidates.append((candidate,move))

        if not candidates:
            break
        current,accepted_move=min(candidates,key=lambda item:item[0].z)
        if accepted_move[0]=="OS":
            _,i,j,job_i,job_j=accepted_move
            # Forbid immediately swapping the same two labels back at these positions.
            signature=("OS",i,j,job_j,job_i)
        else:
            _,job,operation,old_machine,new_machine=accepted_move
            signature=("MS",job,operation,new_machine,old_machine)
        tabu_until[signature]=step+tenure+1
        if current.z<best.z-1e-12:
            best=Individual(current.os.copy(),current.ms.copy(),current.z)

    # Return best-so-far so local search never worsens the offspring kept by GA.
    return best


def create_next_generation(population,data,params,rng):
    n=params["population_size"]; elite_n=params["elitism"]; children=[]
    while len(children)<n-elite_n:
        p1=tournament_selection(population,params["tournament_size"],rng)
        p2=tournament_selection(population,params["tournament_size"],rng,p1)
        for os,origins in crossover_os_one_point(p1,p2,params["pc"],rng,data.jobs):
            mutate_os(os,origins,params["pm_os"],rng)
            ms=inherit_ms_by_gene_origin(os,origins,p1,p2,data,rng)
            mutate_ms(ms,params["pm_ms"],rng,data)
            child=Individual(os,ms); child.z=decode_schedule(child,data).z; children.append(child)
    tabu_count=min(int(params.get("tabu_individuals",0)),len(children))
    if tabu_count>0:
        ranked=sorted(range(len(children)),key=lambda i:children[i].z)[:tabu_count]
        for index in ranked:
            children[index]=tabu_improve(
                children[index],data,
                iterations=int(params.get("tabu_iterations",5)),
                tenure=int(params.get("tabu_tenure",5)),
                rng=rng,
            )
    return sorted(population,key=lambda x:x.z)[:elite_n]+children[:n-elite_n]


def run_ga(data:ProblemData,params:dict,seed:int,stop_event=None,on_generation:Callable|None=None):
    rng=random.Random(seed); started=time.perf_counter(); population=initialize_population(params["population_size"],data,rng)
    best=min(population,key=lambda x:x.z); best=Individual(best.os.copy(),best.ms.copy(),best.z)
    history=[]; stagnant=0; reason="Maximum generations reached"; generations=0
    for gen in range(1,params["max_generations"]+1):
        if stop_event is not None and stop_event.is_set(): reason="Stopped by user"; break
        if gen>1:
            population=create_next_generation(population,data,params,rng)
            current=min(population,key=lambda x:x.z)
            if current.z<best.z-1e-12:
                best=Individual(current.os.copy(),current.ms.copy(),current.z); stagnant=0
            else: stagnant+=1
        generations=gen
        avg=sum(x.z for x in population)/len(population)
        history.append({"generation":gen,"best_so_far":best.z,"population_best":min(x.z for x in population),"population_average":avg})
        if on_generation: on_generation(gen,params["max_generations"],best.z,avg,time.perf_counter()-started)
        if stagnant>=params["stagnation_limit"]: reason="No improvement for stagnation limit generations"; break
    ev=decode_schedule(best,data)
    errs=validate_schedule(best,ev,data)
    if errs: raise RuntimeError("Best schedule failed validation: "+"; ".join(errs))
    return GAResult(best,ev,pd.DataFrame(history),generations,time.perf_counter()-started,seed,reason)
