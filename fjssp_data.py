"""Data model, defaults, validation, and Excel input template for the fixed FJSSP case."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import math
import re
from typing import Any

JOBS = [f"J{i}" for i in range(1, 9)]
OPS = ["O1", "O2", "O3"]
MACHINES = [f"M{i}" for i in range(1, 7)]
FAMILIES = ["A", "B", "C", "D"]
ELIGIBLE = {"O1": ["M1", "M2"], "O2": ["M3", "M4"], "O3": ["M5", "M6"]}


def job_type_of(job_id: str) -> str | None:
    """Return the J1–J8 product type for a type ID or expanded order ID."""
    if job_id in JOBS:
        return job_id
    match=re.fullmatch(r"(J[1-8])-(\d+)", str(job_id))
    return match.group(1) if match else None


@dataclass
class ProblemData:
    routes: dict[str, list[str]]
    families: dict[str, str]
    processing: dict[tuple[str, str, str], float]
    due: dict[str, tuple[float, float]]
    setup: dict[tuple[str, str], float]
    initial_setup: float = 1.0
    weights: dict[str, float] | None = None
    eligible: dict[str, list[str]] | None = None

    def __post_init__(self):
        if self.weights is None:
            self.weights = {"w_T": 1.0, "w_E": 0.4, **{j: 1.0 for j in JOBS}}
        if self.eligible is None:
            self.eligible = deepcopy(ELIGIBLE)

    @property
    def jobs(self) -> list[str]:
        """Selected order instances, ordered by type then instance number."""
        return sorted(self.routes, key=lambda job: (JOBS.index(job_type_of(job)) if job_type_of(job) in JOBS else 99,
                                                   int(job.rsplit("-",1)[1]) if job_type_of(job) and job!=job_type_of(job) else 0))


def default_data() -> ProblemData:
    routes = {
        "J1": ["O1", "O2", "O3"], "J2": ["O2", "O3", "O1"],
        "J3": ["O1", "O3", "O2"], "J4": ["O3", "O2", "O1"],
        "J5": ["O2", "O1", "O3"], "J6": ["O3", "O1", "O2"],
        "J7": ["O1", "O2", "O3"], "J8": ["O2", "O3", "O1"],
    }
    families = dict(zip(JOBS, ["A", "B", "A", "C", "B", "D", "C", "D"]))
    raw = {
        "J1": ((6,7),(5,6),(7,6)), "J2": ((7,6),(6,5),(6,7)),
        "J3": ((5,6),(7,6),(6,5)), "J4": ((8,7),(5,6),(7,8)),
        "J5": ((6,8),(6,7),(5,6)), "J6": ((7,8),(8,7),(6,7)),
        "J7": ((6,7),(7,8),(8,7)), "J8": ((8,6),(6,7),(7,6)),
    }
    processing = {}
    for j in JOBS:
        for oi, op in enumerate(OPS):
            for mi, machine in enumerate(ELIGIBLE[op]):
                processing[(j, op, machine)] = raw[j][oi][mi]
    due_raw = [(18,25),(20,28),(19,26),(22,30),(19,27),(23,32),(22,31),(21,29)]
    setup_matrix = [[0,3,4,2],[2,0,3,4],[4,2,0,3],[3,4,2,0]]
    setup = {(a,b): setup_matrix[i][k] for i,a in enumerate(FAMILIES) for k,b in enumerate(FAMILIES)}
    return ProblemData(routes, families, processing, dict(zip(JOBS,due_raw)), setup)


def expand_job_quantities(data: ProblemData, quantities: dict[str,int]) -> ProblemData:
    """Expand selected product types into separately scheduled orders.

    Each copy inherits its type's route, family, processing times and due window.
    A type with one copy keeps its plain ID (for example J3); repeated copies use
    IDs such as J1-1 and J1-2.
    """
    routes={}; families={}; due={}; processing={}; weights={"w_T":data.weights["w_T"],"w_E":data.weights["w_E"]}
    for job_type in data.jobs:
        count=int(quantities.get(job_type,0))
        if count<0: raise ValueError(f"Số lượng {job_type} không được âm.")
        ids=[job_type] if count==1 else [f"{job_type}-{i}" for i in range(1,count+1)]
        for order_id in ids:
            routes[order_id]=list(data.routes[job_type])
            families[order_id]=data.families[job_type]
            due[order_id]=tuple(data.due[job_type])
            weights[order_id]=float(data.weights.get(job_type,1.0))
            for operation in OPS:
                for machine in data.eligible[operation]:
                    processing[(order_id,operation,machine)]=data.processing[(job_type,operation,machine)]
    return ProblemData(routes,families,processing,due,dict(data.setup),data.initial_setup,weights,dict(data.eligible))


def validate_data(d: ProblemData) -> list[str]:
    errors=[]
    jobs=set(d.routes)
    job_types={job:job_type_of(job) for job in jobs}
    if not jobs: errors.append("Jobs_Routes: cần chọn ít nhất một công việc trong J1–J8.")
    if any(kind is None for kind in job_types.values()): errors.append("Jobs_Routes: mã phải là J1–J8 hoặc mã đơn mở rộng như J1-1.")
    if set(d.families) != jobs: errors.append("Jobs_Routes: cần đúng một nhóm sản phẩm cho mỗi công việc đã chọn.")
    if set(d.due) != jobs: errors.append("Due_Windows: cần đúng một cửa sổ giao hàng cho mỗi công việc đã chọn.")
    for j in d.jobs:
        route=d.routes.get(j,[])
        if len(route)!=3 or set(route)!=set(OPS): errors.append(f"Jobs_Routes, {j}, route: phải gồm O1, O2, O3 mỗi loại đúng một lần.")
        if d.families.get(j) not in FAMILIES: errors.append(f"Jobs_Routes, {j}, family: phải là A, B, C hoặc D.")
    if set(d.eligible or {}) != set(OPS): errors.append("Eligible_Machines: cần đúng các loại công đoạn O1, O2, O3.")
    for op in OPS:
        machines=(d.eligible or {}).get(op,[])
        if not machines: errors.append(f"Eligible_Machines, {op}: cần ít nhất một máy đủ điều kiện.")
        if len(machines)!=len(set(machines)): errors.append(f"Eligible_Machines, {op}: máy bị lặp.")
        if any(m not in MACHINES for m in machines): errors.append(f"Eligible_Machines, {op}: mã máy phải thuộc M1–M6.")
    expected={(j,o,m) for j in d.jobs for o in OPS for m in (d.eligible or {}).get(o,[])}
    if set(d.processing)-expected: errors.append("Processing_Times: có tổ hợp công việc–công đoạn–máy ngoài danh sách hợp lệ.")
    for key in sorted(expected-set(d.processing)):
        errors.append(f"Processing_Times, {key}: thiếu thời gian gia công.")
    for key,value in d.processing.items():
        if key not in expected: errors.append(f"Processing_Times, {key}: máy không khả thi hoặc mã không hợp lệ.")
        try:
            if not math.isfinite(float(value)): errors.append(f"Processing_Times, {key}: phải là số hữu hạn.")
            elif float(value)<0: errors.append(f"Processing_Times, {key}: thời gian không được âm.")
        except (TypeError,ValueError): errors.append(f"Processing_Times, {key}: phải là số.")
    for j in d.jobs:
        try:
            a,b=d.due[j]
            if not math.isfinite(float(a)) or not math.isfinite(float(b)): errors.append(f"Due_Windows, {j}: thời điểm phải là số hữu hạn.")
            elif float(a)>float(b): errors.append(f"Due_Windows, {j}: a_j phải nhỏ hơn hoặc bằng b_j.")
        except (KeyError,TypeError,ValueError): errors.append(f"Due_Windows, {j}: cần có a_j và b_j dạng số.")
    expected_setup={(a,b) for a in FAMILIES for b in FAMILIES}
    if set(d.setup)-expected_setup: errors.append("Setup_Matrix: có cặp nhóm sản phẩm không hợp lệ.")
    for key in sorted(expected_setup-set(d.setup)): errors.append(f"Setup_Matrix, {key}: thiếu cặp nhóm.")
    for key,value in d.setup.items():
        try:
            if not math.isfinite(float(value)): errors.append(f"Setup_Matrix, {key}: phải là số hữu hạn.")
            elif float(value)<0: errors.append(f"Setup_Matrix, {key}: thời gian không được âm.")
        except (TypeError,ValueError): errors.append(f"Setup_Matrix, {key}: phải là số.")
    try:
        if not math.isfinite(float(d.initial_setup)): errors.append("Setup_Matrix, initial_setup: phải là số hữu hạn.")
        elif float(d.initial_setup)<0: errors.append("Setup_Matrix, initial_setup: không được âm.")
    except (TypeError,ValueError): errors.append("Setup_Matrix, initial_setup: phải là số.")
    for k,v in (d.weights or {}).items():
        try:
            if not math.isfinite(float(v)): errors.append(f"Weights, {k}: phải là số hữu hạn.")
            elif float(v)<0: errors.append(f"Weights, {k}: trọng số không được âm.")
        except (TypeError,ValueError): errors.append(f"Weights, {k}: phải là số.")
    return errors


def dataframes(d: ProblemData):
    import pandas as pd
    jobs=pd.DataFrame([{"job_id":j,"route":" > ".join(d.routes[j]),"family":d.families[j]} for j in d.jobs])
    eligible=pd.DataFrame([{"operation_type":o,"eligible_machines":", ".join(d.eligible[o])} for o in OPS])
    times=pd.DataFrame([{"job_id":j,"operation_type":o,"machine_id":m,"processing_time":d.processing[(j,o,m)]} for j in d.jobs for o in OPS for m in d.eligible[o]])
    due=pd.DataFrame([{"job_id":j,"a_j":d.due[j][0],"b_j":d.due[j][1]} for j in d.jobs])
    setup=pd.DataFrame([{"from_family":a,"to_family":b,"setup_time":d.setup[(a,b)]} for a in FAMILIES for b in FAMILIES])
    params=pd.DataFrame(
        [{"parameter":"initial_setup","value":d.initial_setup},
         {"parameter":"w_T","value":d.weights["w_T"]},
         {"parameter":"w_E","value":d.weights["w_E"]}]
        +[{"parameter":f"w_{j}","value":d.weights.get(j,1.0)} for j in d.jobs]
        +[{"parameter":k,"value":v} for k,v in {
            "population_size":40,"tournament_size":3,"pc":0.8,
            "pm_os":0.1,"pm_ms":0.1,"elitism":2,
            "max_generations":500,"stagnation_limit":100,
            "tabu_individuals":1,"tabu_tenure":5,"tabu_iterations":5,
        }.items()]
    )
    return {"Jobs_Routes":jobs,"Eligible_Machines":eligible,"Processing_Times":times,"Due_Windows":due,"Setup_Matrix":setup,"GA_Parameters":params}


def from_dataframes(frames: dict[str, Any]) -> ProblemData:
    routes={}; families={}
    for _,r in frames["Jobs_Routes"].iterrows():
        j=str(r["job_id"]).strip(); routes[j]=[x.strip() for x in str(r["route"]).replace("→",">").split(">")]; families[j]=str(r["family"]).strip()
    processing={(str(r.job_id).strip(),str(r.operation_type).strip(),str(r.machine_id).strip()):float(r.processing_time) for _,r in frames["Processing_Times"].iterrows()}
    due={str(r.job_id).strip():(float(r.a_j),float(r.b_j)) for _,r in frames["Due_Windows"].iterrows()}
    setup={(str(r.from_family).strip(),str(r.to_family).strip()):float(r.setup_time) for _,r in frames["Setup_Matrix"].iterrows()}
    initial=1.0; weights={"w_T":1.0,"w_E":0.4,**{j:1.0 for j in JOBS}}
    if "GA_Parameters" in frames:
        for _,r in frames["GA_Parameters"].iterrows():
            if r.parameter=="initial_setup": initial=float(r.value)
            if r.parameter in weights: weights[str(r.parameter)]=float(r.value)
            if str(r.parameter).startswith("w_J") and str(r.parameter)[2:] in JOBS: weights[str(r.parameter)[2:]]=float(r.value)
    eligible={str(r.operation_type).strip():[x.strip() for x in str(r.eligible_machines).replace(";",",").split(",") if x.strip()] for _,r in frames["Eligible_Machines"].iterrows()}
    return ProblemData(routes,families,processing,due,setup,initial,weights,eligible)
