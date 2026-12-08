from __future__ import annotations

from io import BytesIO
import hashlib
import secrets

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from fjssp_data import JOBS, dataframes, default_data, expand_job_quantities, from_dataframes, validate_data
from fjssp_experiments import MAX_SEED, export_history, parse_seeds, record_run, summarize_runs
from fjssp_ga import run_ga


st.set_page_config(
    page_title="FJSSP · Điều độ bằng GA–TS",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

DEFAULT_PARAMS = {
    "population_size": 40,
    "tournament_size": 3,
    "pc": 0.8,
    "pm_os": 0.1,
    "pm_ms": 0.1,
    "elitism": 2,
    "max_generations": 500,
    "stagnation_limit": 100,
    "tabu_individuals": 1,
    "tabu_tenure": 5,
    "tabu_iterations": 5,
}
SHEET_COLUMNS = {
    "Jobs_Routes": ["job_id", "route", "family"],
    "Eligible_Machines": ["operation_type", "eligible_machines"],
    "Processing_Times": ["job_id", "operation_type", "machine_id", "processing_time"],
    "Due_Windows": ["job_id", "a_j", "b_j"],
    "Setup_Matrix": ["from_family", "to_family", "setup_time"],
    "GA_Parameters": ["parameter", "value"],
}
SHEET_KEYS = {
    "Jobs_Routes": ["job_id"],
    "Eligible_Machines": ["operation_type"],
    "Processing_Times": ["job_id", "operation_type", "machine_id"],
    "Due_Windows": ["job_id"],
    "Setup_Matrix": ["from_family", "to_family"],
    "GA_Parameters": ["parameter"],
}


def _init_state() -> None:
    if "seed_history" not in st.session_state:
        st.session_state.seed_history = []
        st.session_state.history_excel = None
    if "source_frames" not in st.session_state:
        st.session_state.source_frames = dataframes(default_data())
        st.session_state.source_name = "Dữ liệu mẫu"
        st.session_state.source_digest = "sample"
        st.session_state.input_error = ""
        for job in JOBS:
            st.session_state[f"include_{job}"] = True
            st.session_state[f"quantity_{job}"] = 1


def _validate_workbook(frames: dict[str, pd.DataFrame]) -> list[str]:
    errors = []
    for name, columns in SHEET_COLUMNS.items():
        if name not in frames:
            errors.append(f"Thiếu trang tính **{name}**.")
            continue
        frame = frames[name]
        missing = [column for column in columns if column not in frame.columns]
        if missing:
            errors.append(f"{name}: thiếu cột {', '.join(missing)}.")
            continue
        for column in columns:
            values = frame[column]
            if name == "GA_Parameters" and column == "value":
                seed_rows = frame["parameter"].astype(str).str.strip().eq("seed")
                values = values[~seed_rows]
            if values.isna().any() or values.map(lambda value: isinstance(value, str) and not value.strip()).any():
                errors.append(f"{name}: cột {column} có ô trống.")
        key = SHEET_KEYS[name]
        if frame.duplicated(key, keep=False).any():
            errors.append(f"{name}: có dòng bị trùng khóa {', '.join(key)}.")
    return errors


def _load_workbook(uploaded) -> None:
    if uploaded is None:
        return
    content = uploaded.getvalue()
    digest = hashlib.sha256(content).hexdigest()
    if digest == st.session_state.source_digest:
        return
    try:
        frames = pd.read_excel(BytesIO(content), sheet_name=None)
        errors = _validate_workbook(frames)
        if errors:
            st.session_state.input_error = "\n".join(errors)
            return
        data = from_dataframes(frames)
        errors = validate_data(data)
        if errors:
            st.session_state.input_error = "\n".join(errors)
            return
        st.session_state.source_frames = frames
        st.session_state.source_name = uploaded.name
        st.session_state.source_digest = digest
        st.session_state.input_error = ""
        available = set(data.jobs)
        for job in JOBS:
            st.session_state[f"include_{job}"] = job in available
            st.session_state[f"quantity_{job}"] = 1 if job in available else 0
    except Exception as exc:
        st.session_state.input_error = f"Không đọc được tệp Excel: {exc}"


def _use_sample() -> None:
    st.session_state.source_frames = dataframes(default_data())
    st.session_state.source_name = "Dữ liệu mẫu"
    st.session_state.source_digest = "sample"
    st.session_state.input_error = ""
    for job in JOBS:
        st.session_state[f"include_{job}"] = True
        st.session_state[f"quantity_{job}"] = 1


def _workbook_template() -> bytes:
    output = BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        for name, frame in dataframes(default_data()).items():
            frame.to_excel(writer, sheet_name=name, index=False)
    return output.getvalue()


def _params_from_frames(frames: dict[str, pd.DataFrame]) -> dict:
    params = dict(DEFAULT_PARAMS)
    frame = frames.get("GA_Parameters")
    if frame is None or not {"parameter", "value"}.issubset(frame.columns):
        return params
    for row in frame.itertuples(index=False):
        key = str(row.parameter).strip()
        if key not in params:
            continue
        try:
            if key in {"population_size", "tournament_size", "elitism", "max_generations", "stagnation_limit", "tabu_individuals", "tabu_tenure", "tabu_iterations"}:
                params[key] = int(row.value)
            else:
                params[key] = float(row.value)
        except (TypeError, ValueError, OverflowError):
            continue
    return params


def _validate_ga(values: dict) -> list[str]:
    errors = []
    n, tournament, elite = values["population_size"], values["tournament_size"], values["elitism"]
    if n < 1:
        errors.append("Quần thể N phải là số nguyên dương.")
    if tournament < 2 or tournament > n:
        errors.append("Tournament phải nằm trong khoảng từ 2 đến N.")
    if elite < 0 or elite >= n:
        errors.append("Elitism phải từ 0 đến nhỏ hơn N.")
    if n - elite <= 0 or (n - elite) % 2:
        errors.append("N − Elitism phải là số dương chẵn để tạo đủ cặp con.")
    tabu_count = values.get("tabu_individuals", 0)
    if tabu_count < 1 or tabu_count > n - elite:
        errors.append("Số cá thể chạy Tabu phải nằm trong khoảng từ 1 đến N − Elitism.")
    if values.get("tabu_tenure", 1) < 1 or values.get("tabu_iterations", 1) < 1:
        errors.append("Bộ nhớ Tabu và số bước tìm kiếm phải lớn hơn 0.")
    for label in ("pc", "pm_os", "pm_ms"):
        if not 0 <= values[label] <= 1:
            errors.append(f"{label} phải nằm trong [0, 1].")
    if values["max_generations"] < 2:
        errors.append("Cần ít nhất 2 thế hệ để tạo thế hệ mới và chạy Tabu.")
    if values["stagnation_limit"] < 1:
        errors.append("Giới hạn không cải thiện phải lớn hơn 0.")
    return errors


def _export_results(bundle: dict) -> bytes:
    output = BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        bundle["result"].evaluation.schedule.to_excel(writer, sheet_name="Schedule", index=False)
        bundle["result"].evaluation.jobs.to_excel(writer, sheet_name="Jobs", index=False)
        bundle["result"].history.to_excel(writer, sheet_name="Convergence", index=False)
        params = {**bundle.get("params", {}), "seed": bundle["result"].seed}
        pd.DataFrame([{"parameter": key, "value": value} for key, value in params.items()]).to_excel(
            writer, sheet_name="Run_Parameters", index=False,
        )
    return output.getvalue()


def _gantt_figure(schedule: pd.DataFrame, dark: bool) -> go.Figure:
    colors = {"setup": "#e8bd9f", "processing": "#d97757"}
    figure = go.Figure()
    figure.add_trace(go.Bar(
        x=schedule["setup_time"], y=schedule["machine_id"], base=schedule["setup_start"],
        orientation="h", name="Setup", marker_color=colors["setup"],
        customdata=schedule[["job_id", "operation_type", "family", "setup_start", "processing_start"]],
        hovertemplate="%{customdata[0]} · %{customdata[1]}<br>Setup: %{customdata[3]:.1f} → %{customdata[4]:.1f}<br>Nhóm %{customdata[2]}<extra></extra>",
    ))
    figure.add_trace(go.Bar(
        x=schedule["processing_time"], y=schedule["machine_id"], base=schedule["processing_start"],
        orientation="h", name="Gia công", marker_color=colors["processing"],
        customdata=schedule[["job_id", "operation_type", "processing_start", "completion", "machine_order"]],
        text=[f"{row.job_id} · {row.operation_type}" if row.processing_time >= 4 else "" for row in schedule.itertuples()],
        textposition="inside", insidetextanchor="middle", textfont={"color": "white", "size": 11},
        hovertemplate="%{customdata[0]} · %{customdata[1]}<br>Gia công: %{customdata[2]:.1f} → %{customdata[3]:.1f}<br>Thứ tự máy: %{customdata[4]}<extra></extra>",
    ))
    figure.update_layout(
        barmode="overlay", height=390, margin={"l": 8, "r": 18, "t": 28, "b": 10},
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
        font={"color": "#cbd5e1" if dark else "#344054", "family": "Arial, Segoe UI, sans-serif"},
        xaxis={"title": "Thời gian (phút)", "gridcolor": "rgba(148,163,184,.18)", "zeroline": False},
        yaxis={"title": "", "categoryorder": "array", "categoryarray": [f"M{i}" for i in range(1, 7)], "autorange": "reversed"},
        legend={"orientation": "h", "y": 1.12, "x": 1, "xanchor": "right"},
        hoverlabel={"bgcolor": "#172033" if dark else "white", "font_color": "#f8fafc" if dark else "#172033"},
    )
    return figure


def _render_results(bundle: dict, dark: bool) -> None:
    result = bundle["result"]
    evaluation = result.evaluation
    late_count = int((evaluation.jobs["status"] == "Late").sum())
    on_time_count = int((evaluation.jobs["status"] == "On time").sum())
    st.markdown("<div class='section-kicker'>BÁO CÁO TỐI ƯU</div>", unsafe_allow_html=True)
    st.markdown("### Lịch chi tiết")
    record = bundle["record"]
    st.caption(f"Lượt #{record['run_id']} · Seed {result.seed} · {record['input_source']}")
    metric_cols = st.columns(4)
    metrics = [
        ("Giá trị mục tiêu Z", f"{evaluation.z:,.2f}", "Càng thấp càng tốt", "blue"),
        ("Đơn hàng", f"{len(evaluation.jobs)}", f"{len(evaluation.schedule)} công đoạn", "purple"),
        ("Đúng hạn", f"{on_time_count}", f"{late_count} đơn trễ", "green"),
        ("Thời gian chạy", f"{result.elapsed:.2f}s", f"{result.generations} thế hệ", "orange"),
    ]
    for col, (label, value, note, color) in zip(metric_cols, metrics):
        col.markdown(
            f"<div class='metric-card {color}'><div class='metric-label'>{label}</div>"
            f"<div class='metric-value'>{value}</div><div class='metric-note'>{note}</div></div>",
            unsafe_allow_html=True,
        )
    st.caption(f"Điều kiện dừng: {result.reason}")
    params = bundle["params"]
    st.caption(
        f"Tabu · {params['tabu_individuals']} cá thể mỗi thế hệ · "
        f"bộ nhớ {params['tabu_tenure']} bước · tối đa {params['tabu_iterations']} bước tìm kiếm mỗi cá thể"
    )

    result_tabs = st.tabs(["📊  Tổng quan", "📅  Lịch & Gantt", "🧾  Chi tiết đơn"])
    with result_tabs[0]:
        st.markdown("#### Đồ thị hội tụ")
        history = result.history
        convergence = go.Figure()
        convergence.add_trace(go.Scatter(
            x=history["generation"], y=history["best_so_far"], mode="lines", name="Z tốt nhất",
            line={"color": "#d97757", "width": 3}, fill="tozeroy", fillcolor="rgba(217,119,87,.12)",
            hovertemplate="Thế hệ %{x}<br>Z tốt nhất: %{y:.2f}<extra></extra>",
        ))
        convergence.add_trace(go.Scatter(
            x=history["generation"], y=history["population_average"], mode="lines", name="Z trung bình",
            line={"color": "#788c5d", "width": 2, "dash": "dot"},
            hovertemplate="Thế hệ %{x}<br>Z trung bình: %{y:.2f}<extra></extra>",
        ))
        convergence.update_layout(
            height=340, margin={"l": 8, "r": 18, "t": 12, "b": 8},
            plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
            font={"color": "#cbd5e1" if dark else "#344054", "family": "Arial, Segoe UI, sans-serif"},
            xaxis={"title": "Thế hệ", "gridcolor": "rgba(148,163,184,.18)", "zeroline": False},
            yaxis={"title": "Giá trị Z", "gridcolor": "rgba(148,163,184,.18)", "zeroline": False},
            legend={"orientation": "h", "y": 1.12, "x": 1, "xanchor": "right"},
        )
        st.plotly_chart(convergence, use_container_width=True, config={"displaylogo": False})
        st.caption("Đường cam là Z tốt nhất tích lũy. Đường xanh nét chấm là Z trung bình quần thể.")
    with result_tabs[1]:
        st.markdown("#### Biểu đồ Gantt theo máy")
        st.plotly_chart(_gantt_figure(evaluation.schedule, dark), use_container_width=True, config={"displaylogo": False})
        st.markdown("#### Lịch sản xuất theo thứ tự OS")
        st.dataframe(evaluation.schedule.sort_values("OS_position"), use_container_width=True, hide_index=True)
    with result_tabs[2]:
        jobs = evaluation.jobs.copy()
        jobs["status"] = jobs["status"].map({"Early": "Sớm", "On time": "Đúng hạn", "Late": "Trễ"}).fillna(jobs["status"])
        st.dataframe(jobs, use_container_width=True, hide_index=True)

    download_cols = st.columns([1, 1, 3])
    download_cols[0].download_button(
        "⬇ Tải Excel kết quả", data=_export_results(bundle), file_name=f"ket_qua_luot_{record['run_id']}_seed_{result.seed}.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", use_container_width=True,
    )
    download_cols[1].download_button(
        "⬇ Tải lịch CSV", data=evaluation.schedule.to_csv(index=False).encode("utf-8-sig"),
        file_name=f"lich_luot_{record['run_id']}_seed_{result.seed}.csv", mime="text/csv", use_container_width=True,
    )


def _run_seeds(data, params, seeds, context):
    progress = st.progress(0.0, text="Đang chuẩn bị quần thể ban đầu…")
    status = st.empty()
    history = st.session_state.seed_history
    completed = 0
    total_runs = len(seeds)
    for seed in seeds:
        def on_generation(generation, total, best, average, elapsed):
            if generation == 1 or generation % 5 == 0 or generation == total:
                progress.progress(
                    (completed + generation / total) / total_runs,
                    text=f"Lượt {completed + 1}/{total_runs} · Seed {seed} · "
                         f"Thế hệ {generation}/{total} · Z {best:.2f}",
                )

        try:
            result = run_ga(data, params, seed, on_generation=on_generation)
        except Exception as exc:
            status.error(f"Đã lưu {completed}/{total_runs} lượt. Lượt seed {seed} gặp lỗi: {exc}")
            return

        record = record_run(len(history) + 1, result, params, context)
        history.append({"record": record, "result": result, "params": params})
        st.session_state.history_excel = None
        st.session_state.history_group = record["group_id"]
        st.session_state[f"history_run_{record['group_id']}"] = record["run_id"]
        completed += 1
        progress.progress(completed / total_runs, text=f"Đã hoàn thành {completed}/{total_runs} lượt.")
    status.success(f"Đã lưu {completed} lượt GA–TS vào lịch sử.")


def _seed_figure(records, summary, dark):
    run_labels = [f"#{run_id}" for run_id in records["run_id"]]
    is_best = records["z_best"].eq(summary["z_min"])
    point_colors = ["#1e9d80" if best else "#d97757" for best in is_best]
    figure = go.Figure(go.Scatter(
        x=run_labels, y=records["z_best"], mode="markers", showlegend=False,
        marker={"color": point_colors, "size": 12, "line": {"color": "white", "width": 1}},
        customdata=records[["seed", "runtime_s", "generations"]],
        hovertemplate="Lượt %{x} · Seed %{customdata[0]:.0f}<br>"
                      "Z = %{y:.3f}<br>%{customdata[1]:.2f} giây · %{customdata[2]:.0f} thế hệ<extra></extra>",
    ))
    if summary["seeds"] > 1:
        figure.add_hline(
            y=summary["z_mean"], line_dash="dot", line_color="#87939d",
            annotation_text="Z trung bình", annotation_position="top left",
        )
    figure.update_layout(
        height=320, margin={"l": 8, "r": 18, "t": 28, "b": 10},
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
        font={"color": "#cbd5e1" if dark else "#344054", "family": "Arial, Segoe UI, sans-serif"},
        xaxis={"title": "Lượt chạy", "type": "category", "categoryorder": "array", "categoryarray": run_labels},
        yaxis={"title": "Giá trị Z", "gridcolor": "rgba(148,163,184,.18)", "zeroline": False},
    )
    return figure


def _render_history(dark):
    history = st.session_state.seed_history
    st.markdown("### Lịch sử chạy GA–TS")
    if not history:
        st.info("Chạy một lần hoặc nhiều seed để xem kết quả và lịch sản xuất.")
        return

    groups = {}
    for run in history:
        groups.setdefault(run["record"]["group_id"], []).append(run)

    group_id = st.selectbox(
        "Cấu hình đã chạy",
        options=list(reversed(groups)),
        format_func=lambda key: (
            f"{groups[key][0]['record']['input_source']} · "
            f"Từ lượt #{groups[key][0]['record']['run_id']} · {len(groups[key])} lượt"
        ),
        key="history_group",
        help="Mỗi cấu hình gồm cùng workbook, số lượng từng loại đơn và tham số GA–TS.",
    )
    selected_group = groups[group_id]
    records = pd.DataFrame([run["record"] for run in selected_group])
    summary = summarize_runs(records)
    st.caption(f"{summary['runs']} lượt · {summary['seeds']} seed khác nhau")
    metrics = st.columns(4)
    for column, label, key in zip(
        metrics, ("Z nhỏ nhất", "Z trung bình", "Z lớn nhất", "Độ lệch chuẩn Z"),
        ("z_min", "z_mean", "z_max", "z_std"),
    ):
        value = summary[key]
        column.metric(label, f"{value:,.3f}" if pd.notna(value) else "—")

    st.plotly_chart(_seed_figure(records, summary, dark), use_container_width=True, config={"displaylogo": False})
    st.caption("Chấm xanh đánh dấu Z thấp nhất. Di chuột qua mỗi chấm để xem seed, thời gian và số thế hệ.")
    if summary["seeds"] == 1:
        st.caption("Cần ít nhất hai seed khác nhau để tính độ lệch chuẩn mẫu.")
    if summary["runs"] > summary["seeds"]:
        st.caption("Bảng và biểu đồ giữ mọi lượt. Thống kê Z dùng một kết quả cho mỗi seed.")

    columns = {"run_id": "Lượt", "seed": "Seed", "z_best": "Z", "runtime_s": "Giây", "generations": "Thế hệ"}
    st.dataframe(
        records[list(columns)].round(3).rename(columns=columns),
        use_container_width=True, hide_index=True,
    )
    if st.session_state.history_excel is None:
        st.session_state.history_excel = export_history(history)
    st.download_button(
        "Tải Excel toàn bộ lịch sử",
        data=st.session_state.history_excel,
        file_name="lich_su_chay_GA_Tabu.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )
    st.caption("Lịch sử trên app nằm trong phiên hiện tại. File Excel có lịch và kết quả của từng lượt.")

    by_id = {run["record"]["run_id"]: run for run in selected_group}
    run_id = st.selectbox(
        "Chọn lượt để xem lịch và Gantt",
        options=list(reversed(by_id)),
        format_func=lambda key: (
            f"#{key} · Seed {by_id[key]['record']['seed']} · Z {by_id[key]['record']['z_best']:.3f}"
        ),
        key=f"history_run_{group_id}",
    )
    _render_results(by_id[run_id], dark)


def main() -> None:
    _init_state()
    dark = st.session_state.get("dark_mode", False)
    background = "#191816" if dark else "#faf9f5"
    panel = "#23211e" if dark else "#fffefa"
    border = "#3d3933" if dark else "#e8e6dc"
    text = "#f1eee8" if dark else "#242321"
    muted = "#aaa399" if dark else "#77736c"
    accent = "#e38b6d" if dark else "#d97757"
    soft_accent = "#46332b" if dark else "#f3e5da"
    st.markdown(f"""
    <style>
      :root {{ color-scheme: {'dark' if dark else 'light'}; }}
      html, body, .stApp, button, input, textarea, select {{ font-family: Arial, "Segoe UI", sans-serif !important; }}
      [data-testid="stAppViewContainer"] {{ background: {background}; color: {text}; }}
      [data-testid="stHeader"] {{ background: transparent; }}
      [data-testid="stSidebar"] {{ background: {background}; border-right: 1px solid {border}; }}
      .block-container {{ max-width: 1320px; padding-top: 2rem; padding-bottom: 4rem; }}
      h1,h2,h3,h4,p, label {{ color: {text}; }}
      [data-testid="stCaptionContainer"], small {{ color: {muted}; }}
      [data-testid="stTabs"] button {{ border-radius: 0; }}
      [data-testid="stTabs"] [aria-selected="true"] {{ color: {accent}; border-bottom-color: {accent}; }}
      [data-testid="stFileUploader"] section {{ background: transparent; border: 1px dashed {border}; border-radius: 8px; }}
      [data-baseweb="input"] input, [data-baseweb="textarea"] textarea {{ background: {panel}; color: {text}; border-color: {border}; border-radius: 7px; }}
      [data-baseweb="select"] > div, [data-testid="stNumberInput"] button {{ background: {panel}; color: {text}; border-color: {border}; border-radius: 7px; }}
      [data-testid="stCheckbox"] label, [data-testid="stRadio"] label {{ color: {text}; }}
      .hero {{ padding: 12px 0 25px; margin: 4px 0 28px; border-bottom: 1px solid {border}; }}
      .hero-eyebrow {{ color: {accent}; font-size: 11px; font-weight: 700; letter-spacing: .13em; text-transform: uppercase; }}
      .hero-title {{ color: {text}; font-family: Arial, "Segoe UI", sans-serif; font-size: clamp(32px,3.5vw,46px); line-height: 1.1; font-weight: 500; margin: 12px 0 10px; }}
      .hero-copy {{ color: {muted}; font-size: 15px; max-width: 760px; margin: 0; }}
      .section-kicker {{ color: {accent}; font-size: 10px; font-weight: 750; letter-spacing: .14em; margin: 26px 0 5px; }}
      .metric-card {{ background: transparent; border: 0; border-right: 1px solid {border}; border-radius: 0; padding: 8px 18px; min-height: 76px; margin: 4px 0 22px; }}
      .metric-label {{ color: {muted}; font-size: 12px; font-weight: 500; }}
      .metric-value {{ color: {text}; font-family: Arial, "Segoe UI", sans-serif; font-size: 27px; font-weight: 500; margin: 7px 0 2px; }}
      .metric-note {{ color: {muted}; font-size: 11px; }}
      .blue, .purple, .green, .orange {{ border: 0; }}
      div[data-testid="stForm"] {{ border: 0; border-top: 1px solid {border}; border-radius: 0; padding: 18px 0 0; background: transparent; }}
      div[data-testid="stExpander"] {{ border: 0; border-top: 1px solid {border}; border-radius: 0; }}
      .stButton button, .stDownloadButton button, [data-testid="stFormSubmitButton"] button {{ border-radius: 7px; font-weight: 600; }}
      [data-testid="stFormSubmitButton"] button {{ background: {accent}; color: #fffdf9; border: 1px solid {accent}; }}
      [data-testid="stFormSubmitButton"] button:hover {{ background: {'#c76e51' if dark else '#c76d4e'}; border-color: {'#c76e51' if dark else '#c76d4e'}; color: white; }}
      [data-testid="stSidebar"] [data-testid="stBaseButton-secondary"] {{ background: transparent; border: 1px solid {border}; color: {text}; }}
      h2, h3 {{ font-family: Arial, "Segoe UI", sans-serif; font-weight: 600; }}
      [data-testid="stAlert"] {{ border-radius: 7px; }}
      hr {{ border-color: {border}; }}
    </style>
    """, unsafe_allow_html=True)

    with st.sidebar:
        st.markdown("## ⚙️ FJSSP · GA–TS")
        st.caption("Bộ công cụ lập lịch phân xưởng linh hoạt")
        st.session_state.dark_mode = st.toggle("Giao diện tối", value=dark)
        st.divider()
        st.markdown("### Dữ liệu bài toán")
        uploaded = st.file_uploader("Tải workbook Excel", type=["xlsx"], help="Workbook theo mẫu gồm 6 trang dữ liệu.")
        _load_workbook(uploaded)
        if st.button("↺ Dùng dữ liệu mẫu", use_container_width=True):
            _use_sample()
            st.rerun()
        st.download_button(
            "⬇ Tải workbook mẫu", data=_workbook_template(), file_name="FJSSP_input_template.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", use_container_width=True,
        )
        st.divider()
        st.markdown("**Workbook đang dùng**")
        st.caption(st.session_state.source_name)
        st.caption("Thời gian tính bằng phút · mỗi đơn có đủ O1, O2, O3")

    st.markdown("""
    <div class="hero">
      <div class="hero-eyebrow">Flexible Job Shop Scheduling</div>
      <div class="hero-title">Lập lịch sản xuất thông minh</div>
      <p class="hero-copy">Chọn dữ liệu, điều chỉnh GA kết hợp Tabu, rồi theo dõi lịch máy qua biểu đồ Gantt và đồ thị hội tụ.</p>
    </div>
    """, unsafe_allow_html=True)

    if st.session_state.input_error:
        st.error(st.session_state.input_error)

    frames = st.session_state.source_frames
    try:
        base_data = from_dataframes(frames)
    except Exception as exc:
        st.error(f"Không thể sử dụng workbook hiện tại: {exc}")
        return
    available = [job for job in JOBS if job in base_data.jobs]
    ga_defaults = _params_from_frames(frames)
    stat_cols = st.columns(4)
    for col, label, value in zip(stat_cols, ["Loại công việc", "Công đoạn", "Máy", "Dữ liệu"], [f"{len(available)} loại J", "O1 · O2 · O3", "M1 – M6", "Excel hoặc mẫu"]):
        col.markdown(f"<div class='metric-card'><div class='metric-label'>{label}</div><div class='metric-value' style='font-size:19px'>{value}</div></div>", unsafe_allow_html=True)

    st.markdown("<div class='section-kicker'>01 · DỮ LIỆU VÀ CẤU HÌNH</div>", unsafe_allow_html=True)
    st.markdown("### Chọn đơn hàng và tham số GA + Tabu")
    st.caption("Chọn loại J có trong lần lập lịch rồi nhập số đơn. Các đơn cùng loại dùng chung tuyến, nhóm sản phẩm và cửa sổ giao hàng.")
    with st.form("ga_setup_form"):
        st.markdown("#### Đơn hàng cần lập lịch")
        job_cols = st.columns(4)
        for index, job in enumerate(JOBS):
            exists = job in available
            with job_cols[index % 4]:
                st.checkbox(job, key=f"include_{job}", disabled=not exists, help=None if exists else "Loại này không có trong workbook.")
                st.number_input(
                    f"Số đơn {job}", min_value=0, step=1,
                    key=f"quantity_{job}", disabled=(not exists or not st.session_state.get(f"include_{job}", exists)),
                )
        st.markdown("#### Tham số thuật toán di truyền")
        pcols = st.columns(4)
        with pcols[0]:
            population = st.number_input("Quần thể N", min_value=1, value=int(ga_defaults["population_size"]), step=2, key=f"population_{st.session_state.source_digest[:10]}")
            tournament = st.number_input("Tournament", min_value=2, value=int(ga_defaults["tournament_size"]), step=1, key=f"tournament_{st.session_state.source_digest[:10]}")
        with pcols[1]:
            elitism = st.number_input("Elitism", min_value=0, value=int(ga_defaults["elitism"]), step=1, key=f"elitism_{st.session_state.source_digest[:10]}")
            generations = st.number_input("Số thế hệ tối đa", min_value=2, value=max(2, int(ga_defaults["max_generations"])), step=50, key=f"generations_{st.session_state.source_digest[:10]}")
        with pcols[2]:
            pc = st.slider("Lai ghép Pc", min_value=0.0, max_value=1.0, value=float(ga_defaults["pc"]), step=0.05, key=f"pc_{st.session_state.source_digest[:10]}")
            pm_os = st.slider("Đột biến OS", min_value=0.0, max_value=1.0, value=float(ga_defaults["pm_os"]), step=0.01, key=f"pm_os_{st.session_state.source_digest[:10]}")
        with pcols[3]:
            pm_ms = st.slider("Đột biến MS", min_value=0.0, max_value=1.0, value=float(ga_defaults["pm_ms"]), step=0.01, key=f"pm_ms_{st.session_state.source_digest[:10]}")
            stagnation = st.number_input("Dừng khi không cải thiện", min_value=1, value=int(ga_defaults["stagnation_limit"]), step=10, key=f"stagnation_{st.session_state.source_digest[:10]}")
        st.markdown("#### Tabu tinh chỉnh cá thể con")
        st.caption("Chọn các cá thể con có Z thấp nhất để tìm lân cận. Bộ nhớ Tabu lưu các bước đổi gần đây để tránh quay ngược; không lưu các nghiệm xấu. Mỗi bước xét tối đa 30 phương án lân cận để thời gian chạy hợp lý.")
        tabu_cols = st.columns(3)
        with tabu_cols[0]:
            tabu_individuals = st.number_input(
                "Số cá thể chạy Tabu mỗi thế hệ", min_value=1,
                value=max(1, int(ga_defaults["tabu_individuals"])), step=1,
                help="Chọn từ 1 đến N − Elitism trong nhóm cá thể con mới tạo.",
                key=f"tabu_individuals_{st.session_state.source_digest[:10]}",
            )
        with tabu_cols[1]:
            tabu_tenure = st.number_input(
                "Độ dài bộ nhớ Tabu", min_value=1, max_value=50,
                value=int(ga_defaults["tabu_tenure"]), step=1,
                help="Số bước tiếp theo mà phép đổi ngược bị cấm. Giá trị khởi đầu đề xuất: 5.",
                key=f"tabu_tenure_{st.session_state.source_digest[:10]}",
            )
        with tabu_cols[2]:
            tabu_iterations = st.number_input(
                "Số bước tìm kiếm mỗi cá thể", min_value=1, max_value=100,
                value=int(ga_defaults["tabu_iterations"]), step=1,
                help="Giới hạn số lần Tabu chuyển sang một lịch lân cận. Giá trị khởi đầu: 5.",
                key=f"tabu_iterations_{st.session_state.source_digest[:10]}",
            )
        st.markdown("#### Seed và cách chạy")
        seed_cols = st.columns(2)
        with seed_cols[0]:
            single_seed = st.text_input(
                "Seed cho một lần chạy",
                placeholder="Để trống để tạo seed ngẫu nhiên",
            )
            submitted = st.form_submit_button("Chạy một lần", type="primary", use_container_width=True)
        with seed_cols[1]:
            batch_seeds = st.text_input("Danh sách seed", value="1, 2, 3, 4, 5")
            batch_submitted = st.form_submit_button("Chạy nhiều seed", use_container_width=True)

    if submitted or batch_submitted:
        quantities = {
            job: int(st.session_state[f"quantity_{job}"])
            if st.session_state.get(f"include_{job}", False) else 0
            for job in available
        }
        params = {
            "population_size": int(population), "tournament_size": int(tournament), "elitism": int(elitism),
            "max_generations": int(generations), "stagnation_limit": int(stagnation),
            "pc": float(pc), "pm_os": float(pm_os), "pm_ms": float(pm_ms),
            "tabu_individuals": int(tabu_individuals), "tabu_tenure": int(tabu_tenure),
            "tabu_iterations": int(tabu_iterations),
        }
        errors = [*validate_data(base_data), *_validate_ga(params)]
        if not any(count > 0 for count in quantities.values()):
            errors.append("Hãy chọn ít nhất một loại J và nhập số đơn lớn hơn 0.")
        if any(count < 0 for count in quantities.values()):
            errors.append("Số đơn không được âm.")
        try:
            if batch_submitted:
                seeds = parse_seeds(batch_seeds)
            elif single_seed.strip():
                seeds = parse_seeds(single_seed)
                if len(seeds) != 1:
                    errors.append("Chạy một lần chỉ nhận một seed.")
            else:
                seeds = [secrets.randbelow(MAX_SEED + 1)]
        except ValueError as exc:
            errors.append(str(exc))

        if not errors:
            expanded = expand_job_quantities(base_data, quantities)
            errors = validate_data(expanded)
        if errors:
            for error in errors[:30]:
                st.error(error)
        else:
            context = {
                "quantities": quantities,
                "source_name": st.session_state.source_name,
                "source_digest": st.session_state.source_digest,
            }
            _run_seeds(expanded, params, seeds, context)

    with st.expander("Xem nhanh các bảng dữ liệu trong workbook", expanded=False):
        preview_tabs = st.tabs(list(frames.keys()))
        for tab, (name, frame) in zip(preview_tabs, frames.items()):
            with tab:
                st.dataframe(frame, use_container_width=True, hide_index=True)

    _render_history(dark)


main()
