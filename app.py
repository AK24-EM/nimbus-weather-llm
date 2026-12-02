"""
app.py
Streamlit Frontend for Nimbus Ridge Weather Bulletin Service
100% Real LLM API & Real Experimental Data (Zero Mock / Zero Hardcoded Results).
"""

import os
import json
from typing import Dict, Any, List, Optional
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

import config
from client import LLMClient
import metrics
import validator


LIVE_PLAYGROUND_LOG = os.path.join(config.DATA_DIR, "live_playground_log.jsonl")

st.set_page_config(
    page_title="Nimbus Ridge | Live LLM Weather Bulletin Studio",
    page_icon="🌦️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ==============================================================================
# Data Loaders (Strictly from Real Logs & CSVs)
# ==============================================================================

@st.cache_data(ttl=10)
def load_jsonl(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        return pd.DataFrame()
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    if not records:
        return pd.DataFrame()
    df = pd.DataFrame(records)
    if "parameters" in df.columns:
        for p in ["temperature", "top_p", "max_tokens", "stop", "seed"]:
            if p not in df.columns:
                df[p] = df["parameters"].apply(lambda d: d.get(p) if isinstance(d, dict) else None)
    for col in ["sweep_value", "stop"]:
        if col in df.columns:
            df[col] = df[col].apply(lambda v: json.dumps(v) if isinstance(v, list) else str(v))
    return df


@st.cache_data(ttl=10)
def load_summary_csv(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        return pd.DataFrame()
    return pd.read_csv(path)


@st.cache_data(ttl=10)
def load_manual_labels(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        return pd.DataFrame()
    return pd.read_csv(path)


def build_live_client(api_key: str, base_url: Optional[str], model_name: str) -> LLMClient:
    """Strictly initialize a live LLMClient."""
    return LLMClient(
        api_key=api_key.strip(),
        base_url=base_url.strip() if base_url and base_url.strip() else None,
        model_name=model_name.strip(),
    )


def format_input_payload(
    mode: str,
    preset_id: str,
    custom_temp: int,
    custom_rain: int,
    custom_wind: int,
    custom_advisory: str,
) -> Dict[str, Any]:
    """Return structured input_data dict matching config.WEATHER_INPUTS schema."""
    if mode == "Preset (R1–R5)":
        return dict(config.WEATHER_INPUTS[preset_id])

    adv_clean = custom_advisory.strip() or "none"
    return {
        "text": f"Max {custom_temp} °C, rain {custom_rain}%, wind {custom_wind} km/h, advisory: {adv_clean}",
        "structured": {
            "max_temp_c": custom_temp,
            "rain_pct": custom_rain,
            "wind_kmh": custom_wind,
            "advisory": adv_clean,
        },
        "allowed_numbers": {custom_temp, custom_rain, custom_wind},
        "expected_advisories": [] if adv_clean.lower() == "none" else [adv_clean.lower()],
    }


# ==============================================================================
# Sidebar: Live API Credentials & Dataset Telemetry
# ==============================================================================

def get_secret_or_env(key: str, default: str = "") -> str:
    """Read from Streamlit Cloud secrets if available, falling back to .env/env config."""
    try:
        if key in st.secrets:
            return str(st.secrets[key])
    except Exception:
        pass
    return default


with st.sidebar:
    st.title("🌦️ Nimbus Ridge LLM")
    st.caption("Live API & Empirical Parameter Study")

    st.subheader("1. Live API Configuration")
    api_key_input = st.text_input(
        "API Key",
        value=get_secret_or_env("OPENAI_API_KEY", config.API_KEY),
        type="password",
        help="Loaded from Streamlit Secrets or .env. Strictly requires a live key.",
    )
    base_url_input = st.text_input(
        "OpenAI-Compatible Base URL",
        value=get_secret_or_env("OPENAI_BASE_URL", config.BASE_URL or ""),
        help="Leave blank for default OpenAI, or use Gemini/Groq/Ollama OpenAI-compatible URL.",
    )
    model_input = st.text_input(
        "Model Name",
        value=get_secret_or_env("OPENAI_MODEL", config.MODEL_NAME),
    )

    if st.button("🔌 Test Live API Connection", width="stretch"):
        try:
            live_client = build_live_client(api_key_input, base_url_input, model_input)
            with st.spinner("Calling live LLM API..."):
                ok, msg = live_client.verify_connection()
            if ok:
                st.success(msg)
            else:
                st.error(msg)
        except Exception as exc:
            st.error(f"Configuration error: {exc}")

    st.divider()
    st.subheader("2. Real Experiment Telemetry")
    raw_df = load_jsonl(config.RAW_LOG_FILE)
    if not raw_df.empty:
        success_rate = (raw_df["status"] == "success").mean() * 100
        avg_lat = raw_df["latency_ms"].mean()
        total_tok = int(raw_df["total_tokens"].sum())
        models_used = ", ".join(sorted(raw_df["model"].dropna().unique().tolist()))

        st.metric("Logged Live Trials", f"{len(raw_df)}")
        st.metric("API Success Rate", f"{success_rate:.1f}%")
        st.metric("Mean Latency", f"{avg_lat:.0f} ms")
        st.metric("Total Real Tokens", f"{total_tok:,}")
        st.caption(f"Model in logs: `{models_used}`")
    else:
        st.warning("No records found in `data/raw_log.jsonl`. Run `python3 run_experiment.py` first.")


# ==============================================================================
# Main Header & Navigation Tabs
# ==============================================================================

st.title("Nimbus Ridge Weather Bulletin Service — Live LLM Evaluation Studio")
st.markdown(
    "Interactive frontend backed **100% by real LLM API responses** (`"
    + (model_input or config.MODEL_NAME)
    + "`) and logged experimental data."
)

tab_live, tab_exp, tab_audit = st.tabs([
    "⚡ Live API Playground (Input → Output + Guardrail)",
    "📊 Experiment Results & Charts (425 Live Trials)",
    "🛡️ Faithfulness Audit & Production Plan",
])


# ==============================================================================
# TAB 1: Live API Playground
# ==============================================================================
with tab_live:
    st.subheader("Live Weather Bulletin Generation & Pre-Dispatch Validation")

    if "live_preset_params" not in st.session_state:
        st.session_state.live_preset_params = {
            "temperature": 0.5,
            "top_p": 0.9,
            "max_tokens": 160,
            "stop_choice": "None",
            "use_seed": False,
            "seed_val": 42,
        }

    # Quick scenario preset buttons
    p_col1, p_col2, p_col3, p_col4 = st.columns(4)
    if p_col1.button("✅ Production Sweet Spot (T=0.5)", width="stretch"):
        st.session_state.live_preset_params = {
            "temperature": 0.5, "top_p": 0.9, "max_tokens": 160,
            "stop_choice": "None", "use_seed": False, "seed_val": 42,
        }
        st.rerun()
    if p_col2.button("✂️ Test Truncation (max_tokens=40)", width="stretch"):
        st.session_state.live_preset_params = {
            "temperature": 0.7, "top_p": 1.0, "max_tokens": 40,
            "stop_choice": "None", "use_seed": False, "seed_val": 42,
        }
        st.rerun()
    if p_col3.button("🎲 High Entropy (T=1.4)", width="stretch"):
        st.session_state.live_preset_params = {
            "temperature": 1.4, "top_p": 1.0, "max_tokens": 160,
            "stop_choice": "None", "use_seed": False, "seed_val": 42,
        }
        st.rerun()
    if p_col4.button("🔒 Deterministic Seed (seed=42)", width="stretch"):
        st.session_state.live_preset_params = {
            "temperature": 0.7, "top_p": 1.0, "max_tokens": 160,
            "stop_choice": "None", "use_seed": True, "seed_val": 42,
        }
        st.rerun()

    left_col, right_col = st.columns([1, 1.15], gap="large")

    with left_col:
        st.markdown("#### 1. Weather Input Readings")
        input_mode = st.radio("Input Mode", ["Preset (R1–R5)", "Custom Readings"], horizontal=True)

        if input_mode == "Preset (R1–R5)":
            preset_id = st.selectbox(
                "Select Fixed Input",
                list(config.WEATHER_INPUTS.keys()),
                format_func=lambda k: f"{k}: {config.WEATHER_INPUTS[k]['text']}",
            )
            c_temp, c_rain, c_wind, c_adv = 24, 10, 8, "none"
        else:
            preset_id = "CUSTOM"
            c1, c2, c3 = st.columns(3)
            c_temp = c1.number_input("Max Temp (°C)", min_value=-20, max_value=55, value=19)
            c_rain = c2.number_input("Rain (%)", min_value=0, max_value=100, value=75)
            c_wind = c3.number_input("Wind (km/h)", min_value=0, max_value=200, value=28)
            c_adv = st.selectbox(
                "Advisory Level",
                ["none", "fog", "heat", "landslide watch", "heavy rain watch", "frost"],
            )

        input_payload = format_input_payload(input_mode, preset_id, c_temp, c_rain, c_wind, c_adv)
        user_prompt = f"Readings: {input_payload['text']}"

        with st.expander("View Exact Prompts Sent to LLM", expanded=True):
            st.code(f"SYSTEM: {config.SYSTEM_PROMPT}\nUSER:   {user_prompt}", language="text")

        st.markdown("#### 2. Decoding Parameters")
        p_defaults = st.session_state.live_preset_params
        temperature = st.slider("Temperature", 0.0, 1.4, float(p_defaults["temperature"]), step=0.1)
        top_p = st.slider("Top-p (Nucleus)", 0.1, 1.0, float(p_defaults["top_p"]), step=0.05)
        max_tokens = st.slider("Max Tokens", 20, 300, int(p_defaults["max_tokens"]), step=10)

        s_col1, s_col2 = st.columns(2)
        stop_choice = s_col1.selectbox(
            "Stop Sequence",
            ["None", "\\n\\n", "Advisory:", "Custom"],
            index=["None", "\\n\\n", "Advisory:", "Custom"].index(p_defaults["stop_choice"])
            if p_defaults["stop_choice"] in ["None", "\\n\\n", "Advisory:", "Custom"] else 0,
        )
        custom_stop = ""
        if stop_choice == "Custom":
            custom_stop = st.text_input("Custom Stop String", value="Stay safe")

        use_seed = s_col2.checkbox("Fix Seed (Reproducible)", value=bool(p_defaults["use_seed"]))
        seed_val = s_col2.number_input("Seed Integer", value=int(p_defaults["seed_val"]), step=1, disabled=not use_seed)

        stop_param: Optional[List[str]] = None
        if stop_choice == "\\n\\n":
            stop_param = ["\n\n"]
        elif stop_choice == "Advisory:":
            stop_param = ["Advisory:"]
        elif stop_choice == "Custom" and custom_stop:
            stop_param = [custom_stop]

        run_params = {
            "temperature": temperature,
            "top_p": top_p,
            "max_tokens": max_tokens,
            "stop": stop_param,
            "seed": int(seed_val) if use_seed else None,
        }

        run_clicked = st.button("🚀 Generate Live Bulletin via Real API", type="primary", width="stretch")

    with right_col:
        st.markdown("#### 3. Real API Response & Guardrail Inspection")

        def execute_live_call(params_to_run: Dict[str, Any], tag: str) -> None:
            try:
                live_client = build_live_client(api_key_input, base_url_input, model_input)
                with st.spinner(f"Calling live API ({live_client.model_name})..."):
                    rec = live_client.call_chat_completion(
                        system_prompt=config.SYSTEM_PROMPT,
                        user_prompt=user_prompt,
                        parameters=params_to_run,
                        sweep_name="live_ui",
                        sweep_value=tag,
                        input_id=preset_id,
                        repetition=1,
                        log_file=LIVE_PLAYGROUND_LOG,
                        pacing_delay=0.0,
                    )
                st.session_state.last_live_record = rec
                st.session_state.last_live_input = input_payload
                load_jsonl.clear()
            except Exception as exc:
                st.error(f"Live API call failed: {exc}")

        if run_clicked:
            execute_live_call(run_params, tag=f"T={temperature},p={top_p},max={max_tokens}")

        if "last_live_record" in st.session_state:
            rec = st.session_state.last_live_record
            inp = st.session_state.last_live_input

            if rec.get("status") != "success":
                st.error(f"API returned error: {rec.get('status')}")
            else:
                # Telemetry pills
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Finish Reason", rec.get("finish_reason", ""))
                m2.metric("Completion Tokens", rec.get("completion_tokens", 0))
                m3.metric("Total Tokens", rec.get("total_tokens", 0))
                m4.metric("Real Latency", f"{rec.get('latency_ms', 0):.0f} ms")

                if rec.get("finish_reason") == "length":
                    st.warning(
                        "⚠️ **Truncation Detected (`finish_reason == 'length'`)**: "
                        "Output hit `max_tokens` mid-generation."
                    )
                    if st.button("🔁 Auto-Retry with max_tokens=200", width="stretch"):
                        retry_params = dict(rec.get("parameters", run_params))
                        retry_params["max_tokens"] = 200
                        execute_live_call(retry_params, tag="auto_retry_max=200")
                        st.rerun()

                st.markdown("**Raw Real LLM Output:**")
                st.info(rec.get("response_text", ""))

                # Pre-Dispatch Safety Validator check
                dispatch_res = validator.sanitize_and_dispatch(
                    rec.get("response_text", ""),
                    inp,
                    finish_reason=rec.get("finish_reason", "stop"),
                )
                faith_res = metrics.evaluate_faithfulness_proxy(
                    rec.get("response_text", ""),
                    preset_id if preset_id in config.WEATHER_INPUTS else "R1",
                )

                st.markdown("**Deterministic Pre-Dispatch Validator (`validator.py`):**")
                if dispatch_res["is_valid"]:
                    st.success("✅ **PASSED** — All extracted numbers match input readings, no blacklisted crisis terms, clean stop.")
                else:
                    st.error(f"🛑 **BLOCKED & REPLACED WITH SAFE FALLBACK** — Violations: {dispatch_res['violations']}")
                    st.markdown("**Safe Fallback Bulletin Dispatched to Villagers:**")
                    st.success(dispatch_res["dispatched_text"])

                with st.expander("View Raw JSON API Record"):
                    st.json(rec)
        else:
            st.info("Select weather readings and parameters on the left, then click **Generate Live Bulletin via Real API**.")

    # Live Playground Session History & Chart
    st.divider()
    st.markdown("#### 4. Live Playground API Call History (`data/live_playground_log.jsonl`)")
    pg_df = load_jsonl(LIVE_PLAYGROUND_LOG)
    if not pg_df.empty:
        pg_display = pg_df[[
            c for c in ["timestamp", "input_id", "temperature", "top_p", "max_tokens", "seed", "finish_reason", "completion_tokens", "latency_ms", "response_text"]
            if c in pg_df.columns
        ]].iloc[::-1].reset_index(drop=True)
        st.dataframe(pg_display, width="stretch", height=220)

        if len(pg_df) >= 1:
            pg_plot = pg_df.copy().reset_index(drop=True)
            pg_plot["call_num"] = pg_plot.index + 1
            fig_pg = make_subplots(specs=[[{"secondary_y": True}]])
            fig_pg.add_trace(
                go.Bar(x=pg_plot["call_num"], y=pg_plot["completion_tokens"], name="Completion Tokens"),
                secondary_y=False,
            )
            fig_pg.add_trace(
                go.Scatter(x=pg_plot["call_num"], y=pg_plot["latency_ms"], mode="lines+markers", name="Latency (ms)"),
                secondary_y=True,
            )
            fig_pg.update_layout(title="Live Playground Calls: Completion Tokens vs. Real Latency", height=320)
            fig_pg.update_xaxes(title_text="Live API Call #")
            fig_pg.update_yaxes(title_text="Completion Tokens", secondary_y=False)
            fig_pg.update_yaxes(title_text="Latency (ms)", secondary_y=True)
            st.plotly_chart(fig_pg, width="stretch")
    else:
        st.caption("No interactive playground calls logged yet. Every live generation above is recorded here cleanly without modifying the 425-trial experiment log.")


# ==============================================================================
# TAB 2: Experiment Results & Interactive Charts
# ==============================================================================
with tab_exp:
    summary_df = load_summary_csv(config.SUMMARY_CSV_FILE)
    if raw_df.empty or summary_df.empty:
        st.error("Missing `data/raw_log.jsonl` or `data/summary.csv`. Run `run_experiment.py` and `analyze.py` first.")
    else:
        st.subheader(f"Empirical Results Across {len(raw_df)} Real LLM API Calls")

        # Top KPIs computed directly from raw_log.jsonl
        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Total Real Calls", len(raw_df))
        k2.metric("Parameter Sweeps", raw_df["sweep_name"].nunique())
        k3.metric("Mean Completion Tokens", f"{raw_df['completion_tokens'].mean():.1f}")
        k4.metric("Truncated (`length`)", f"{(raw_df['finish_reason'] == 'length').sum()}")
        k5.metric("P95 Latency", f"{raw_df['latency_ms'].quantile(0.95) / 1000:.2f} s")

        st.markdown("### Interactive Charts (Built Directly from `data/summary.csv`)")

        c_left, c_right = st.columns(2)

        # Chart A: Temperature Sweep
        temp_df = summary_df[summary_df["sweep_name"] == "temperature"].copy()
        if not temp_df.empty:
            temp_df["val_num"] = temp_df["sweep_value"].astype(float)
            temp_df = temp_df.sort_values("val_num")
            fig_temp = make_subplots(specs=[[{"secondary_y": True}]])
            fig_temp.add_trace(
                go.Scatter(x=temp_df["val_num"], y=temp_df["distinct_2_mean"], mode="lines+markers", name="Distinct-2 (Diversity)"),
                secondary_y=False,
            )
            fig_temp.add_trace(
                go.Scatter(x=temp_df["val_num"], y=temp_df["edit_distance_mean"], mode="lines+markers", name="Edit Distance"),
                secondary_y=False,
            )
            fig_temp.add_trace(
                go.Bar(x=temp_df["val_num"], y=temp_df["unfaithful_rate_pct"], name="Unfaithful Rate (%)", opacity=0.45),
                secondary_y=True,
            )
            fig_temp.update_layout(title="Temperature Sweep: Diversity vs. Unfaithful Rate (%)", height=380)
            fig_temp.update_xaxes(title_text="Temperature")
            fig_temp.update_yaxes(title_text="Diversity (0 - 1)", secondary_y=False, range=[0, 1])
            fig_temp.update_yaxes(title_text="Unfaithful (%)", secondary_y=True, range=[0, 25])
            c_left.plotly_chart(fig_temp, width="stretch")

        # Chart B: Top-p Sweep
        topp_df = summary_df[summary_df["sweep_name"] == "top_p"].copy()
        if not topp_df.empty:
            topp_df["val_num"] = topp_df["sweep_value"].astype(float)
            topp_df = topp_df.sort_values("val_num")
            fig_topp = go.Figure()
            fig_topp.add_trace(go.Scatter(x=topp_df["val_num"], y=topp_df["distinct_2_mean"], mode="lines+markers", name="Distinct-2"))
            fig_topp.add_trace(go.Scatter(x=topp_df["val_num"], y=topp_df["edit_distance_mean"], mode="lines+markers", name="Edit Distance"))
            fig_topp.add_trace(go.Scatter(x=topp_df["val_num"], y=topp_df["unfaithful_rate_pct"] / 100.0, mode="lines+markers", name="Unfaithful Fraction"))
            fig_topp.update_layout(title="Top-p Nucleus Sweep (at Temperature 0.7)", xaxis_title="Top-p", yaxis_title="Score (0 - 1)", yaxis_range=[0, 1], height=380)
            c_right.plotly_chart(fig_topp, width="stretch")

        c_left2, c_right2 = st.columns(2)

        # Chart C: Max Tokens & Truncation
        mt_df = summary_df[summary_df["sweep_name"] == "max_tokens"].copy()
        if not mt_df.empty:
            mt_df["val_num"] = mt_df["sweep_value"].astype(float).astype(int)
            mt_df = mt_df.sort_values("val_num")
            fig_mt = make_subplots(specs=[[{"secondary_y": True}]])
            fig_mt.add_trace(
                go.Bar(x=mt_df["val_num"].astype(str), y=mt_df["truncation_rate_pct"], name="Truncation Rate (%)"),
                secondary_y=False,
            )
            fig_mt.add_trace(
                go.Scatter(x=mt_df["val_num"].astype(str), y=mt_df["mean_tokens"], mode="lines+markers", name="Mean Tokens Delivered"),
                secondary_y=True,
            )
            fig_mt.update_layout(title="Max Tokens Constraint: Truncation Rate vs. Delivered Tokens", height=380)
            fig_mt.update_xaxes(title_text="max_tokens Limit")
            fig_mt.update_yaxes(title_text="Truncated (%)", secondary_y=False, range=[0, 110])
            fig_mt.update_yaxes(title_text="Mean Completion Tokens", secondary_y=True)
            c_left2.plotly_chart(fig_mt, width="stretch")

        # Chart D: Seed & Stop Sequences
        ss_df = summary_df[summary_df["sweep_name"].isin(["seed", "stop"])].copy()
        if not ss_df.empty:
            ss_df["setting"] = ss_df["sweep_name"] + "=" + ss_df["sweep_value"].astype(str)
            fig_ss = make_subplots(specs=[[{"secondary_y": True}]])
            fig_ss.add_trace(
                go.Bar(x=ss_df["setting"], y=ss_df["edit_distance_mean"], name="Mean Edit Distance"),
                secondary_y=False,
            )
            fig_ss.add_trace(
                go.Scatter(x=ss_df["setting"], y=ss_df["mean_tokens"], mode="lines+markers", name="Mean Tokens"),
                secondary_y=True,
            )
            fig_ss.update_layout(title="Seed Determinism & Stop Sequences Impact", height=380)
            fig_ss.update_yaxes(title_text="Mean Edit Distance", secondary_y=False, range=[0, 0.8])
            fig_ss.update_yaxes(title_text="Mean Tokens", secondary_y=True)
            c_right2.plotly_chart(fig_ss, width="stretch")

        # Chart E: Pareto Tradeoff across ALL settings
        pareto_df = summary_df.copy()
        pareto_df["faithfulness_pct"] = 100.0 - pareto_df["unfaithful_rate_pct"]
        pareto_df["label"] = pareto_df["sweep_name"] + "=" + pareto_df["sweep_value"].astype(str)
        fig_pareto = px.scatter(
            pareto_df,
            x="distinct_2_mean",
            y="faithfulness_pct",
            color="sweep_name",
            size="mean_tokens",
            hover_data=["label", "edit_distance_mean", "truncation_rate_pct", "mean_latency_ms"],
            text="label",
            title="Pareto Frontier: Lexical Diversity (Distinct-2) vs. Faithfulness (%)",
            labels={"distinct_2_mean": "Distinct-2 (Lexical Diversity)", "faithfulness_pct": "Faithful Bulletins (%)"},
            height=450,
        )
        fig_pareto.update_traces(textposition="top center", textfont_size=10)
        fig_pareto.update_yaxes(range=[85, 102])
        st.plotly_chart(fig_pareto, width="stretch")

        # Summary CSV Table
        st.markdown("### Aggregated Summary Table (`data/summary.csv`)")
        st.dataframe(summary_df, width="stretch")

        # Static Publication PNG Gallery
        with st.expander("View Rendered High-DPI PNG Charts (`charts/*.png`)"):
            chart_files = sorted([f for f in os.listdir(config.CHARTS_DIR) if f.endswith(".png")]) if os.path.exists(config.CHARTS_DIR) else []
            for i in range(0, len(chart_files), 2):
                cols = st.columns(2)
                for j, fname in enumerate(chart_files[i:i + 2]):
                    cols[j].image(os.path.join(config.CHARTS_DIR, fname), caption=fname, width="stretch")

        # Real Input & Output Explorer
        st.divider()
        st.markdown("### Real API Input & Output Explorer (`data/raw_log.jsonl`)")
        f1, f2, f3 = st.columns(3)
        sel_sweep = f1.selectbox("Filter by Sweep", ["All"] + sorted(raw_df["sweep_name"].unique().tolist()))
        sel_input = f2.selectbox("Filter by Weather Input", ["All"] + sorted(raw_df["input_id"].unique().tolist()))
        sel_finish = f3.selectbox("Filter by Finish Reason", ["All"] + sorted(raw_df["finish_reason"].unique().tolist()))

        filtered = raw_df.copy()
        if sel_sweep != "All":
            filtered = filtered[filtered["sweep_name"] == sel_sweep]
        if sel_input != "All":
            filtered = filtered[filtered["input_id"] == sel_input]
        if sel_finish != "All":
            filtered = filtered[filtered["finish_reason"] == sel_finish]

        st.caption(f"Showing {len(filtered)} of {len(raw_df)} real API trials.")
        if not filtered.empty:
            show_cols = ["run_key", "sweep_name", "sweep_value", "input_id", "finish_reason", "completion_tokens", "latency_ms", "prompt_user", "response_text"]
            st.dataframe(filtered[[c for c in show_cols if c in filtered.columns]], width="stretch", height=300)

            selected_key = st.selectbox("Inspect Full Trial Input & Output", filtered["run_key"].tolist())
            trial_row = filtered[filtered["run_key"] == selected_key].iloc[0]
            t_col1, t_col2 = st.columns(2)
            t_col1.markdown("**Real Prompt Sent:**")
            t_col1.code(f"System: {trial_row['prompt_system']}\nUser:   {trial_row['prompt_user']}\nParams: {json.dumps(trial_row['parameters'])}", language="text")
            t_col2.markdown(f"**Real API Output (`finish_reason={trial_row['finish_reason']}`, `{trial_row['completion_tokens']}` tokens):**")
            if trial_row["finish_reason"] == "length":
                t_col2.warning(trial_row["response_text"])
            else:
                t_col2.success(trial_row["response_text"])


# ==============================================================================
# TAB 3: Faithfulness Audit & Production Plan
# ==============================================================================
with tab_audit:
    st.subheader("Automated Proxy Validation & Production Recommendation")

    manual_df = load_manual_labels(config.MANUAL_LABELS_FILE)
    if not manual_df.empty:
        agreement = metrics.compute_proxy_agreement(config.MANUAL_LABELS_FILE)
        st.markdown(f"#### Stratified Manual Audit Agreement (`data/manual_labels.csv`, $N={agreement.get('sample_size', len(manual_df))}$)")
        a1, a2, a3, a4 = st.columns(4)
        a1.metric("Accuracy", f"{agreement.get('accuracy', 0.0) * 100:.1f}%")
        a2.metric("Precision", f"{agreement.get('precision', 0.0) * 100:.1f}%")
        a3.metric("Recall", f"{agreement.get('recall', 0.0) * 100:.1f}%")
        a4.metric("F1 Score", f"{agreement.get('f1_score', 0.0):.4f}")
        st.dataframe(manual_df, width="stretch", height=280)
    else:
        st.info("`data/manual_labels.csv` not found yet.")

    st.divider()
    if os.path.exists(config.REPORT_FILE):
        with open(config.REPORT_FILE, "r", encoding="utf-8") as rf:
            st.markdown(rf.read())
