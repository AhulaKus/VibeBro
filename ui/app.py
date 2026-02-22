# app.py (Streamlit 1.54.0) — нормальный UX: data_editor внутри form (без "ввода 2 раза")
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.interp import compute_curve, InterpMethod  # noqa: E402


DEFAULT_FREQS = [10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000, 50000, 10**6]


def sanitize_df(df: pd.DataFrame, required_cols: list[str]) -> pd.DataFrame:
    df2 = df.copy()
    df2 = df2.replace([np.inf, -np.inf], np.nan)
    df2 = df2.dropna(subset=required_cols, how="any")
    return df2


def method_selector(prefix: str) -> InterpMethod:
    method_map = {
        "Линейная": "linear",
        "PCHIP (рекоменд.)": "pchip",
        "Кубический сплайн": "cubic",
    }
    label = st.selectbox(f"Интерполяция ({prefix})", list(method_map.keys()), index=1)
    return method_map[label]  # type: ignore


def init_state():
    if "Uin" not in st.session_state:
        st.session_state.Uin = 1.0

    if "vah_df" not in st.session_state:
        st.session_state.vah_df = pd.DataFrame(
            {"U": [np.nan, np.nan], "I": [np.nan, np.nan], "dU": [np.nan, np.nan], "dI": [np.nan, np.nan]}
        )

    if "achh_df" not in st.session_state:
        st.session_state.achh_df = pd.DataFrame(
            {"f": DEFAULT_FREQS, "Uout": [np.nan] * len(DEFAULT_FREQS), "dUout": [np.nan] * len(DEFAULT_FREQS)}
        )

    if "vah_curve" not in st.session_state:
        st.session_state.vah_curve = None

    if "achh_curve" not in st.session_state:
        st.session_state.achh_curve = None

    if "warnings" not in st.session_state:
        st.session_state.warnings = []

    # для принудительного "перемонтирования" редактора (когда мы программно меняем df)
    if "vah_editor_id" not in st.session_state:
        st.session_state.vah_editor_id = 0
    if "achh_editor_id" not in st.session_state:
        st.session_state.achh_editor_id = 0


st.set_page_config(page_title="ВАХ/АЧХ", layout="wide")
st.title("ВАХ и АЧХ: таблица точек → расчёт → графики")

init_state()

# текущие ключи редакторов (меняются при программном сбросе, чтобы editor взял новый df)
vah_key = f"vah_editor_{st.session_state.vah_editor_id}"
achh_key = f"achh_editor_{st.session_state.achh_editor_id}"

# ---------- Sidebar ----------
with st.sidebar:
    st.header("Режим")
    fill_mode = st.selectbox("Что заполняем", ["ВАХ", "АЧХ"])
    out_mode = st.selectbox("Что выводим", ["ВАХ", "АЧХ", "ВАХ + АЧХ"])

    st.divider()
    st.header("Параметры")
    n = st.slider("Точек на кривой (N)", 100, 2000, 400, 50)

    st.subheader("ВАХ")
    vah_method: InterpMethod = method_selector("ВАХ")
    show_vah_error = st.checkbox("ВАХ: error bars (если заполнены dU/dI)", value=True)

    st.subheader("АЧХ")
    achh_method: InterpMethod = method_selector("АЧХ")
    show_achh_error = st.checkbox("АЧХ: error bars (если заполнены dUout)", value=True)
    x_log = st.checkbox("АЧХ: строить по log10(f)", value=True)
    show_db = st.checkbox("АЧХ: показывать также в dB", value=True)

    st.divider()
    st.caption("АЧХ: k = Uвых / Uвх, k_dB = 20·log10(k).")

left, right = st.columns([1, 1.2], gap="large")

# =========================
# INPUT (FORM)
# =========================
with left:
    st.subheader("Ввод данных")

    # быстрые кнопки сброса/шаблонов — ВНЕ формы (так проще и стабильно)
    if fill_mode == "ВАХ":
        c1, c2 = st.columns([1, 1])
        with c1:
            if st.button("Сбросить ВАХ", type="secondary"):
                st.session_state.vah_df = pd.DataFrame(
                    {"U": [np.nan, np.nan], "I": [np.nan, np.nan], "dU": [np.nan, np.nan], "dI": [np.nan, np.nan]}
                )
                st.session_state.vah_curve = None
                st.session_state.vah_editor_id += 1
                st.rerun()
        with c2:
            pass
    else:
        c1, c2 = st.columns([1, 1])
        with c1:
            if st.button("Заполнить стандартные частоты", type="secondary"):
                st.session_state.achh_df = pd.DataFrame(
                    {"f": DEFAULT_FREQS, "Uout": [np.nan] * len(DEFAULT_FREQS), "dUout": [np.nan] * len(DEFAULT_FREQS)}
                )
                st.session_state.achh_curve = None
                st.session_state.achh_editor_id += 1
                st.rerun()
        with c2:
            if st.button("Сбросить АЧХ", type="secondary"):
                st.session_state.achh_df = pd.DataFrame(
                    {"f": DEFAULT_FREQS, "Uout": [np.nan] * len(DEFAULT_FREQS), "dUout": [np.nan] * len(DEFAULT_FREQS)}
                )
                st.session_state.achh_curve = None
                st.session_state.achh_editor_id += 1
                st.rerun()

    st.divider()

    # Форма: внутри неё нет постоянных rerun — это и лечит "ввод 2 раза"
    with st.form("input_form", clear_on_submit=False):
        if fill_mode == "ВАХ":
            st.markdown("**ВАХ**: вводишь `U` и `I` (опционально `dU`, `dI`).")

            edited_vah = st.data_editor(
                st.session_state.vah_df,
                num_rows="dynamic",
                use_container_width=True,
                key=vah_key,
            )

            apply_btn = st.form_submit_button("Применить ввод", type="primary")

            if apply_btn:
                # Тут edited_vah — DataFrame (в этой же итерации формы)
                st.session_state.vah_df = edited_vah
                st.session_state.vah_curve = None
                st.success("ВАХ применена.")

        else:
            st.markdown("**АЧХ**: вводишь `f` и `Uout` (опционально `dUout`).")

            st.session_state.Uin = st.number_input(
                "Uвх (для расчёта k)",
                min_value=0.000001,
                value=float(st.session_state.Uin),
                step=0.1,
                format="%.6f",
            )

            edited_achh = st.data_editor(
                st.session_state.achh_df,
                num_rows="dynamic",
                use_container_width=True,
                key=achh_key,
            )

            apply_btn = st.form_submit_button("Применить ввод", type="primary")

            if apply_btn:
                st.session_state.achh_df = edited_achh
                st.session_state.achh_curve = None
                st.success("АЧХ применена.")

    st.divider()
    build = st.button("Построить", type="primary")


# =========================
# COMPUTE
# =========================
warnings_all: list[str] = []

if build:
    st.session_state.vah_curve = None
    st.session_state.achh_curve = None
    st.session_state.warnings = []

    # ---- VAH compute ----
    if out_mode in ["ВАХ", "ВАХ + АЧХ"]:
        df = sanitize_df(st.session_state.vah_df, ["U", "I"])
        if len(df) >= 2:
            xs = pd.to_numeric(df["U"], errors="coerce").astype(float).tolist()
            ys = pd.to_numeric(df["I"], errors="coerce").astype(float).tolist()
            try:
                xg, yc, w = compute_curve(xs, ys, method=vah_method, n=int(n), x_transform="none")
                st.session_state.vah_curve = {"x": xg.tolist(), "y": yc.tolist()}
                warnings_all += [f"ВАХ: {msg}" for msg in w]
            except Exception as e:
                warnings_all.append(f"ВАХ: {str(e)}")
        else:
            warnings_all.append("ВАХ: нужно минимум 2 строки с U и I.")

    # ---- ACHH compute ----
    if out_mode in ["АЧХ", "ВАХ + АЧХ"]:
        df = sanitize_df(st.session_state.achh_df, ["f", "Uout"])
        if len(df) >= 2:
            fx = pd.to_numeric(df["f"], errors="coerce").astype(float).tolist()
            uout = pd.to_numeric(df["Uout"], errors="coerce").astype(float).tolist()

            Uin_local = float(st.session_state.Uin)
            if Uin_local <= 0:
                warnings_all.append("АЧХ: Uвх должен быть > 0.")
            else:
                k = (np.asarray(uout, dtype=float) / Uin_local).tolist()
                try:
                    x_transform = "log10" if x_log else "none"
                    xg, k_curve, w = compute_curve(fx, k, method=achh_method, n=int(n), x_transform=x_transform)
                    k_curve = np.asarray(k_curve, dtype=float)
                    with np.errstate(divide="ignore", invalid="ignore"):
                        k_db = 20.0 * np.log10(np.where(k_curve > 0, k_curve, np.nan))

                    st.session_state.achh_curve = {
                        "x": xg.tolist(),
                        "k": k_curve.tolist(),
                        "db": k_db.tolist(),
                        "Uin": Uin_local,
                    }
                    warnings_all += [f"АЧХ: {msg}" for msg in w]
                except Exception as e:
                    warnings_all.append(f"АЧХ: {str(e)}")
        else:
            warnings_all.append("АЧХ: нужно минимум 2 строки с f и Uout.")

    st.session_state.warnings = warnings_all


# =========================
# OUTPUT
# =========================
with right:
    st.subheader("Вывод")

    # -------- VAH plot --------
    if out_mode in ["ВАХ", "ВАХ + АЧХ"]:
        st.markdown("### ВАХ I(U)")
        dfv = sanitize_df(st.session_state.vah_df, ["U", "I"])
        fig_v = go.Figure()

        if len(dfv) >= 2:
            dfv = dfv.copy()
            dfv["U"] = pd.to_numeric(dfv["U"], errors="coerce")
            dfv["I"] = pd.to_numeric(dfv["I"], errors="coerce")
            dfv = dfv.dropna(subset=["U", "I"]).sort_values("U")

            error_x = error_y = None
            if show_vah_error:
                if "dU" in dfv.columns:
                    arr = pd.to_numeric(dfv["dU"], errors="coerce").to_numpy(dtype=float)
                    arr = np.nan_to_num(arr, nan=0.0)
                    error_x = dict(type="data", array=arr.tolist())
                if "dI" in dfv.columns:
                    arr = pd.to_numeric(dfv["dI"], errors="coerce").to_numpy(dtype=float)
                    arr = np.nan_to_num(arr, nan=0.0)
                    error_y = dict(type="data", array=arr.tolist())

            fig_v.add_trace(go.Scatter(
                x=dfv["U"], y=dfv["I"], mode="markers", name="Измерения",
                error_x=error_x, error_y=error_y
            ))

        curve = st.session_state.vah_curve
        if curve is not None:
            fig_v.add_trace(go.Scatter(x=curve["x"], y=curve["y"], mode="lines", name="Интерполяция"))

        fig_v.update_layout(
            height=420,
            xaxis_title="U, V",
            yaxis_title="I, A",
            hovermode="closest",
            margin=dict(l=60, r=20, t=20, b=50),
        )

        if len(dfv) < 2 and curve is None:
            st.info("ВАХ: нет данных (нужно минимум 2 точки).")
        else:
            st.plotly_chart(fig_v, use_container_width=True)

        if curve is not None:
            x_arr = np.asarray(curve["x"], dtype=float)
            y_arr = np.asarray(curve["y"], dtype=float)
            xq = st.slider("ВАХ: выбрать U", float(x_arr.min()), float(x_arr.max()), float(x_arr.mean()))
            yq = float(np.interp(xq, x_arr, y_arr))
            st.write(f"**I_interp(U={xq:.6g}) = {yq:.6g}**")

    # -------- ACHH plot --------
    if out_mode in ["АЧХ", "ВАХ + АЧХ"]:
        st.markdown("### АЧХ k(f)")
        dfa = sanitize_df(st.session_state.achh_df, ["f", "Uout"])
        fig_a = go.Figure()

        if len(dfa) >= 2:
            dfa = dfa.copy()
            dfa["f"] = pd.to_numeric(dfa["f"], errors="coerce")
            dfa["Uout"] = pd.to_numeric(dfa["Uout"], errors="coerce")
            dfa = dfa.dropna(subset=["f", "Uout"]).sort_values("f")

            Uin_for_points = float(st.session_state.Uin)
            k_points = dfa["Uout"].to_numpy(dtype=float) / Uin_for_points

            error_y = None
            if show_achh_error and "dUout" in dfa.columns:
                du = pd.to_numeric(dfa["dUout"], errors="coerce").to_numpy(dtype=float)
                du = np.nan_to_num(du, nan=0.0)
                dk = du / Uin_for_points
                error_y = dict(type="data", array=dk.tolist())

            fig_a.add_trace(go.Scatter(
                x=dfa["f"], y=k_points, mode="markers", name="Измерения k",
                error_y=error_y
            ))

        acurve = st.session_state.achh_curve
        if acurve is not None:
            fig_a.add_trace(go.Scatter(x=acurve["x"], y=acurve["k"], mode="lines", name="Интерполяция k"))

        fig_a.update_layout(
            height=420,
            xaxis_title="f, Hz",
            yaxis_title="k = Uout/Uin",
            hovermode="closest",
            margin=dict(l=60, r=20, t=20, b=50),
        )
        if x_log:
            fig_a.update_xaxes(type="log")

        if len(dfa) < 2 and acurve is None:
            st.info("АЧХ: нет данных (нужно минимум 2 точки).")
        else:
            st.plotly_chart(fig_a, use_container_width=True)

        if show_db:
            st.markdown("### АЧХ в dB: 20·log10(k)")
            fig_db = go.Figure()

            if len(dfa) >= 2:
                Uin_for_points = float(st.session_state.Uin)
                k_points = dfa["Uout"].to_numpy(dtype=float) / Uin_for_points
                with np.errstate(divide="ignore", invalid="ignore"):
                    db_points = 20.0 * np.log10(np.where(k_points > 0, k_points, np.nan))
                fig_db.add_trace(go.Scatter(x=dfa["f"], y=db_points, mode="markers", name="Измерения dB"))

            if acurve is not None:
                fig_db.add_trace(go.Scatter(x=acurve["x"], y=acurve["db"], mode="lines", name="Интерполяция dB"))

            fig_db.update_layout(
                height=360,
                xaxis_title="f, Hz",
                yaxis_title="dB",
                hovermode="closest",
                margin=dict(l=60, r=20, t=20, b=50),
            )
            if x_log:
                fig_db.update_xaxes(type="log")

            st.plotly_chart(fig_db, use_container_width=True)

        if acurve is not None:
            x_arr = np.asarray(acurve["x"], dtype=float)
            k_arr = np.asarray(acurve["k"], dtype=float)

            if x_log:
                fq_log = st.slider(
                    "АЧХ: выбрать f (log10 Hz)",
                    float(np.log10(x_arr.min())),
                    float(np.log10(x_arr.max())),
                    float(np.log10(np.median(x_arr))),
                )
                fq = float(10 ** fq_log)
            else:
                fq = st.slider("АЧХ: выбрать f (Hz)", float(x_arr.min()), float(x_arr.max()), float(np.median(x_arr)))

            kq = float(np.interp(fq, x_arr, k_arr))
            st.write(f"**k_interp(f={fq:.6g} Hz) = {kq:.6g}**")
            if kq > 0:
                st.write(f"**dB = {(20.0*np.log10(kq)):.6g}**")

if st.session_state.warnings:
    st.warning(" / ".join(st.session_state.warnings))