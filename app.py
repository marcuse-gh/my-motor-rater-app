import streamlit as st
import numpy as np
import pandas as pd
import joblib

st.set_page_config(
    page_title="Malaysia Motor Rating Tool (4-Model Interactive Rater)",
    page_icon="🚗",
    layout="wide"
)

@st.cache_resource
def load_bundle():
    return joblib.load("motor_pricing_models.joblib")

bundle = load_bundle()
cats = bundle["categories"]
metrics = bundle["metrics"]

st.title("🚗 Malaysia Motor Commercial Rating Tool")
st.caption("Interactive Streamlit version of Motor Rating Tool_Full with live 4-model switching.")

# ==============================================================================
# MODEL ENGINE TOGGLE
# ==============================================================================
model_choice = st.radio(
    "Select Technical Pure Premium Model Engine:",
    options=[
        "1. Hybrid (GLM + LightGBM)",
        "2. Refined Tweedie GLM",
        "3. Regularized XGBoost",
        "4. Regularized LightGBM",
    ],
    horizontal=True
)

m_info = metrics[model_choice]
mc1, mc2, mc3, mc4 = st.columns(4)

def compact_kpi(col, label, value):
    col.markdown(
        f"""
        <div style="padding: 6px 10px; border-radius: 6px; border: 1px solid rgba(128,128,128,0.2);">
            <div style="font-size: 0.75rem; opacity: 0.75; margin-bottom: 2px;">{label}</div>
            <div style="font-size: 1.05rem; font-weight: 600;">{value}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

compact_kpi(mc1, "Active Engine", model_choice.split(". ")[1])
compact_kpi(mc2, "Normalized Gini", f"{m_info['Gini']:.4f}")
compact_kpi(mc3, "Overall A/E Ratio", f"{m_info['AE']:.4f}")
compact_kpi(mc4, "Test Tweedie Deviance", f"{m_info['Deviance']:.4f}")


st.divider()

# ==============================================================================
# SECTION 1 & SECTION 2 SIDE-BY-SIDE (MATCHING EXCEL RATER INPUTS)
# ==============================================================================
left_col, right_col = st.columns([1.35, 1.0], gap="large")

with left_col:
    st.subheader("1. Risk Rating Variables")
    r1c1, r1c2 = st.columns(2)

    with r1c1:
        ncd = st.selectbox("NCD", cats["NCD"], index=cats["NCD"].index("55%"))
        region = st.selectbox("Region", cats["Region"], index=cats["Region"].index("Klang Valley"))
        veh_make = st.selectbox("VehMake", cats["VehMake"], index=cats["VehMake"].index("Perodua"))
        body_type = st.selectbox("BodyType", cats["BodyType"], index=cats["BodyType"].index("Hatchback"))
        default_fuel = "Electric" if veh_make in ["BYD", "Tesla"] else "Petrol"
        fuel_type = st.selectbox("FuelType", cats["FuelType"], index=cats["FuelType"].index(default_fuel))
        driv_age = st.number_input("Driver Age (18-80)", min_value=18, max_value=80, value=34, step=1)
        veh_age = st.number_input("Vehicle Age (0-20)", min_value=0, max_value=20, value=3, step=1)
        max_ten = max(0, int(driv_age) - 18)
        license_tenure = st.number_input("License Tenure (Years)", min_value=0, max_value=max_ten, value=min(12, max_ten), step=1)

    with r1c2:
        gender = st.selectbox("Gender", cats["Gender"], index=cats["Gender"].index("Male"))
        marital_status = st.selectbox("MaritalStatus", cats["MaritalStatus"], index=cats["MaritalStatus"].index("Married"))
        usage = st.selectbox("Usage", cats["Usage"], index=cats["Usage"].index("Commuting"))
        coverage_type = st.selectbox("CoverageType", cats["CoverageType"], index=cats["CoverageType"].index("Comprehensive"))
        engine_cc = st.number_input(
            "EngineCC (0 if Electric)",
            min_value=0,
            max_value=5000,
            value=0 if fuel_type == "Electric" else 1500,
            step=100,
            disabled=(fuel_type == "Electric")
        )
        sum_insured = st.number_input("SumInsured_MYR (RM)", min_value=1000.0, max_value=1000000.0, value=65000.0, step=1000.0)
        exposure = st.number_input("Policy Exposure (Years)", min_value=0.05, max_value=1.00, value=1.00, step=0.05)

with right_col:
    st.subheader("2. Commercial Loadings, Floor & Taxes")
    fixed_exp = st.number_input("Fixed Policy Expense (MYR)", min_value=0.0, value=50.00, step=5.0)
    var_exp_pct = st.number_input("Variable Expense Loading (%)", min_value=0.0, max_value=50.0, value=15.0, step=0.5) / 100.0
    comm_pct = st.number_input("Commission (%)", min_value=0.0, max_value=40.0, value=10.0, step=0.5) / 100.0
    profit_pct = st.number_input("Target Profit Margin (%)", min_value=0.0, max_value=40.0, value=5.0, step=0.5) / 100.0
    min_floor = st.number_input("Minimum Premium Floor (MYR)", min_value=0.0, value=150.00, step=10.0)
    sst_pct = st.number_input("Service Tax / SST (%)", min_value=0.0, max_value=25.0, value=8.0, step=0.5) / 100.0
    stamp_duty = st.number_input("Stamp Duty (MYR)", min_value=0.0, value=10.00, step=1.0)

# ==============================================================================
# COMPUTE TECHNICAL PURE PREMIUM ACROSS ALL 4 MODELS
# ==============================================================================
effective_cc = 0 if fuel_type == "Electric" else int(engine_cc)

raw_row = pd.DataFrame([{
    "NCD": ncd,
    "Region": region,
    "VehMake": veh_make,
    "BodyType": body_type,
    "FuelType": fuel_type,
    "DrivAge": int(driv_age),
    "LicenseTenure": int(license_tenure),
    "VehAge": int(veh_age),
    "Gender": gender,
    "MaritalStatus": marital_status,
    "Usage": usage,
    "CoverageType": coverage_type,
    "EngineCC": effective_cc,
    "SumInsured_MYR": float(sum_insured),
}])

# Engineered features for Refined Tweedie GLM
df_glm_in = raw_row.copy()
df_glm_in["DrivAgeBand"] = pd.cut(df_glm_in["DrivAge"], bins=[17, 24, 35, 50, 65, 80]).astype(str)
df_glm_in["VehAgeBand"] = pd.cut(df_glm_in["VehAge"], bins=[-1, 2, 5, 10, 20]).astype(str)
df_glm_in["TenureBand"] = pd.cut(df_glm_in["LicenseTenure"], bins=[-1, 2, 5, 10, 60]).astype(str)
df_glm_in["LogSumInsured"] = np.log(df_glm_in["SumInsured_MYR"])
df_glm_in["Comp_x_LogSI"] = (df_glm_in["CoverageType"] == "Comprehensive").astype(float) * df_glm_in["LogSumInsured"]

# Categorical features for LightGBM, Hybrid & XGBoost
df_tree_in = raw_row[bundle["cat_cols_tree"] + bundle["num_cols_tree"]].copy()
for c in bundle["cat_cols_tree"]:
    df_tree_in[c] = df_tree_in[c].astype("category")

pred_glm = float(bundle["tweedie_glm"].predict(df_glm_in)[0])
pred_lgbm = float(bundle["lightgbm"].predict(df_tree_in)[0])
pred_hybrid = float(pred_glm * bundle["hybrid_gbm"].predict(df_tree_in)[0])
pred_xgb = float(bundle["xgboost"].predict(df_tree_in)[0])

all_annual_preds = {
    "1. Hybrid (GLM + LightGBM)": pred_hybrid,
    "2. Refined Tweedie GLM": pred_glm,
    "3. Regularized XGBoost": pred_xgb,
    "4. Regularized LightGBM": pred_lgbm,
}

# ==============================================================================
# SECTION 3: EXACT EXCEL PREMIUM CALCULATION SUMMARY
# ==============================================================================
total_pct_loading = var_exp_pct + comm_pct + profit_pct

if total_pct_loading >= 0.95:
    st.error("⚠️ Variable Expense % + Commission % + Target Profit Margin % must be less than 95%.")
else:
    annual_pure = all_annual_preds[model_choice]
    policy_pure = annual_pure * exposure
    loaded_gross = (policy_pure + fixed_exp) / (1.0 - total_pct_loading)
    floor_triggered = loaded_gross < min_floor
    gross_office = max(loaded_gross, min_floor)

    var_exp_amt = gross_office * var_exp_pct
    comm_amt = gross_office * comm_pct
    profit_amt = gross_office * profit_pct
    sst_amt = gross_office * sst_pct
    total_payable = gross_office + sst_amt + stamp_duty

    st.divider()
    st.subheader(f"3. Premium Calculation Summary — {model_choice}")

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Annual Pure Premium (1.0 Yr)", f"RM {annual_pure:,.2f}")
    k2.metric("Policy Pure Premium", f"RM {policy_pure:,.2f}")
    k3.metric("Gross Office Premium", f"RM {gross_office:,.2f}", delta="Floor Triggered" if floor_triggered else "Above Floor")
    k4.metric("Total Customer Payable", f"RM {total_payable:,.2f}")

    summary_rows = [
        {"Line Item": "Annual Pure Premium (1.0 Exposure)", "Amount / Value": f"RM {annual_pure:,.2f}", "Rule / Formula Notes": f"Technical Risk Cost (1 Year) via {model_choice.split('. ')[1]}"},
        {"Line Item": "Policy Pure Premium (Exposure-Adjusted)", "Amount / Value": f"RM {policy_pure:,.2f}", "Rule / Formula Notes": f"Annual Pure Premium × {exposure:.2f} Exposure"},
        {"Line Item": "Fixed Policy Expense", "Amount / Value": f"RM {fixed_exp:,.2f}", "Rule / Formula Notes": "Fixed Dollar Add-on"},
        {"Line Item": "Variable Expense Amount", "Amount / Value": f"RM {var_exp_amt:,.2f}", "Rule / Formula Notes": f"{var_exp_pct*100:.1f}% of Gross Office Premium"},
        {"Line Item": "Commission Amount", "Amount / Value": f"RM {comm_amt:,.2f}", "Rule / Formula Notes": f"{comm_pct*100:.1f}% of Gross Office Premium"},
        {"Line Item": "Target Profit Margin Amount", "Amount / Value": f"RM {profit_amt:,.2f}", "Rule / Formula Notes": f"{profit_pct*100:.1f}% of Gross Office Premium"},
        {"Line Item": "Loaded Gross Premium (Pre-Floor)", "Amount / Value": f"RM {loaded_gross:,.2f}", "Rule / Formula Notes": "(Policy Pure + Fixed Exp) / (1 - Var Exp% - Comm% - Profit%)"},
        {"Line Item": "Gross Office Premium (After Min Floor)", "Amount / Value": f"RM {gross_office:,.2f}", "Rule / Formula Notes": f"MAX(Loaded Gross, RM {min_floor:,.2f} Floor) → {'Floor Triggered' if floor_triggered else 'Above Floor'}"},
        {"Line Item": "Service Tax / SST", "Amount / Value": f"RM {sst_amt:,.2f}", "Rule / Formula Notes": f"{sst_pct*100:.1f}% of Gross Office Premium"},
        {"Line Item": "Stamp Duty", "Amount / Value": f"RM {stamp_duty:,.2f}", "Rule / Formula Notes": "Fixed Statutory Duty"},
        {"Line Item": "Total Customer Payable (Incl. SST & Stamp Duty)", "Amount / Value": f"RM {total_payable:,.2f}", "Rule / Formula Notes": "Gross Office Premium + SST + Stamp Duty"},
        ]
    st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)

    # Side-by-side comparison across all 4 models using the exact same loadings
    with st.expander("📊 Side-by-Side Comparison Across All 4 Models (Using Your Entered Loadings & Taxes)", expanded=True):
        comp_rows = []
        for name, ann_p in all_annual_preds.items():
            pol_p = ann_p * exposure
            pre_fl = (pol_p + fixed_exp) / (1.0 - total_pct_loading)
            gross_p = max(pre_fl, min_floor)
            tot_p = gross_p * (1.0 + sst_pct) + stamp_duty
            comp_rows.append({
                "Model": name,
                "Status": "✅ Selected" if name == model_choice else "",
                "Annual Pure (RM)": round(ann_p, 2),
                "Policy Pure (RM)": round(pol_p, 2),
                "Pre-Floor Gross (RM)": round(pre_fl, 2),
                "Gross Office (RM)": round(gross_p, 2),
                "Total Payable (RM)": round(tot_p, 2),
            })
        st.dataframe(pd.DataFrame(comp_rows), use_container_width=True, hide_index=True)
