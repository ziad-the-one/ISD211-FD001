from pathlib import Path
import sys
import pandas as pd
import streamlit as st

base = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(base/"Prediction"))
from predict import load_csv, forecast

st.set_page_config(page_title="FD001 | Engine review",layout="wide")
st.caption("ISD211    /    NASA C-MAPSS    /    FD001")
st.title("Engine maintenance review")
st.write("Upload a raw CSV with one row per cycle, starting at cycle 1. Each prediction uses the last observed cycle per engine.")
st.caption("Class 1 means 30 or fewer cycles remaining. Educational simulation only.")
sample = base/"Prediction"/"sample_input.csv"
with st.sidebar:
    st.header("Data source")
    upload = st.file_uploader("Engine histories",type=["csv"])
    demo = st.checkbox("Use seven sample engines",value=False)
    st.download_button("Download sample CSV",sample.read_bytes(),"sample_input.csv")
    st.caption("Use the sample column names. Include the ID, cycle, 3 settings and 21 sensors. Extra columns are ignored.")
if upload is None and not demo:
    st.info("Choose a CSV or select the sample in the sidebar to begin.")
    st.stop()
try:
    raw,df,issues = load_csv(upload if upload is not None else sample)
    out = forecast(df)
except (ValueError,TypeError,OSError,OverflowError) as error:
    st.error(f"Could not process the file. {error}")
    st.stop()

cols = st.columns(4)
for col,label,val in zip(cols,["Engines","Clean cycles","Logistic alerts","Tree alerts"],
                         [len(out),len(df),out.iloc[:,4].sum(),out.iloc[:,5].sum()]):
    col.metric(label,f"{int(val):,}")
st.subheader("Predictions from saved models")
st.caption("The first two models estimate remaining cycles. The last two predict 0 or 1.")
st.dataframe(out.round(2),hide_index=True,width="stretch")
if (out.iloc[:,2:4]<0).any().any():
    st.warning("Negative estimates are invalid and require review. Raw outputs are retained for transparency.")
st.download_button("Export predictions",out.to_csv(index=False),"predictions.csv")
left,right=st.columns(2)
engine=left.selectbox("Engine for sensor history",df.engine_id.unique())
with left:
    st.write("Sensor 4 by operating cycle")
    series=df[df.engine_id==engine].set_index("cycle").sensor_4
    st.line_chart(pd.DataFrame({"Reading":series,"5-cycle mean":series.rolling(5,min_periods=1).mean()}),height=245)
with right:
    st.write("Estimated remaining cycles by engine")
    st.bar_chart(out.set_index("engine_id").iloc[:,1:3],stack=False,height=290)
st.subheader("Data preview and cleaning")
st.dataframe(raw.head(8),hide_index=True)
st.write(f"Removed {len(raw)-len(df)} exact duplicates. Normalized numeric formats, checked cycle order and filled isolated invalid readings from the same engine's history.")
st.dataframe(issues.rename("Flagged before cleaning").to_frame())
st.subheader("Descriptive statistics")
st.dataframe(df.drop(columns="engine_id").describe().T.round(3))
st.subheader("Reference scores on the official test fleet")
st.caption("These scores use 100 labeled test engines and are independent of the uploaded file.")
for kind in ["regression","classification"]:
    st.dataframe(pd.read_csv(base/"Results"/f"test_{kind}.csv",index_col=0).round(4))
