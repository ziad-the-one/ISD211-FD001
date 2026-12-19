"""Check the saved artifacts and the Streamlit upload workflow without retraining."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest
root = Path(__file__).resolve().parent
sys.path.insert(0,str(root/"Prediction"))
from predict import load_csv,forecast
from preprocessing import columns
from sklearn.metrics import mean_absolute_error,f1_score

_,cleaned,issues=load_csv(root/"Dataset"/"modified_dataset.csv")
assert issues.tolist()==[20]*6
pd.testing.assert_frame_equal(cleaned,pd.read_csv(root/"Dataset"/"cleaned_dataset.csv"))
print("Six controlled error types and cleaned data verified.")
test=pd.read_csv(root/"Dataset"/"Raw"/"test_FD001.txt",header=None,sep=r"\s+",names=columns)
pred=forecast(test)
record=pd.read_csv(root/"Results"/"test_predictions.csv")
np.testing.assert_allclose(pred,record[pred.columns],atol=1e-7)
assert len(pred)==100
assert round(mean_absolute_error(record.RUL,pred["Tree Regressor"]),2)==20.26
assert round(f1_score(record.Failure_Risk,pred["Logistic Regression"]),4)==.9796
print("All 400 predictions reproduced from raw test histories with saved models.")
app=AppTest.from_file(str(root/"GUI"/"app.py"),default_timeout=35).run()
assert app.info and not app.exception
for b in [b"",b"wrong,header\n1,2\n"]:
    app.get("file_uploader")[0].upload("bad.csv",b,"text/csv").run()
    assert app.error and not app.exception
    print(app.error[0].value)
    app.get("file_uploader")[0].clear().run()
app.get("file_uploader")[0].upload("engines.csv",(root/"Prediction"/"sample_input.csv").read_bytes(),"text/csv").run()
assert not app.exception and not app.error and len(app.dataframe)>=6
expected=pd.read_csv(root/"Results"/"saved_predictions.csv")
np.testing.assert_allclose(app.dataframe[0].value,expected.round(2))
print("Streamlit sample file, empty input, wrong headers and seven prediction rows verified.")
