import warnings, numpy as np, pandas as pd, json
from sklearn.model_selection import StratifiedKFold, RandomizedSearchCV, train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
warnings.filterwarnings("ignore")
SEED=42
df=pd.read_csv("data/telco.csv"); df["TotalCharges"]=pd.to_numeric(df["TotalCharges"],errors="coerce")
df["y"]=(df["Churn"]=="Yes").astype(int)
X=df.drop(columns=["customerID","Churn","y"]); y=df["y"].values
num=X.select_dtypes(include=[np.number]).columns.tolist(); cat=[c for c in X.columns if c not in num]
X_tr,X_tmp,y_tr,y_tmp=train_test_split(X,y,test_size=.40,stratify=y,random_state=SEED)
pre=ColumnTransformer([("num",SimpleImputer(strategy="median"),num),("cat",OneHotEncoder(handle_unknown="ignore"),cat)])
pipe=Pipeline([("pre",pre),("clf",XGBClassifier(eval_metric="logloss",random_state=SEED,n_jobs=4))])
grid={"clf__n_estimators":[200,400,700],"clf__max_depth":[2,3,4,6],"clf__learning_rate":[0.02,0.05,0.1],
      "clf__subsample":[0.7,0.9,1.0],"clf__colsample_bytree":[0.6,0.8,1.0],
      "clf__min_child_weight":[1,5,10],"clf__reg_lambda":[1,3,10]}
cv=StratifiedKFold(5,shuffle=True,random_state=SEED)
s=RandomizedSearchCV(pipe,grid,n_iter=40,scoring="average_precision",cv=cv,random_state=SEED,n_jobs=4)
s.fit(X_tr,y_tr)
print("best XGB cv PR-AUC:",round(s.best_score_,4)); print(json.dumps({k.replace('clf__',''):v for k,v in s.best_params_.items()},indent=1))
pre2=ColumnTransformer([("num",Pipeline([("i",SimpleImputer(strategy="median")),("s",StandardScaler())]),num),("cat",OneHotEncoder(handle_unknown="ignore"),cat)])
lr=Pipeline([("pre",pre2),("clf",LogisticRegression(max_iter=3000,random_state=SEED))])
g2={"clf__C":[0.03,0.1,0.3,1,3,10]}
s2=RandomizedSearchCV(lr,g2,n_iter=6,scoring="average_precision",cv=cv,random_state=SEED,n_jobs=4)
s2.fit(X_tr,y_tr); print("best LogReg cv PR-AUC:",round(s2.best_score_,4),"C=",s2.best_params_["clf__C"])
json.dump({"xgb":{k.replace('clf__',''):v for k,v in s.best_params_.items()},"xgb_cv":round(s.best_score_,4),
           "lr_C":s2.best_params_["clf__C"],"lr_cv":round(s2.best_score_,4)},open("outputs/tuning.json","w"),indent=2)
