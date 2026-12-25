from pathlib import Path
import re, pandas as pd, matplotlib.pyplot as plt, joblib
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score, ConfusionMatrixDisplay, confusion_matrix
ROOT=Path(__file__).resolve().parent
df=pd.read_csv(ROOT/"data/amazon_reviews_sample.csv").dropna(subset=["review_text","sentiment"])
def clean_text(x):
    x=str(x).lower()
    x=re.sub(r"http\\S+|www\\S+"," ",x)
    x=re.sub(r"[^a-z\\s]"," ",x)
    return re.sub(r"\\s+"," ",x).strip()
df["clean_review"]=df.review_text.apply(clean_text)
Xtr,Xte,ytr,yte=train_test_split(df.clean_review,df.sentiment,test_size=.25,random_state=42,stratify=df.sentiment)
model=Pipeline([("tfidf",TfidfVectorizer(stop_words="english",ngram_range=(1,2),max_features=5000)),("classifier",LogisticRegression(max_iter=1000,class_weight="balanced"))])
model.fit(Xtr,ytr); pred=model.predict(Xte)
out=ROOT/"outputs"; out.mkdir(exist_ok=True)
(out/"classification_report.txt").write_text(f"Accuracy: {accuracy_score(yte,pred):.3f}\\n\\n"+classification_report(yte,pred),encoding="utf-8")
joblib.dump(model,out/"sentiment_model.joblib")
df.sentiment.value_counts().reindex(["positive","neutral","negative"]).plot(kind="bar",figsize=(7,4))
plt.title("Review Sentiment Distribution"); plt.xlabel("Sentiment"); plt.ylabel("Reviews"); plt.xticks(rotation=0); plt.tight_layout(); plt.savefig(out/"sentiment_distribution.png",dpi=150); plt.close()
cm=confusion_matrix(yte,pred,labels=["negative","neutral","positive"])
ConfusionMatrixDisplay(cm,display_labels=["negative","neutral","positive"]).plot(values_format="d")
plt.title("Sentiment Classification - Confusion Matrix"); plt.tight_layout(); plt.savefig(out/"confusion_matrix.png",dpi=150); plt.close()
print("Reviews:",len(df),"| Accuracy on illustrative sample:",round(accuracy_score(yte,pred),3))
print(classification_report(yte,pred))
