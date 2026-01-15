import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from wordcloud import WordCloud
import joblib

# KONFIGURACJA
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

stop_words = set(stopwords.words('english'))
stemmer = PorterStemmer()

print(">>> START: TRENING MODELI <<<")

# 1. WCZYTANIE DANYCH
try:
    df = pd.read_csv('spam_NLP.csv', encoding='utf-8')

    if len(df.columns) >= 2:
        df.rename(columns={df.columns[0]: 'label', df.columns[1]: 'text'}, inplace=True)

    df['label'] = df['label'].astype(str).map(
        {'0': 'ham', '1': 'spam', 'ham': 'ham', 'spam': 'spam'}
    )
    df = df.dropna(subset=['label', 'text'])
    df['length'] = df['text'].apply(len)
    df['label_num'] = df['label'].map({'ham': 0, 'spam': 1})

except Exception as e:
    print(f"BŁĄD DANYCH: {e}")
    exit()

# STATYSTYKI
print("\n=== DANE DO SPRAWOZDANIA ===")
print(f"Liczba próbek: {len(df)}")
print(f"HAM: {len(df[df['label'] == 'ham'])} | SPAM: {len(df[df['label'] == 'spam'])}")
print(f"Śr. dł. HAM: {df[df['label'] == 'ham']['length'].mean():.1f}")
print(f"Śr. dł. SPAM: {df[df['label'] == 'spam']['length'].mean():.1f}")
print("===========================\n")


# 2. PREPROCESSING
def preprocess_text(text):
    text = str(text).lower()
    text = re.sub(r'<[^>]+>', ' ', text)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    tokens = text.split()
    tokens = [stemmer.stem(word) for word in tokens if word not in stop_words]
    return " ".join(tokens)


print("Przetwarzanie tekstu...")
df['clean_text'] = df['text'].apply(preprocess_text)

# 3. PODZIAŁ
X_train, X_test, y_train, y_test = train_test_split(
    df['clean_text'], df['label_num'], test_size=0.2, random_state=42, stratify=df['label_num']
)

# 4. TRENING MODELI
print("Trening głównych modeli ...")

final_vec = TfidfVectorizer(max_features=3000, ngram_range=(1, 2))
X_train_fv = final_vec.fit_transform(X_train)
X_test_fv = final_vec.transform(X_test)

models = {
    'Naive Bayes': MultinomialNB(),
    'Log. Regression': LogisticRegression(max_iter=1000),
    'Random Forest': RandomForestClassifier(n_estimators=50, random_state=42),
    'SVM': SVC(kernel='linear')
}

results = []
for name, model in models.items():
    model.fit(X_train_fv, y_train)
    y_pred = model.predict(X_test_fv)
    results.append({
        'Model': name,
        'Accuracy': accuracy_score(y_test, y_pred),
        'Precision': precision_score(y_test, y_pred),
        'Recall': recall_score(y_test, y_pred),
        'F1-Score': f1_score(y_test, y_pred)
    })

# 5. TUNING SVM
print("Tuning SVM (Wersja zoptymalizowana)...")

# KROK A: Szukamy najlepszego C (bez probability dla szybkości)
svm_tuning = SVC(kernel='linear', probability=False)
param_grid = {'C': [0.1, 1, 10]}

grid = GridSearchCV(svm_tuning, param_grid, cv=3, scoring='f1', n_jobs=-1)
grid.fit(X_train_fv, y_train)

best_c = grid.best_params_['C']
print(f"Znaleziono najlepsze C: {best_c}")

# KROK B: Trenowanie modelu z probability=True (dla aplikacji)
print("Trenowanie finalnego modelu z probability=True...")
final_svm = SVC(kernel='linear', C=best_c, probability=True)
final_svm.fit(X_train_fv, y_train)

# Dodajemy wynik Tuned SVM do tabeli
y_best_pred = final_svm.predict(X_test_fv)
results.append({
    'Model': 'SVM (Tuned)',
    'Accuracy': accuracy_score(y_test, y_best_pred),
    'Precision': precision_score(y_test, y_best_pred),
    'Recall': recall_score(y_test, y_best_pred),
    'F1-Score': f1_score(y_test, y_best_pred)
})

# Zapis tabeli
pd.DataFrame(results).to_csv('model_comparison.csv', index=False)

# 6. GENEROWANIE WYKRESÓW

# A. Wykres Tuningu
plt.figure(figsize=(10, 6))
res_df = pd.DataFrame(grid.cv_results_['params'])
res_df['score'] = grid.cv_results_['mean_test_score']
sns.lineplot(x=res_df['C'].astype(str), y=res_df['score'], marker='o', color='purple')
plt.title("Tuning SVM: Wpływ parametru C na F1-Score")
plt.xlabel("Parametr C")
plt.ylabel("F1-Score")
plt.grid(True)
plt.savefig('hyperparameter_tuning.png')

# B. Porównanie Modeli
plt.figure(figsize=(10, 6))
sns.barplot(data=pd.DataFrame(results), x='Model', y='F1-Score', palette='coolwarm')
plt.title('Porównanie F1-Score')
plt.ylim(0.8, 1.0)
plt.savefig('model_comparison_f1.png')

# C. Macierz Pomyłek
cm = confusion_matrix(y_test, y_best_pred)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['HAM', 'SPAM'], yticklabels=['HAM', 'SPAM'])
plt.title('Macierz Pomyłek (SVM Tuned)')
plt.savefig('confusion_matrix_best.png')

# D. Feature Importance (Wagi SVM)
feats = final_vec.get_feature_names_out()
coefs = final_svm.coef_.toarray().flatten()
idx = np.argsort(coefs)[-20:]

plt.figure(figsize=(10, 8))
plt.barh(range(len(idx)), coefs[idx], color='purple')
plt.yticks(range(len(idx)), [feats[i] for i in idx])
plt.title('Najważniejsze słowa wskazujące na SPAM (wagi SVM)')
plt.savefig('feature_importance.png')

# E. PORÓWNANIE WEKTORYZACJI  ---
print("Szczegółowe porównanie wektoryzacji...")

vec_results = []
# Definicja wektoryzatorów
vecs = {
    'Count (BoW)': CountVectorizer(max_features=3000, ngram_range=(1, 2)),
    'TF-IDF': TfidfVectorizer(max_features=3000, ngram_range=(1, 2))
}
# Definicja modeli
models_vec_test = {
    'NB': MultinomialNB(),
    'LR': LogisticRegression(max_iter=1000),
    'RF': RandomForestClassifier(n_estimators=50, random_state=42),
    'SVM': SVC(kernel='linear')  # bez probability
}

for v_name, v_obj in vecs.items():
    print(f"  - Przetwarzanie {v_name}...")
    # Transformujemy dane treningowe i testowe wybranym wektoryzatorem
    X_tr_v = v_obj.fit_transform(X_train)
    X_te_v = v_obj.transform(X_test)

    for m_name, model in models_vec_test.items():
        model.fit(X_tr_v, y_train)
        pred = model.predict(X_te_v)
        f1 = f1_score(y_test, pred)

        vec_results.append({
            'Model': m_name,
            'Vectorizer': v_name,
            'F1-Score': f1
        })

# Zapis i wykres
df_vec = pd.DataFrame(vec_results)
df_vec.to_csv('vectorizer_comparison_results.csv', index=False)

plt.figure(figsize=(10, 6))
# KLUCZOWE: hue='Vectorizer' tworzy zgrupowane słupki
sns.barplot(data=df_vec, x='Model', y='F1-Score', hue='Vectorizer', palette='viridis')
plt.title('Skuteczność modeli: BoW vs TF-IDF')
plt.ylim(0.8, 1.0)
plt.legend(loc='lower right')
plt.savefig('vectorizer_comparison.png')

# 7. ANALIZA BŁĘDÓW
print("Generowanie analizy błędów...")
X_test_original = df.loc[X_test.index, 'text']

error_df = pd.DataFrame({
    'text': X_test_original,
    'true': y_test,
    'pred': y_best_pred
})

error_df[(error_df['true'] == 0) & (error_df['pred'] == 1)].to_csv('error_analysis_FP.csv', index=False)
error_df[(error_df['true'] == 1) & (error_df['pred'] == 0)].to_csv('error_analysis_FN.csv', index=False)

# Wordcloudy
wc_spam = WordCloud(width=800, height=400, background_color='black', max_words=100).generate(
    " ".join(df[df['label'] == 'spam']['clean_text']))
wc_spam.to_file('wordcloud_spam.png')
wc_ham = WordCloud(width=800, height=400, background_color='white', max_words=100).generate(
    " ".join(df[df['label'] == 'ham']['clean_text']))
wc_ham.to_file('wordcloud_ham.png')
plt.figure(figsize=(6, 4));
sns.countplot(x='label', data=df);
plt.savefig('class_dist.png')
plt.figure(figsize=(8, 4));
sns.histplot(data=df, x='length', hue='label', bins=50);
plt.savefig('hist_length.png')

# Zapis
joblib.dump(final_svm, 'spam_model.pkl')
joblib.dump(final_vec, 'tfidf_vectorizer.pkl')
print("TRENING MODELU ZAKONCZONY.")