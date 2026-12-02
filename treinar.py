import glob
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix, classification_report
import joblib



tabelas = []
for caminho in glob.glob("dados/processados/*.csv"):
    tabelas.append(pd.read_csv(caminho))

df = pd.concat(tabelas, ignore_index=True)

print(df.shape)
print(df["letra"].nunique())

X = df.drop(columns= "letra")
y = df["letra"]


X_temp, X_test, y_temp, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=0.25, random_state=42, stratify=y_temp
)

copia_X = X_train.copy()

colunas = []
for i in range(21):
    colunas.append(f"x{i}")

copia_X[colunas] = copia_X[colunas] * -1

X_train = pd.concat([X_train, copia_X], ignore_index=True)

copia_y = y_train.copy()
y_train = pd.concat([y_train,copia_y], ignore_index=True)


modelos = {
    "knn": KNeighborsClassifier(n_neighbors=5),
    "randomforest": RandomForestClassifier( random_state=42),
    "histogram" : HistGradientBoostingClassifier(random_state=42),
    "mlp" : MLPClassifier(random_state=42, max_iter=1000)
}

melhor_nome = ""
melhor_nota = 0

for nome, modelo in modelos.items():
    modelo.fit(X_train, y_train)

    prev = modelo.predict(X_val)
    nota = accuracy_score(y_val, prev)
    print(nome, nota)

    if nota > melhor_nota:
        melhor_nota = nota
        melhor_nome = nome

print("melhor na validação:", melhor_nome)

modelo_final = modelos[melhor_nome]
previsao = modelo_final.predict(X_test)
nota = accuracy_score(y_test, previsao)
print("nota no teste:", nota)
cm = confusion_matrix(y_test, previsao)
print(cm)
report = classification_report(y_test, previsao)
print(report)

joblib.dump(modelo_final, "modelos/modelo.joblib")
