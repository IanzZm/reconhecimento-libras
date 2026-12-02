import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier

meus = pd.read_csv("dados/processados/dados.csv")
roboflow = pd.read_csv("dados/processados/roboflow.csv")

letras = sorted(meus["letra"].unique())
roboflow = roboflow[roboflow["letra"].isin(letras)]

meus_treino, meus_teste = train_test_split(
    meus, test_size=0.5, random_state=42, stratify=meus["letra"]
)

X_test = meus_teste.drop(columns="letra")
y_test = meus_teste["letra"]


def espelhar(X, y):
    copia_X = X.copy()
    colunas_x = [f"x{i}" for i in range(21)]
    copia_X[colunas_x] = copia_X[colunas_x] * -1
    X = pd.concat([X, copia_X], ignore_index=True)
    y = pd.concat([y, y.copy()], ignore_index=True)
    return X, y


def criar_modelos():
    return {
        "knn": KNeighborsClassifier(n_neighbors=5),
        "randomforest": RandomForestClassifier(random_state=42),
        "histogram": HistGradientBoostingClassifier(random_state=42),
        "mlp": MLPClassifier(random_state=42, max_iter=1000),
    }


experimentos = {
    "só minhas mãos": meus_treino,
    "só Roboflow": roboflow,
    "Roboflow + minhas": pd.concat([roboflow, meus_treino], ignore_index=True),
}

print(f"Teste: {len(meus_teste)} exemplos das minhas mãos (metade que nenhum modelo viu)\n")

resultados = {}
previsoes_hgb = {}

for nome_exp, treino in experimentos.items():
    X_train, y_train = espelhar(treino.drop(columns="letra"), treino["letra"])
    resultados[nome_exp] = {}
    for nome_modelo, modelo in criar_modelos().items():
        modelo.fit(X_train, y_train)
        previsao = modelo.predict(X_test)
        resultados[nome_exp][nome_modelo] = accuracy_score(y_test, previsao)
        if nome_modelo == "histogram":
            previsoes_hgb[nome_exp] = previsao

tabela = pd.DataFrame(resultados).T
print("Acurácia no teste:")
print((tabela * 100).round(1).to_string())

print("\nRecall do E (histogram):")
for nome_exp, previsao in previsoes_hgb.items():
    acertos_e = ((y_test == "e") & (previsao == "e")).sum()
    total_e = (y_test == "e").sum()
    print(f"  {nome_exp:18s} {acertos_e}/{total_e}")

print("\nMatriz de confusão (histogram, Roboflow + minhas):")
print(pd.DataFrame(
    confusion_matrix(y_test, previsoes_hgb["Roboflow + minhas"], labels=letras),
    index=letras, columns=letras,
))
print()
print(classification_report(y_test, previsoes_hgb["Roboflow + minhas"], labels=letras))
