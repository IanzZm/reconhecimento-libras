import pandas as pd


df = pd.read_csv("dados/brutos/dados.csv")

X = df.drop(columns= "letra")
y = df["letra"]




for eixo in "xyz":
    colunas = []
    for i in range(21):
        colunas.append(f"{eixo}{i}")
    X[colunas] = X[colunas].sub(X[f"{eixo}0"], axis=0)



tamanho = ((X["x9"] ** 2) + (X["y9"] ** 2) ) ** 0.5

X = X.div(tamanho, axis=0, level=None, fill_value=None)

copia_X = X.copy()

colunas = []
for i in range(21):
    colunas.append(f"x{i}")

copia_X[colunas] = copia_X[colunas] * -1

X = pd.concat([X, copia_X], ignore_index=True)

copia_y = y.copy()
y = pd.concat([y,copia_y], ignore_index=True)

df = pd.concat([X, y], axis=1)

df.to_csv("dados/processados/dados.csv", index= False)


print("feito")