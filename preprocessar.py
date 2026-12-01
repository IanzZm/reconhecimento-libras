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

df_processado = pd.concat([y, X], axis=1)

df_processado.to_csv("dados/processados/dados.csv", index=False)


print("feito")