import pandas as pd
from normalizacao import normalizar


df = pd.read_csv("dados/brutos/dados.csv")

X = df.drop(columns= "letra")
y = df["letra"]

X = normalizar(X)

df_processado = pd.concat([y, X], axis=1)

df_processado.to_csv("dados/processados/dados.csv", index=False)


print("feito")