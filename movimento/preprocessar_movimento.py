import pandas as pd
from normalizacao import normalizar


df = pd.read_csv("dados/movimento/brutos/movimento.csv")

nomes = []
for i in range(21):
    nomes += [f"x{i}", f"y{i}", f"z{i}"]

partes = [df["letra"]]

tamanho0 = ((df["q0_x9"] - df["q0_x0"]) ** 2 + (df["q0_y9"] - df["q0_y0"]) ** 2) ** 0.5

for q in range(30):
    colunas_q = []
    for i in range(21):
        colunas_q += [f"q{q}_x{i}", f"q{q}_y{i}", f"q{q}_z{i}"]

    tabela_q = df[colunas_q]
    tabela_q.columns = nomes
    forma_q = normalizar(tabela_q)

    desloc_x = (df[f"q{q}_x0"] - df["q0_x0"]) / tamanho0
    desloc_y = (df[f"q{q}_y0"] - df["q0_y0"]) / tamanho0

    forma_q.columns = colunas_q
    forma_q[f"q{q}_dx"] = desloc_x
    forma_q[f"q{q}_dy"] = desloc_y

    partes.append(forma_q)

df_processado = pd.concat(partes, axis=1)

df_processado.to_csv("dados/movimento/processados/movimento.csv", index=False)

print(df_processado.shape)
