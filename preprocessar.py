import glob

import pandas as pd
from normalizacao import normalizar

for caminho_bruto in glob.glob("dados/brutos/*.csv"):
    df = pd.read_csv(caminho_bruto)

    X = df.drop(columns="letra")
    y = df["letra"]

    X = normalizar(X)

    df_processado = pd.concat([y, X], axis=1)

    caminho_processado = caminho_bruto.replace("brutos", "processados")
    df_processado.to_csv(caminho_processado, index=False)

    print(f"{caminho_bruto} → {caminho_processado} ({len(df_processado)} linhas)")
