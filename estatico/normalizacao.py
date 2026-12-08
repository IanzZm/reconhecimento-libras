def normalizar(X):
    X = X.copy()  # trabalha numa cópia, sem alterar a tabela original

    for eixo in "xyz":
        colunas = []
        for i in range(21):
            colunas.append(f"{eixo}{i}")
        X[colunas] = X[colunas].sub(X[f"{eixo}0"], axis=0)



    tamanho = ((X["x9"] ** 2) + (X["y9"] ** 2) ) ** 0.5

    X = X.div(tamanho, axis=0, level=None, fill_value=None)
    return X
