import numpy as np
import pandas as pd

from analise_f5 import PASTA_SAIDA, TECNICAS
from baseline import ALVO, CATEGORICAS, NUMERICAS, RAIZ, carregar_e_limpar
from grade_f5 import montar_pipeline


def main():
    df_res = pd.read_csv(PASTA_SAIDA / "todas_configuracoes.csv")
    validos = df_res[
        (df_res["conjunto"] == "completo") & (df_res["alvo_log"] == True)
    ].sort_values("mae_media")

    campeao = validos.iloc[0]
    cfg = {c: str(campeao[c]) for c in TECNICAS}

    df = carregar_e_limpar()
    X = df[NUMERICAS + CATEGORICAS].copy()
    y = df[ALVO].to_numpy()
    y_log = np.log1p(y)

    prep = montar_pipeline(cfg)
    X_proc = prep.fit_transform(X, y_log)

    nomes_colunas = [f"feat_{i:02d}" for i in range(X_proc.shape[1])]
    df_saida = pd.DataFrame(X_proc, columns=nomes_colunas)
    df_saida["valor_avaliacao"] = y
    df_saida["valor_avaliacao_log1p"] = y_log

    destino = RAIZ / "data" / "processed" / "itbi_melhor_config.csv"
    destino.parent.mkdir(parents=True, exist_ok=True)
    df_saida.to_csv(destino, index=False)

    print("=== RESUMO ANTES vs. DEPOIS (CONFIGURACAO CAMPEA) ===")
    print(f"ID Campeao: {campeao['id']}")
    print(f"Configuracao: {cfg}")
    print(f"Instancias apos limpeza: {len(df)}")
    print(
        f"Atributos originais (X): {X.shape[1]} "
        f"({len(NUMERICAS)} numericas, {len(CATEGORICAS)} categoricas)"
    )
    print(f"Atributos apos transformacao: {X_proc.shape[1]}")
    print(
        f"Valores ausentes antes: {int(X.isna().sum().sum())} | "
        f"depois: {int(np.isnan(X_proc).sum())}"
    )
    print(
        f"Assimetria alvo (R$): {pd.Series(y).skew():.2f} -> "
        f"log1p: {pd.Series(y_log).skew():.2f}"
    )
    print(f"Dataset ilustrativo salvo em: {destino}")


if __name__ == "__main__":
    main()