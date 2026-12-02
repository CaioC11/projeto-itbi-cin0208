<!--Capsule render cima-->
<p align="center">
  <img src="https://capsule-render.vercel.app/api?type=waving&height=130&color=0:FF8C00,100:FF6B35&v=99&version=3&cache=1" width="100%" />
</p>


---

<!-- Subtítulo Disciplina -->
<h1 align="center" style="border-bottom: none !important; padding-bottom: 0 !important; margin-top: 20px;">Predição de Valor de Imóvel com kNN</h1>
<h3 align="center" style="border-bottom: none !important; padding-bottom: 0 !important; color: #666;">Ciência de Dados — CIN0208 (UFPE, 2026.2)</h3>
<br>

<!--Capsule render cima área do sumário e resumo-->
<p align="center">
  <img src="https://capsule-render.vercel.app/api?type=waving&height=130&color=0:FF8C00,100:FF6B35&v=99&version=3&cache=1" width="100%" />
</p>

<h2 style="border-bottom: none !important; padding-bottom: 0 !important;"> Sumário</h2>

- [Resumo do Projeto](#resumo)
- [Principais Resultados](#principais-resultados)
- [Guia de Reprodução](#guia-de-reprodução)
- [Arquitetura do Projeto](#arquitetura-do-projeto)
- [Dataset](#dataset-e-contexto)
- [Tecnologias Utilizadas](#tecnologias-utilizadas)
- [Equipe](#equipe-desenvolvimento)

---

<a id="resumo"></a>
<h2 style="border-bottom: none !important; padding-bottom: 0 !important;"> Resumo</h2>

> Projeto de **Ciência de Dados** desenvolvido como desafio da disciplina **CIN0208** do Centro de Informática da UFPE, focado na **previsão de valor de avaliação imobiliária** em Recife utilizando exclusivamente o algoritmo **k-Nearest Neighbors (`KNeighborsRegressor` com configuração padrão)** como regressor.
>
> A solução foi construída a partir de dados do **ITBI (Imposto sobre Transmissão de Bens Imóveis) de 2025**, cobrindo desde a **análise exploratória (EDA) das variáveis alvo, numéricas e categóricas** até a **avaliação sistemática de 202 configurações únicas de pré-processamento** sob validação cruzada **10-fold** (`random_state=42`), com todos os transformadores e técnicas de reamostragem ajustados estritamente dentro de cada fold de treino para evitar *data leakage*.
>
> A EDA demonstra que **área construída tem correlação de Pearson de aproximadamente 0,92 com o valor de avaliação**, revela **heterogeneidade espacial** relevante (bairros como São José e Santo Antônio apresentam variações de **R$ 7,5 mil vs R$ 1,5 mil por m²**) e evidencia a necessidade crítica de normalização: sem ela, `sfh` responde por cerca de **95,5% da distância euclidiana quadrática média**, enquanto a contribuição de `area_construida` fica próxima de zero.
>
> Na etapa experimental, foram combinadas estratégias de imputação de faltantes, tratamento de outliers, codificação de variáveis categóricas, escalonamento, seleção e ponderação de atributos, redução de dimensionalidade (PCA) e reamostragem na cauda direita, acompanhadas de análise por quartil de preço, custo computacional e teste pareado de **Wilcoxon com correção Holm-Bonferroni**.

---

<a id="principais-resultados"></a>
<h2 style="border-bottom: none !important; padding-bottom: 0 !important;"> Principais Resultados</h2>

Todas as métricas abaixo são reportadas na **escala original em reais (R$)** após inversão (`expm1`) da transformação logarítmica do alvo (`log1p`), avaliadas em validação cruzada **10-fold** com `KNeighborsRegressor(n_neighbors=5, weights="uniform", metric="minkowski", p=2)`:

| Modelo / Configuração | Estratégia Principal | MAE Médio (R$) | Desvio MAE (R$) | RMSE Médio (R$) | MAPE Médio | R² Médio |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Campeão (`daafa462a0a2`)** | `mediana_bairro` + `ordinal` + `standard` + `pond_spearman` + `random_over` (`alvo_log=True`) | **149.804,25** | 20.774,27 | 805.462,48 | 0,2424 | **0,8279** |

- **Total de experimentos únicos avaliados:** **202** (superando o mínimo exigido de 150).
- **Tabelas e gráficos completos:** consolidados em `resultados/analise_f5/` (`todas_configuracoes.csv`, `ranking_experimentos.csv`, `impacto_tecnicas.csv`, `custo_computacional.csv`, `wilcoxon.csv`, `comparativo_b0_vs_campeao.png`, `previsto_observado_campeao_g3.png` e `residuos_campeao_g3.png`).

---

<!--Capsule render cima área do guia de instalação-->
<p align="center">
  <img src="https://capsule-render.vercel.app/api?type=waving&height=130&color=0:FF8C00,100:FF6B35&v=99&version=3&cache=1" width="100%" />
</p>

<a id="guia-de-reprodução"></a>
<h2 style="border-bottom: none !important; padding-bottom: 0 !important;"> Guia de Reprodução</h2>

> **Ambiente de Execução:** Python **3.10 a 3.12** (validado em Python 3.12), com `random_state=42` fixo em todas as operações estocásticas e na validação cruzada 10-fold.

### Pré-requisitos do Sistema
- **Python 3.10+** (recomendado 3.11 ou 3.12)
- **Git** (para clonagem do repositório)
- **pip** (gerenciador de pacotes Python)

### Instalação Passo a Passo

#### Passo 1: Clone o Repositório
```bash
git clone [https://github.com/CaioC11/projeto-itbi-cin0208.git](https://github.com/CaioC11/projeto-itbi-cin0208.git)
cd projeto-itbi-cin0208
```

#### Passo 2: Crie um Ambiente Virtual (Recomendado)
```bash
# Em Linux/macOS
python3 -m venv .venv
source .venv/bin/activate

# Em Windows (PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

#### Passo 3: Instale as Dependências
```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

**Validação:** Após a instalação, teste se tudo foi importado corretamente:
```bash
python -c "import pandas, numpy, sklearn, scipy, smogn, matplotlib; print('✓ Dependências instaladas com sucesso!')"
```

---

### Carregamento de Dados

O projeto utiliza um módulo centralizado para leitura padronizada dos dados — **sempre use `carregar_dados()`**:

```python
from src.carregar_dados import carregar_dados

# Carrega o CSV tratando separador (;) e decimais (vírgula/ponto)
df = carregar_dados()
print(df.shape)  # (16318, 22)
```

**Nunca use `pd.read_csv()` diretamente** — o CSV possui separador `;` e mistura vírgula/ponto decimal.

---

### Ordem de Execução das Análises e Experimentos

1. **Validar os notebooks de EDA (opcional):**
   ```bash
   python scripts/validar_notebooks.py
   ```
   *(Salva cópias executadas em `resultados/notebooks/` sem alterar os notebooks originais.)*

2. **Reexecutar a consolidação estatística, ranking, custo computacional e teste de Wilcoxon (a partir dos resultados já salvos em `resultados/`):**
   ```bash
   python src/analise_f5.py
   ```

3. **Gerar os gráficos de previsto vs. observado, resíduos e comparativo por quartil do modelo campeão:**
   ```bash
   python src/graficos_campeao.py
   ```

4. **Exportar o dataset ilustrativo com a configuração campeã aplicada (`data/processed/itbi_melhor_config.csv`):**
   ```bash
   python src/exportar_melhor_dataset.py
   ```
   > **Nota metodológica:** O arquivo `data/processed/itbi_melhor_config.csv` tem finalidade exclusivamente descritiva e ilustrativa (comparação antes/depois das transformações). Todas as métricas de desempenho do projeto foram calculadas ajustando o pré-processamento e a reamostragem estritamente dentro de cada fold de treino.

5. **Reexecutar a grade combinada de 144 experimentos do zero (opcional — tempo estimado: ~15 a 25 minutos):**
   ```bash
   python src/grade_f5.py --executar --confirmar-g1 --parte 1/4
   python src/grade_f5.py --executar --confirmar-g1 --parte 2/4
   python src/grade_f5.py --executar --confirmar-g1 --parte 3/4
   python src/grade_f5.py --executar --confirmar-g1 --parte 4/4
   ```

---

<p align="center">
  <img src="https://capsule-render.vercel.app/api?type=waving&height=130&color=0:FF8C00,100:FF6B35&v=99&version=3&cache=1" width="100%" />
</p>

<a id="arquitetura-do-projeto"></a>
<h2 style="border-bottom: none !important; padding-bottom: 0 !important;"> Arquitetura do Projeto</h2>

```text
projeto-itbi-cin0208/
├── data/
│   ├── raw/
│   │   └── raw_csv_itbi.csv                  #Base original do ITBI Recife 2025 (16.318 x 22)
│   └── processed/
│       └── itbi_melhor_config.csv            #Dataset transformado com a configuração campeã (ilustrativo)
├── notebooks/
│   ├── 01a_eda_alvo.ipynb                    #EDA da variável alvo e transformação log1p
│   ├── 01b_eda_numericas.ipynb               #EDA das variáveis numéricas, correlações e distâncias
│   ├── 01c_eda_categoricas.ipynb             #EDA das variáveis categóricas e heterogeneidade espacial
│   └── experimentos_encoding_preprocessamento.ipynb
├── src/
│   ├── carregar_dados.py                     #Leitura padronizada do CSV (separador ';' e decimais)
│   ├── limpeza.py                            #Limpeza determinística (duplicatas e registros inválidos)
│   ├── baseline.py                           #Definição de colunas, pipeline B0 e kNN padrão
│   ├── encoding.py / encoding_f2.py          #Codificação (One-Hot, Ordinal, Frequency, Target)
│   ├── escala_pca_selecao.py                 #Escalonamento, seleção, PCA e ponderação (Spearman/MI)
│   ├── outliers.py                           #Filtros de outliers aplicados exclusivamente no treino
│   ├── reamostragem.py / relevancia.py       #Reamostragem para regressão desbalanceada (cauda direita)
│   ├── executor.py                           #Motor de validação cruzada 10-fold sem data leakage
│   ├── grade_f5.py                           #Grade combinada de 144 configurações
│   ├── rodar_f1_f2.py / rodar_f1_3.py / rodar_f4.py / rodar_f4_5.py
│   ├── analise_f5.py                         #Consolidação das 202 configurações, ranking, custo e Wilcoxon
│   ├── graficos_campeao.py                   #Gráficos finais do modelo campeão
│   └── exportar_melhor_dataset.py            #Exportação do dataset ilustrativo com a configuração campeã
├── resultados/
│   ├── experimentos*.csv                     #Saídas brutas das etapas experimentais
│   └── analise_f5/                           #Tabelas consolidadas e gráficos finais do relatório
├── Docs/                                     #Decisões metodológicas, plano de experimentos e gates
├── scripts/
│   └── validar_notebooks.py
├── requirements.txt
├── .gitignore
└── README.md
```

**Convenções do Projeto:**
- Seed fixa: `random_state=42` em **todas** as operações estocásticas e na validação cruzada
- Prevenção rigorosa de *data leakage*: todos os transformadores e reamostradores são ajustados exclusivamente no fold de treino
- Hiperparâmetros do `KNeighborsRegressor` mantidos estritamente na configuração padrão em todos os experimentos

---

<p align="center">
  <img src="https://capsule-render.vercel.app/api?type=waving&height=130&color=0:FF8C00,100:FF6B35&v=99&version=3&cache=1" width="100%" />
</p>

<a id="dataset-e-contexto"></a>
<h2 style="border-bottom: none !important; padding-bottom: 0 !important;"> Dataset</h2>

- **Fonte:** ITBI (Imposto sobre Transmissão de Bens Imóveis) — Recife, 2025
- **Instâncias:** ~16.300 transações imobiliárias
- **Atributos:** 22 variáveis (numéricas e categóricas)
- **Target:** `valor_avaliacao` (valor predito em R$)

### Variáveis-Chave Identificadas
| Variável | Tipo | Relevância | Observação |
|---|---|---|---|
| `area_construida` | Numérica | **Crítica** | Pearson 0,92 com o valor; principal preditor |
| `latitude` / `longitude` | Numérica | **Alta** | Localização regional; kNN decide por proximidade |
| `sfh` | Numérica | **Baixa** | Correlação −0,03 com preço; ~95,5% da distância euclidiana sem normalização |
| `bairro` | Categórica | **Alta** | São José e Santo Antônio: **R$ 7,5 mil vs R$ 1,5 mil por m²** |
| `area_terreno` | Numérica | **Candidata** | Spearman −0,85 com `fracao_ideal`; avaliada nos experimentos de seleção/ponderação |

---

<p align="center">
  <img src="https://capsule-render.vercel.app/api?type=waving&height=130&color=0:FF8C00,100:FF6B35&v=99&version=3&cache=1" width="100%" />
</p>

<a id="tecnologias-utilizadas"></a>

<h1 align="center" style="border-bottom: none !important; padding-bottom: 0 !important;">Stack Tools</h1>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=fff&style=for-the-badge" alt="Python Badge" />&nbsp;&nbsp;&nbsp;&nbsp;
  <img src="https://img.shields.io/badge/Pandas-150458?logo=pandas&logoColor=fff&style=for-the-badge" alt="Pandas Badge" />&nbsp;&nbsp;&nbsp;&nbsp;
  <img src="https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=fff&style=for-the-badge" alt="NumPy Badge" />&nbsp;&nbsp;&nbsp;&nbsp;
  <img src="https://img.shields.io/badge/Scikit--Learn-F7931E?logo=scikit-learn&logoColor=fff&style=for-the-badge" alt="Scikit-learn Badge" />&nbsp;&nbsp;&nbsp;&nbsp;
  <img src="https://img.shields.io/badge/SciPy-8CAAE6?logo=scipy&logoColor=fff&style=for-the-badge" alt="SciPy Badge" />&nbsp;&nbsp;&nbsp;&nbsp;
  <img src="https://img.shields.io/badge/Matplotlib-11557C?logo=python&logoColor=fff&style=for-the-badge" alt="Matplotlib Badge" />&nbsp;&nbsp;&nbsp;&nbsp;
  <img src="https://img.shields.io/badge/Jupyter-F37726?logo=jupyter&logoColor=fff&style=for-the-badge" alt="Jupyter Badge" />&nbsp;&nbsp;&nbsp;&nbsp;
  <img src="https://img.shields.io/badge/Git-F03C2E?logo=git&logoColor=fff&style=for-the-badge" alt="Git Badge" />
</p>

<br>

### Dependências Principais

Veja `requirements.txt` para a lista completa. Principais pacotes:

- **pandas** (2.2.2): Manipulação e análise de dados
- **numpy** (1.26.4): Computação numérica
- **scikit-learn** (1.5.1): kNN, pipelines de pré-processamento e validação cruzada
- **scipy** (1.17.1): Correlação de Spearman e teste estatístico pareado de Wilcoxon
- **smogn** (0.1.2): Reamostragem para regressão desbalanceada
- **matplotlib** (3.9.0) & **seaborn** (0.13.2): Visualizações estáticas e estatísticas
- **jupyter** (1.0.0): Ambiente interativo para EDA e validação de notebooks

<p align="center">
  <img src="https://capsule-render.vercel.app/api?type=waving&height=130&color=0:FF8C00,100:FF6B35&v=99&version=3&cache=1" width="100%" />
</p>

<a id="equipe-desenvolvimento"></a>
<h2 align="center" style="border-bottom: none !important; padding-bottom: 0 !important;">👥 Equipe de Desenvolvimento</h2>

<div align="center">
  <table border="0" cellpadding="0" cellspacing="0" style="border-collapse: collapse; border: none;">
    <tr>
      <td valign="middle" align="center" style="border: none; padding: 0 10px;">
        <a href="https://github.com/Eugeni1">
          <img src="https://images.weserv.nl/?url=github.com/Eugeni1.png&w=60&h=60&mask=circle" alt="Eugeni1"><br><strong>Eugeni1</strong>
        </a>
      </td>
      <td valign="middle" align="center" style="border: none; padding: 0 10px;">
        <a href="https://github.com/CaioC11">
          <img src="https://images.weserv.nl/?url=github.com/CaioC11.png&w=60&h=60&mask=circle" alt="CaioC11"><br><strong>CaioC11</strong>
        </a>
      </td>
      <td valign="middle" align="center" style="border: none; padding: 0 10px;">
        <a href="https://github.com/GabRamosBr">
          <img src="https://images.weserv.nl/?url=github.com/GabRamosBr.png&w=60&h=60&mask=circle" alt="GabRamosBr"><br><strong>GabRamosBr</strong>
        </a>
      </td>
      <td valign="middle" align="center" style="border: none; padding: 0 10px;">
        <a href="https://github.com/NyckolasJGF">
          <img src="https://images.weserv.nl/?url=github.com/NyckolasJGF.png&w=60&h=60&mask=circle" alt="NyckolasJGF"><br><strong>NyckolasJGF</strong>
        </a>
      </td>
      <td valign="middle" align="center" style="border: none; padding: 0 10px;">
        <a href="https://github.com/FabinhoFarias">
          <img src="https://images.weserv.nl/?url=github.com/FabinhoFarias.png&w=60&h=60&mask=circle" alt="FabinhoFarias"><br><strong>FabinhoFarias</strong>
        </a>
      </td>
    </tr>
  </table>
</div>

<br>

<p align="center">
  <img src="https://capsule-render.vercel.app/api?type=waving&height=130&color=0:FF8C00,100:FF6B35&v=99&section=footer&width=100%" alt="Footer Animado" />
</p>