# Projeto COS868 — Estatística e Inferência em Dados de Rede (M-Lab NDT)

Repositório com o código e os dados do projeto da disciplina **COS868 (Probabilidade e Estatística para Aprendizado de Máquina)** do PESC/UFRJ (2026.2), ministrada pela Prof.ª Rosa Maria Meri Leão.

**Aluno:** Bruno Moreira Reis

---

## Qual é a ideia do projeto?
A proposta aqui foi pegar um conjunto de medições de desempenho de internet da plataforma **M-Lab NDT** (*Network Diagnostic Tool*) — contendo dados de 13 clientes e 7 servidores coletados ao longo de agosto de 2025 — e aplicar na prática a teoria vista em sala. O trabalho foi dividido em quatro etapas:

1. **Limpeza e Análise Exploratória (EDA):** primeiro fiz uma checagem geral da base e removi 7 linhas com valores negativos (`-1.0` e `-0.001`), que eram erros de medição e quebrariam modelos que exigem valores maiores que zero, ficando com **7.080 testes válidos**. Converti as unidades para Mbps e ms para facilitar a leitura, calculei estatísticas descritivas (média, mediana, variância, desvio padrão) e analisei os quantis de cauda (**P90, P95 e P99**), que em redes ajudam a observar picos de latência (*tail latency*) e capacidade máxima. A partir daí, escolhi dois clientes com perfis diferentes (`client01` vs. `client10`) para aprofundar os gráficos e a modelagem.
2. **Estimação por Máxima Verossimilhança (MLE):** ajustei modelos paramétricos para cada tipo de métrica: distribuição **Gama** para *throughput* (download e upload), **Normal** para RTT e **Binomial** (fixando $n_t = 1000$ pacotes por teste) para a fração de perda de pacotes. Para verificar o ajuste dos modelos aos dados, gerei histogramas com as curvas ajustadas e QQ-Plots.
3. **Inferência Bayesiana:** ordenei os dados por data/hora e fiz um corte cronológico de **70% para treino e 30% para teste** (para prever o futuro a partir do passado, sem vazamento de dados). Usei famílias conjugadas (**Gama-Gama**, **Normal-Normal** e **Beta-Binomial**) com priors fracamente informativas, calculei as distribuições a posteriori e as preditivas posteriores (média e variância), comparando as estimativas pontuais de Bayes com o MLE e avaliando os resultados no conjunto de teste.
4. **Testes de Hipótese (LRT):** na segunda parte do trabalho, apliquei dois Testes de Razão de Verossimilhança (*Likelihood Ratio Test*) — um para o modelo Gama-Gama (*throughput* de download) e outro para o Normal-Normal (RTT de download) — para testar se a diferença de desempenho entre o `client01` e o `client10` é estatisticamente significativa.

---

## O que deu pra notar nos dados
- **Dois perfis nos servidores:** a EDA mostrou que os clientes testam tanto contra servidores locais/próximos (~11–15 ms de RTT e alta vazão) quanto contra servidores distantes (~120–230 ms e vazão menor). Essa mistura deixa as distribuições bimodais, e por isso modelos unimodais simples (uma única Gama ou Normal) mostram degraus nos QQ-Plots.
- **MLE vs. Bayes:** como o volume de dados no treino é alto ($n \ge 333$ observações por cliente) e as priors escolhidas são abertas, a verossimilhança pesa mais na atualização. Na prática, as médias a posteriori ficaram próximas das estimativas MLE.
- **Superdispersão na perda de pacotes:** enquanto as médias preditivas acompanharam o conjunto de teste, a variância da perda de pacotes no teste foi maior do que a prevista pelo modelo Beta-Binomial. Isso acontece porque, em redes, perdas costumam ocorrer em rajadas (*bursts*) de congestionamento, violando a suposição de independência entre pacotes perdidos.
- **Resultado dos testes LRT ($\alpha = 0{,}05$, valor crítico $\chi^2_{1;0{,}95} = 3{,}8415$):** rejeitamos $H_0$ tanto para *throughput* ($W_{obs} = 346{,}04$) quanto para RTT ($W_{obs} = 63{,}14$), indicando diferença estatística entre `client01` e `client10`.

---

## Arquivos do repositório
- `analise_ndt.py` — script Python organizado por seções, com limpeza, EDA, MLE, Inferência Bayesiana, testes LRT e salvamento dos gráficos.
- `ndt_tests_corrigido.csv` — conjunto de dados utilizado nas análises.

---

## Como rodar
É preciso ter Python 3 instalado com as bibliotecas `pandas`, `numpy`, `scipy`, `matplotlib` e `seaborn`:

~~~bash
pip install pandas numpy scipy matplotlib seaborn
python analise_ndt.py
~~~

Ao executar, o script imprime as tabelas, estimativas e resultados dos testes no terminal e salva os gráficos (`fig1_eda.png` e `fig2_mle_diag.png`) na mesma pasta.
