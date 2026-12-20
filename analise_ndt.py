import pandas as pd
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt
import seaborn as sns

# ==============================================================================
# 1. Carregamento e Pré-processamento dos Dados
# ==============================================================================
df = pd.read_csv('ndt_tests_corrigido.csv')

print("Tamanho original:", df.shape)
print(df.isnull().sum())

df['timestamp'] = pd.to_datetime(df['timestamp'])
df = df.sort_values('timestamp').reset_index(drop=True)

colunas = ['download_throughput_bps', 'rtt_download_sec', 'upload_throughput_bps', 'rtt_upload_sec', 'packet_loss_percent']
df = df[(df[colunas] >= 0).all(axis=1)].copy()

print("Tamanho depois de limpar:", df.shape)

df['dl_mbps'] = df['download_throughput_bps'] / 1e6
df['ul_mbps'] = df['upload_throughput_bps'] / 1e6
df['rtt_dl_ms'] = df['rtt_download_sec'] * 1000
df['rtt_ul_ms'] = df['rtt_upload_sec'] * 1000
df['loss_frac'] = df['packet_loss_percent'] / 100


# ==============================================================================
# 2. Análise Exploratória (EDA): Estatísticas Descritivas
# ==============================================================================
def resumo_estatistico(df, grupo, coluna):
    g = df.groupby(grupo)[coluna]
    tabela = pd.DataFrame({
        'n': g.count(),
        'media': g.mean(),
        'mediana': g.median(),
        'variancia': g.var(),
        'desvio_padrao': g.std(),
        'p90': g.quantile(0.90),
        'p95': g.quantile(0.95),
        'p99': g.quantile(0.99)
    })
    return tabela.round(2)

variaveis = ['dl_mbps', 'ul_mbps', 'rtt_dl_ms', 'rtt_ul_ms', 'packet_loss_percent']

print("\n=== ESTATISTICAS POR CLIENTE ===")
for var in variaveis:
    print(f"\nVariavel: {var}")
    print(resumo_estatistico(df, 'client', var))

print("\n=== ESTATISTICAS POR SERVIDOR ===")
for var in variaveis:
    print(f"\nVariavel: {var}")
    print(resumo_estatistico(df, 'server', var))


# ==============================================================================
# 3. Análise Exploratória (EDA): Gráficos Comparativos (client01 vs client10)
# ==============================================================================
c1 = df[df['client'] == 'client01']
c10 = df[df['client'] == 'client10']
dados_comp = df[df['client'].isin(['client01', 'client10'])]

fig, axes = plt.subplots(2, 3, figsize=(15, 8))

sns.histplot(c1['dl_mbps'], kde=True, color='blue', label='client01', stat='density', alpha=0.5, ax=axes[0, 0])
sns.histplot(c10['dl_mbps'], kde=True, color='red', label='client10', stat='density', alpha=0.5, ax=axes[0, 0])
axes[0, 0].set_title('Download Throughput (Mbps)')
axes[0, 0].legend()

sns.histplot(c1['rtt_dl_ms'], kde=True, color='blue', label='client01', stat='density', alpha=0.5, ax=axes[0, 1])
sns.histplot(c10['rtt_dl_ms'], kde=True, color='red', label='client10', stat='density', alpha=0.5, ax=axes[0, 1])
axes[0, 1].set_title('RTT Download (ms)')
axes[0, 1].legend()

sns.histplot(c1['packet_loss_percent'], color='blue', label='client01', stat='density', alpha=0.5, bins=20, ax=axes[0, 2])
sns.histplot(c10['packet_loss_percent'], color='red', label='client10', stat='density', alpha=0.5, bins=20, ax=axes[0, 2])
axes[0, 2].set_title('Perda de Pacotes (%)')
axes[0, 2].legend()

sns.boxplot(data=dados_comp, x='client', y='dl_mbps', ax=axes[1, 0])
axes[1, 0].set_title('Boxplot Download (Mbps)')

sns.boxplot(data=dados_comp, x='client', y='rtt_dl_ms', ax=axes[1, 1])
axes[1, 1].set_title('Boxplot RTT Download (ms)')

sns.scatterplot(data=dados_comp, x='rtt_dl_ms', y='dl_mbps', hue='client', alpha=0.5, ax=axes[1, 2])
axes[1, 2].set_title('RTT vs Download Throughput')

plt.tight_layout()
plt.savefig('fig1_eda.png', dpi=150)
plt.close()


# ==============================================================================
# 4. MLE e Gráficos Diagnósticos: Histograma + PDF e QQ-Plot
# ==============================================================================
n_t = 1000

for nome, dados in [('client01', c1), ('client10', c10)]:
    print(f"\n=== MLE: {nome} ===")
    for col in ['dl_mbps', 'ul_mbps']:
        k_mle, loc, scale_mle = stats.gamma.fit(dados[col], floc=0)
        beta_mle = 1 / scale_mle
        print(f"{col} (Gamma) -> k = {k_mle:.4f}, beta = {beta_mle:.6f}")
    for col in ['rtt_dl_ms', 'rtt_ul_ms']:
        mu_mle = dados[col].mean()
        var_mle = dados[col].var(ddof=0)
        print(f"{col} (Normal) -> mu = {mu_mle:.4f}, sigma2 = {var_mle:.4f}")
    x_perdas = np.round(dados['loss_frac'] * n_t)
    p_mle = x_perdas.sum() / (len(x_perdas) * n_t)
    print(f"loss (Binomial, n_t={n_t}) -> p = {p_mle:.6f}")

fig, axes = plt.subplots(2, 2, figsize=(12, 8))

y = c10['dl_mbps'].values
k_m, _, sc_m = stats.gamma.fit(y, floc=0)
x_grid = np.linspace(0.01, y.max(), 300)

axes[0, 0].hist(y, bins=25, density=True, alpha=0.5, color='red', label='Dados Reais')
axes[0, 0].plot(x_grid, stats.gamma.pdf(x_grid, a=k_m, scale=sc_m), 'k-', lw=2, label='Gamma MLE')
axes[0, 0].set_title('client10: Download Throughput (Gamma)')
axes[0, 0].set_xlabel('Mbps')
axes[0, 0].legend()

stats.probplot(y, dist=stats.gamma, sparams=(k_m, 0, sc_m), plot=axes[0, 1])
axes[0, 1].set_title('QQ-Plot: Download vs Gamma')

r = c10['rtt_dl_ms'].values
mu_m = r.mean()
std_m = r.std(ddof=0)
x_grid_r = np.linspace(0, r.max(), 300)

axes[1, 0].hist(r, bins=25, density=True, alpha=0.5, color='blue', label='Dados Reais')
axes[1, 0].plot(x_grid_r, stats.norm.pdf(x_grid_r, loc=mu_m, scale=std_m), 'k-', lw=2, label='Normal MLE')
axes[1, 0].set_title('client10: RTT Download (Normal)')
axes[1, 0].set_xlabel('ms')
axes[1, 0].legend()

stats.probplot(r, dist=stats.norm, sparams=(mu_m, std_m), plot=axes[1, 1])
axes[1, 1].set_title('QQ-Plot: RTT vs Normal')

plt.tight_layout()
plt.savefig('fig2_mle_diag.png', dpi=150)
plt.close()


# ==============================================================================
# 5. Inferência Bayesiana (Treino/Teste 70/30) e Comparação MLE vs. Bayes
# ==============================================================================
for nome, dados in [('client01', c1), ('client10', c10)]:
    corte = int(0.7 * len(dados))
    treino = dados.iloc[:corte]
    teste = dados.iloc[corte:]
    print(f"\n================ {nome} (treino={len(treino)}, teste={len(teste)}) ================")
    for col in ['dl_mbps', 'ul_mbps']:
        y_tr = treino[col].values
        y_te = teste[col].values
        k_tr, _, sc_tr = stats.gamma.fit(y_tr, floc=0)
        beta_mle = 1 / sc_tr
        a0, b0 = 0.01, 0.01
        an = a0 + len(y_tr) * k_tr
        bn = b0 + y_tr.sum()
        beta_bayes = an / bn
        pred_media = (k_tr * bn) / (an - 1)
        pred_var = (k_tr * (k_tr + an - 1) * (bn**2)) / (((an - 1)**2) * (an - 2))
        print(f"{col} (Gama-Gama): MLE beta = {beta_mle:.6f} | Bayes beta = {beta_bayes:.6f} | Pred = {pred_media:.2f} (Teste = {y_te.mean():.2f})")
    for col in ['rtt_dl_ms', 'rtt_ul_ms']:
        r_tr = treino[col].values
        r_te = teste[col].values
        mu_mle = r_tr.mean()
        sig2_mle = r_tr.var(ddof=0)
        mu0, tau0_sq = 50.0, 100.0**2
        tau_n_sq = 1 / (1 / tau0_sq + len(r_tr) / sig2_mle)
        mu_n = tau_n_sq * (mu0 / tau0_sq + len(r_tr) * mu_mle / sig2_mle)
        pred_var = sig2_mle + tau_n_sq
        print(f"{col} (Normal-Normal): MLE mu = {mu_mle:.3f} | Bayes mu = {mu_n:.3f} | Pred = {mu_n:.2f} (Teste = {r_te.mean():.2f})")
    x_tr = np.round(treino['loss_frac'].values * n_t)
    x_te = np.round(teste['loss_frac'].values * n_t)
    p_mle = x_tr.sum() / (len(x_tr) * n_t)
    a0, b0 = 1.0, 1.0
    an = a0 + x_tr.sum()
    bn = b0 + (len(x_tr) * n_t - x_tr.sum())
    p_bayes = an / (an + bn)
    pred_x_media = n_t * p_bayes
    print(f"loss (Beta-Binomial): MLE p = {p_mle:.6f} | Bayes p = {p_bayes:.6f} | Pred X = {pred_x_media:.2f} (Teste X = {x_te.mean():.2f})")


# ==============================================================================
# 6. Parte 2: Testes de Razão de Verossimilhança (LRT) - client01 vs client10
# ==============================================================================
alpha = 0.05
chi2_critico = stats.chi2.ppf(1 - alpha, df=1)

yA = c1['dl_mbps'].values
yB = c10['dl_mbps'].values
y_total = np.concatenate([yA, yB])
nA, nB = len(yA), len(yB)
mediaA, mediaB, media_total = yA.mean(), yB.mean(), y_total.mean()
k_total, _, _ = stats.gamma.fit(y_total, floc=0)

W_gamma = 2 * k_total * (nA * np.log(media_total / mediaA) + nB * np.log(media_total / mediaB))
p_valor_gamma = 1 - stats.chi2.cdf(W_gamma, df=1)

print("\n=== LRT GAMA-GAMA (Download Throughput) ===")
print(f"W_obs = {W_gamma:.4f} | Critico (alpha=0.05) = {chi2_critico:.4f} | p-valor = {p_valor_gamma:.2e}")
print("Decisao:", "Rejeita H0" if W_gamma > chi2_critico else "Nao rejeita H0")

rA = c1['rtt_dl_ms'].values
rB = c10['rtt_dl_ms'].values
r_total = np.concatenate([rA, rB])
rmediaA, rmediaB = rA.mean(), rB.mean()
sigma2_total = r_total.var(ddof=0)

W_normal = (1 / sigma2_total) * ((nA * nB) / (nA + nB)) * ((rmediaA - rmediaB)**2)
p_valor_normal = 1 - stats.chi2.cdf(W_normal, df=1)

print("\n=== LRT NORMAL-NORMAL (RTT Download) ===")
print(f"W_obs = {W_normal:.4f} | Critico (alpha=0.05) = {chi2_critico:.4f} | p-valor = {p_valor_normal:.2e}")
print("Decisao:", "Rejeita H0" if W_normal > chi2_critico else "Nao rejeita H0")
