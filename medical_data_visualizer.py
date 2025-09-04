import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np


# 1 carrega o arquivo com os dados
df = pd.read_csv('medical_examination.csv')


# 2 função que vê se a pessoa tá acima do peso
def isOverweight(row):
    imc = row['weight'] / (row['height']/100)**2  # peso dividido pela altura ao quadrado
    if imc > 25:  # maior que 25 = acima do peso
        return 1
    else:
        return 0


# aplica a função em cada linha pra criar a coluna overweight
df['overweight'] = df.apply(isOverweight, axis=1)


# 3 muda os valores: 1 vira 0 (bom) e qualquer coisa maior que 1 vira 1 (ruim)
df['cholesterol'] = df['cholesterol'].apply(lambda x: 0 if x == 1 else 1)
df['gluc'] = df['gluc'].apply(lambda x: 0 if x == 1 else 1)


# 4 função que faz o gráfico
def draw_cat_plot():
    # 5 transforma as colunas em linhas
    df_cat = pd.melt(df, 
                     id_vars=['cardio'], 
                     value_vars=['cholesterol', 'gluc', 'smoke', 'alco', 'active', 'overweight'])
    
    # 6 conta quantas vezes cada coisa aparece
    df_cat = df_cat.groupby(['cardio', 'variable', 'value']).size().reset_index(name='total')
    
    # 7 faz o gráfico dividido em 2 (com cardio e sem cardio)
    fig = sns.catplot(x='variable', y='total', hue='value', col='cardio', data=df_cat, kind='bar').fig
    
    # 8
    
    # 9 salva e retorna
    fig.savefig('catplot.png')
    return fig


# 10 função que faz o mapa de calor
def draw_heat_map():
    # 11 remove dados errados (pressão invertida, pessoas muito altas/baixas/gordas/magras)
    df_heat = df[
        (df['ap_lo'] <= df['ap_hi']) &  # pressão baixa tem que ser menor que a alta
        (df['height'] >= df['height'].quantile(0.025)) &  # não muito baixo
        (df['height'] <= df['height'].quantile(0.975)) &  # não muito alto
        (df['weight'] >= df['weight'].quantile(0.025)) &  # não muito magro
        (df['weight'] <= df['weight'].quantile(0.975))    # não muito gordo
    ]
    
    # 12 calcula correlação entre tudo
    corr = df_heat.corr()
    
    # 13 esconde metade do gráfico pra não repetir
    mask = np.triu(np.ones_like(corr, dtype=bool))
    
    # 14 configura o tamanho
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # 15 desenha o mapa de calor
    sns.heatmap(corr, annot=True, fmt=".1f", mask=mask, square=True, linewidths=.5, cbar_kws={"shrink": .8}, ax=ax)
    
    # 16 salva e retorna
    fig.savefig('heatmap.png')
    return fig
