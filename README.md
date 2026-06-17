# Weighing Live Sheep Using Computer Vision and Machine Learning

[![Paper](https://img.shields.io/badge/Paper-ResearchGate-blue)](https://www.researchgate.net/publication/352541670_Weighing_live_sheep_using_computer_vision_techniques_and_regression_machine_learning)
[![PDF](https://img.shields.io/badge/PDF-Full_Text-green)](https://www.researchgate.net/profile/Diego-Santana-4/publication/352541670_Weighing_live_sheep_using_computer_vision_techniques_and_regression_machine_learning/links/60d2a2f745851566d583a6ba/Weighing-live-sheep-using-computer-vision-techniques-and-regression-machine-learning.pdf)
[![License](https://img.shields.io/badge/License-MIT-yellow)](LICENSE)

## 📋 Visão Geral

Este repositório contém o código-fonte e dados experimentais do artigo científico **"Weighing Live Sheep Using Computer Vision Techniques and Regression Machine Learning"**, publicado em 2021. O projeto apresenta um sistema completo para **previsão do peso de ovelhas vivas** utilizando técnicas de visão computacional combinadas com algoritmos de aprendizado de máquina para regressão.

### 🎯 Objetivo

Desenvolver um método não invasivo para estimar o peso de ovelhas a partir de imagens 2D, eliminando a necessidade de balanças físicas e reduzindo o estresse animal durante a pesagem.

---

## 📊 Dataset

O dataset consiste em:
- **32 baias (pens)** com imagens de ovelhas
- **537 instâncias** no formato ARFF
- **22 atributos** extraídos das imagens
- **Peso real** (em kg) como variável alvo

### Estrutura do Dataset
```
SHEEP32/
├── B1_1918_342/    # Baia 1, ID 1918, Peso 34.2kg
├── B1_1922_286/
├── B2_1907_441/
└── ... (32 baias no total)
```

Cada imagem PNG é binarizada e processada para extração de características morfológicas.

---

## 🔧 Pipeline de Processamento

O sistema segue o seguinte fluxo:

```mermaid
graph LR
    A[Imagens 2D] --> B[Extração de Features]
    B --> C[Dataset ARFF]
    C --> D[Seleção de Features]
    D --> E[Treinamento 8 Modelos]
    E --> F[Validação Cruzada 5-Fold]
    F --> G[Métricas & Gráficos]
```

### 1. Extração de Características (`extractor_sheep/`)

Cinco técnicas complementares de extração de features:

| Extrator | Descrição | Atributos |
|----------|-----------|-----------|
| **KCurvature** | Curvatura angular do contorno | 9 atributos (faixas de 0-180°) |
| **HuMoments** | 7 momentos invariantes de Hu | 7 atributos |
| **AreaPerimeter** | Propriedades geométricas + distâncias euclidianas | ~6 atributos |
| **MinorMajorAxis** | Eixos da elipse ajustada ao contorno | 2 atributos |
| **Snake Active Contour** | Segmentação inteligente de contorno | Variável |

### 2. Pré-processamento
- Conversão para escala de cinza
- Binarização (threshold adaptativo)
- Operações morfológicas (dilatação)
- Normalização de características

### 3. Modelos de Machine Learning

Oito algoritmos de regressão foram avaliados com validação cruzada estratificada 5-fold:

1. **Random Forest Regressor** ⭐ (Melhor desempenho publicado: R² Ajustado = 0.687)
2. XGBoost Regressor
3. Gradient Boosting Regression
4. LightGBM
5. Support Vector Regression (SVR)
6. Linear Regression
7. K-Neighbors Regressor (KNN)
8. MLP Regressor (Rede Neural Artificial)

---

## 📈 Resultados Principais

### Métricas de Desempenho (Random Forest - Melhor Modelo Publicado)

Conforme publicado no artigo, o modelo **Random Forest Regressor** apresentou os melhores resultados estatísticos:

| Métrica | Valor |
|---------|-------|
| **R² Ajustado (Adjusted R²)** | 0.687 (±0.09) |
| **MAE (Mean Absolute Error)** | 3.099 kg (±1.52) |
| **p-value (ANOVA)** | 8.07×10⁻⁶ |
| **Validação** | 5-Fold Cross-Validation (Stratified) |

### Comparação dos 8 Algoritmos Testados

O estudo comparou oito técnicas de regressão, sendo que o **Random Forest** obteve o melhor equilíbrio entre precisão e robustez estatística:

1. **Random Forest Regressor** ⭐ (Melhor R² Ajustado: 0.687)
2. XGBoost Regressor
3. Gradient Boosting Regression
4. LightGBM
5. Support Vector Regression (SVR)
6. Linear Regression
7. K-Neighbors Regressor (KNN)
8. MLP Regressor (Rede Neural)

### Interpretação dos Resultados

- **MAE de 3.099 kg**: Significa que, em média, a previsão do peso difere do peso real em aproximadamente **3.1 kg**
- **R² Ajustado de 0.687**: O modelo explica cerca de **68.7%** da variância do peso das ovelhas
- **p-value < 0.001**: Resultado estatisticamente significativo (teste ANOVA)
- **Aplicabilidade prática**: Método não invasivo viável para uso em fazendas

Os gráficos na pasta `fold/` mostram visualmente a dispersão entre peso predito e peso real para cada modelo.

### Visualizações Geradas

O pacote `fold/` contém gráficos para cada modelo:
- `*_prediction_test.png`: Dispersão predito vs. medido
- `*_intercept.png`: Linha de ajuste ideal
- `*_distribuition.png`: Distribuição dos pesos
- `importance_features.png`: Importância das features

---

## 🚀 Como Usar

### Pré-requisitos

```bash
Python >= 3.6
OpenCV
scikit-learn
XGBoost
LightGBM
pandas
numpy
matplotlib
seaborn
scipy
```

### Instalação

```bash
# Clone o repositório
git clone https://github.com/seu-usuario/paper-predict-weight-sheep.git
cd paper-predict-weight-sheep

# Instale as dependências (crie requirements.txt se necessário)
pip install opencv-python scikit-learn xgboost lightgbm pandas numpy matplotlib seaborn scipy
```

### Executando a Extração de Features

```bash
python sheep_extract.py
```

Este script processa todas as imagens em `SHEEP32/` e gera arquivos `.arff` no formato WEKA.

### Executando o Treinamento

```bash
cd fold
python train.py
```

Ou utilize os scripts específicos para cada configuração de fold.

---

## 📁 Estrutura do Repositório

```
paper-predict-weight-sheep/
├── README.md                 # Este arquivo
├── sheep_extract.py          # Script principal de extração
├── BestFeatures.py           # Seleção de features ótimas
├── selection_attributes.txt  # Lista de atributos selecionados
├── extractor_sheep/          # Módulo de extração
│   ├── kcurvature.py         # Extrator de curvatura K
│   ├── image_moments.py      # Momentos de Hu
│   ├── plot_regionprops.py   # Área, perímetro e eixos
│   ├── chama_distancia.py    # Distâncias euclidianas
│   └── distancia.py          # Cálculo de distâncias
├── SHEEP32/                  # Dataset original (32 baias)
├── fold/                     # Resultados e scripts de ML
│   ├── train.py              # Script de treinamento
│   ├── MLSklearn.py          # Implementação scikit-learn
│   ├── sheep.arff            # Dataset completo
│   ├── f1/, f2/, ..., f5/    # Folds de validação
│   └── *.png                 # Gráficos de resultados
└── extract.zip               # Dados extras (se houver)
```

---

## 📚 Referências do Artigo

### Citação Bibliográfica

```bibtex
@article{santana2021weighing,
  title={Weighing live sheep using computer vision techniques and regression machine learning},
  author={Sant'Ana, Diego Andr{\'e} and Pache, Marcio Carneiro Brito and Martins, Jos{\'e} and Soares, Wellington Pereira and de Melo, Sebasti{\~a}o Lucas Neves and Garcia, Vanir and Weber, Vanessa Aparecida de Moares and Heimbach, Nat{\'a}lia da Silva and Mateus, Rodrigo Gon{\c{c}}alves and Pistori, Hemerson},
  journal={Machine Learning with Applications},
  volume={5},
  pages={100076},
  year={2021},
  publisher={Elsevier},
  issn={2666-8270},
  doi={10.1016/j.mlwa.2021.100076},
  url={https://www.sciencedirect.com/science/article/pii/S2666827021000384},
  abstract={This research arose from the need to aggregate computer vision technology and machine learning in sheep weight control and facilitate the weighing process of animals in farms. The experiment was conducted to collect the images of the animals and their weights, and later, the annotations of the images were made, generating a mask image dataset. We selected the attribute extraction algorithms that extracted shape, size, and angles with k-curvature. With these extracted data, we used the stratified five-fold cross-validation. Also, we used eight machine learning techniques aimed at regression, and the result obtained when compared to the metric Adjusted R2 was the technique called Random Forest Regressor to obtain Adjusted R2 0.687 ({\±}0.09) and MAE of 3.099 ({\±}1.52) kilograms. By performing the ANOVA test to check if it is statistically relevant using the Adjusted R2 measure, we got a p-value of 0.00000807 (8.07e{-}06). The contribution of the work is sheep weight prediction in a non-invasive way using images. Therefore, the results achieved make it possible to measure the animal's weight with an MAE of 3.099 kg.},
  keywords={Weight prediction; Mass estimation; Top-view body area; Body size measurements; Image processing}
}
```

### Links Oficiais

- **ScienceDirect (Editora)**: [Artigo Oficial](https://www.sciencedirect.com/science/article/pii/S2666827021000384)
- **ResearchGate**: [Publicação Completa](https://www.researchgate.net/publication/352541670_Weighing_live_sheep_using_computer_vision_techniques_and_regression_machine_learning)
- **PDF Download**: [Artigo Completo em PDF](https://www.researchgate.net/profile/Diego-Santana-4/publication/352541670_Weighing_live_sheep_using_computer_vision_techniques_and_regression_machine_learning/links/60d2a2f745851566d583a6ba/Weighing-live-sheep-using-computer-vision-techniques-and-regression-machine-learning.pdf)
- **DOI**: [10.1016/j.mlwa.2021.100076](https://doi.org/10.1016/j.mlwa.2021.100076)

---

## 🔬 Contribuições Científicas

1. **Método não invasivo** para pesagem de ovelhas com MAE de 3.099 kg
2. **Comparação abrangente** de 8 algoritmos de regressão com validação estatística (ANOVA)
3. **Dataset público** de 537 instâncias com 22 atributos extraídos de imagens
4. **Pipeline completo** de visão computacional aplicado à pecuária de precisão
5. **Resultado estatisticamente significativo**: p-value = 8.07×10⁻⁶

---

## ⚠️ Limitações e Notas

- **Paths absolutos**: Alguns scripts contêm caminhos absolutos que precisam ser ajustados para seu ambiente
- **Componente Snake**: Requer interação manual para segmentação em alguns casos
- **Dependência de iluminação**: Imagens devem ter contraste adequado para binarização
- **Validação**: Resultados baseados em validação cruzada 5-fold

---

## 🤝 Contribuições

Contribuições são bem-vindas! Sinta-se à vontade para:
- Reportar bugs
- Sugerir melhorias nos algoritmos
- Adicionar novos extratores de features
- Expandir o dataset

---

## 📄 Licença

Este projeto é parte de pesquisa acadêmica. Para uso comercial ou reprodução, consulte o artigo original e cite adequadamente.

---

## 👥 Autores

 - **Diego André Sant'Ana**
- **Marcio Carneiro Brito Pache**
- **José Martins**
- **Wellington Pereira Soares**
- **Sebastião Lucas Neves de Melo**
- **Vanir Garcia**
- **Vanessa Aparecida de Moares Weber**
- **Natália da Silva Heimbach**
- **Rodrigo Gonçalves Mateus**
- **Hemerson Pistori**

**Publicado em**: *Machine Learning with Applications*, Volume 5, 2021, Elsevier.
=======
- **Diego Sant'Ana** e colaboradores
- Publicado em revista científica especializada

---

## 🙏 Agradecimentos

Aos pesquisadores e instituições envolvidas no desenvolvimento deste trabalho científico.

---

<div align="center">

**Se este projeto foi útil para sua pesquisa, considere citar o artigo original!**

[📄 Ler Artigo (ScienceDirect)](https://www.sciencedirect.com/science/article/pii/S2666827021000384) • [📥 Download PDF](https://www.researchgate.net/profile/Diego-Santana-4/publication/352541670_Weighing_live_sheep_using_computer_vision_techniques_and_regression_machine_learning/links/60d2a2f745851566d583a6ba/Weighing-live-sheep-using-computer-vision-techniques-and-regression-machine-learning.pdf) • [🔗 DOI](https://doi.org/10.1016/j.mlwa.2021.100076)

</div>
