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

Oito algoritmos de regressão foram avaliados:

1. **XGBoost Regressor** ⭐ (Melhor desempenho)
2. Gradient Boosting Regression
3. LightGBM
4. Random Forest Regressor
5. Support Vector Regression (SVR)
6. Linear Regression
7. K-Neighbors Regressor (KNN)
8. MLP Regressor (Rede Neural)

---

## 📈 Resultados Principais

### Métricas de Desempenho (XGBoost - Melhor Modelo)

| Métrica | Valor |
|---------|-------|
| **R² (Coeficiente de Determinação)** | ~0.992 |
| **RMSE** | Baixo erro quadrático médio |
| **MAPE** | Erro percentual absoluto médio reduzido |
| **Validação** | 5-Fold Cross-Validation |

Os resultados demonstram que o **XGBoost** superou todos os demais algoritmos, alcançando excelente correlação entre peso predito e peso real.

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
  author={Santana, Diego and others},
  journal={Computers and Electronics in Agriculture},
  year={2021},
  publisher={Elsevier}
}
```

### Links Oficiais

- **ResearchGate**: [Publicação Completa](https://www.researchgate.net/publication/352541670_Weighing_live_sheep_using_computer_vision_techniques_and_regression_machine_learning)
- **PDF Download**: [Artigo Completo](https://www.researchgate.net/profile/Diego-Santana-4/publication/352541670_Weighing_live_sheep_using_computer_vision_techniques_and_regression_machine_learning/links/60d2a2f745851566d583a6ba/Weighing-live-sheep-using-computer-vision-techniques-and-regression-machine-learning.pdf)

---

## 🔬 Contribuições Científicas

1. **Pipeline completo** de visão computacional para pecuária de precisão
2. **Comparação abrangente** de 8 algoritmos de regressão
3. **Dataset público** de imagens e características de ovelhas
4. **Método não invasivo** com alta precisão (R² > 0.99)
5. **Aplicabilidade prática** para fazendas inteligentes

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

- **Diego Sant'Ana** e colaboradores
- Publicado em revista científica especializada

---

## 🙏 Agradecimentos

Aos pesquisadores e instituições envolvidas no desenvolvimento deste trabalho científico.

---

<div align="center">

**Se este projeto foi útil para sua pesquisa, considere citar o artigo original!**

[📄 Ler Artigo](https://www.researchgate.net/publication/352541670_Weighing_live_sheep_using_computer_vision_techniques_and_regression_machine_learning) • [📥 Download PDF](https://www.researchgate.net/profile/Diego-Santana-4/publication/352541670_Weighing_live_sheep_using_computer_vision_techniques_and_regression_machine_learning/links/60d2a2f745851566d583a6ba/Weighing-live-sheep-using-computer-vision-techniques-and-regression-machine-learning.pdf)

</div>
