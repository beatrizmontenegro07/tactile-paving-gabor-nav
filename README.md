# Detecção de Piso Tátil e Degraus

Sistema em Python que analisa a imagem do chão (foto ou vídeo do celular), separa piso tátil direcional, piso tátil de alerta e calçada comum usando filtros de Gabor e espectro de potência 2D, e avisa quando a trilha tátil é interrompida.

Projeto da disciplina Introdução ao Processamento Digital de Imagens (2026.2), professor Leonardo. Tema 5: auxílio à navegação para pessoas com baixa visão.

> **Situação:** estrutura inicial. As funções estão declaradas, mas ainda não implementadas.

## Como executar

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python -m src.realtime --video data/raw/videos/<arquivo>
```

`--video` aceita um arquivo ou a URL do stream do celular. Execute a partir da raiz do repositório.

## Testes

```bash
python -m unittest discover tests -v
```

Os testes ficam em `tests/` e usam o `unittest`, que já vem com o Python.

## Pipeline

Captura → pré-processamento → banco de Gabor → energia por bloco → classificação → morfologia → interrupções → saída em vídeo

O espectro de potência (figuras por classe) e os degraus (extra) são ramos de apoio.

## Equipe e responsabilidades

| Integrante | Responsabilidade | Arquivos |
|---|---|---|
| Georgiana | Dados, pré-processamento, pós-processamento e degraus | `dataset.py`, `preprocessing.py`, `postprocess.py`, `steps.py`, `data/` |
| Fellype | Filtros de Gabor e espectro de potência 2D | `gabor.py`, `spectrum.py` |
| Beatriz | Classificação, interrupções, tempo real e integração | `features.py`, `classify.py`, `track.py`, `realtime.py`, `evaluate.py`, `config.py` |

Para listar as tarefas de alguém: `grep -rn "TODO (Fellype" src notebooks data`

## Estrutura

```
├── data/
│   ├── raw/
│   │   ├── fotos/          direcional_*, alerta_*, comum_*
│   │   └── videos/
│   ├── labels/             blocos rotulados do conjunto de teste
│   └── README.md           onde e como cada arquivo foi capturado
├── src/
│   ├── config.py           λ, σ, tamanho do bloco, limiares
│   ├── dataset.py          extrai quadros e gera os rótulos
│   ├── preprocessing.py
│   ├── gabor.py
│   ├── spectrum.py
│   ├── features.py
│   ├── classify.py
│   ├── postprocess.py
│   ├── track.py            interrupções
│   ├── steps.py            degraus (extra)
│   ├── realtime.py         laço de vídeo, sobreposição, FPS
│   └── evaluate.py         matriz de confusão, figuras
├── notebooks/
│   └── exploracao.ipynb    testes de parâmetros e figuras do relatório
├── outputs/
│   ├── images/
│   └── videos/
├── report/                 relatorio.pdf (a entregar)
├── requirements.txt
└── README.md
```

## Convenções

- Coordenadas em (linha, coluna), com origem no canto superior esquerdo.
- Parâmetros numéricos ficam em `src/config.py`, nunca soltos no código.
- Rótulos: 0 = comum, 1 = direcional, 2 = alerta.
- Cada integrante trabalha na própria branch (`beatriz/…`, `fellype/…`, `georgiana/…`); só entra na `main` o que foi testado.
- Mudanças nas assinaturas das funções são avisadas no grupo.

## TODO (Beatriz): antes da entrega

- [ ] Atualizar as instruções de execução
- [ ] Incluir os resultados e as limitações do sistema
