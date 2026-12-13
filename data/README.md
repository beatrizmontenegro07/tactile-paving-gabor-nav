# Dados

Vídeos de piso tátil: dois gravados pelo grupo no campus e dois tirados do YouTube.

**Coleta:** todos · **Organização e rótulos:** Georgiana

## Pastas

| Pasta | Conteúdo | No Git? |
|---|---|---|
| `raw/videos/liepe/` | vídeos gravados pelo grupo | sim |
| `raw/videos/youtube/` | vídeos de terceiros | **não** (ver abaixo) |
| `raw/fotos/calibracao/`, `raw/fotos/teste/` | quadros extraídos dos vídeos do grupo | sim |
| `raw/fotos/youtube/` | quadros extraídos dos vídeos de terceiros | **não** |
| `labels/` | anotações e máscaras (gabarito) | sim |

## Vídeos

| Arquivo | Origem | Resolução | Duração | Condições
|---|---|---|---|---|
| `liepe/liepe1.mp4` | grupo, Centro de Informática (UFPB) | 576×1024, 30 fps | 83 s | piso azul, direcional e alerta, câmera quase vertical, fim de trilha |
| `liepe/liepe2.mp4` | grupo, Centro de Informática (UFPB) | 576×1024, 30 fps | 116 s | piso azul, alerta em L, sombra forte, vaga pintada de azul sem textura, trilha que termina na porta |
| `youtube/piso-desgastado.mp4` | YouTube, "Diário do Logan #53 – Piso Tátil, Posicionamento e Controle de Ritmo em local aberto" (adestradorcego) | 720×1280, 30 fps | 90 s | piso amarelo muito desgastado, câmera inclinada |
| `youtube/piso.mp4` | YouTube, "pista tátil para cegos, não fique no caminho." (repostagem do TikTok) | 352×640, 30 fps | 26 s | piso vermelho, câmera inclinada, marca d'água |

### Vídeos do YouTube

Os vídeos do YouTube têm direitos autorais de terceiros. Por isso ficam no `.gitignore` e cada integrante baixa a própria cópia, salvando com o nome da tabela em `raw/videos/youtube/`.

| Arquivo | Link |
|---|---|
| `piso-desgastado.mp4` | https://youtube.com/shorts/0qEykB7u9hY?is=qgqylcbia5OpUfEu |
| `piso.mp4` | https://youtube.com/shorts/KOX_L1FTQ24?is=NCMFyHq-adQkrTm3 |

No relatório, os quadros desses vídeos aparecem só como exemplo qualitativo, com citação da fonte.

## Uso de cada fonte

| Conjunto | Fonte | Quadros | Blocos comum / direcional / alerta | Uso |
|---|---|---|---|---|
| `calibracao` | `liepe1` | 16 | 2162 / 632 / 326 | gráfico energia × anisotropia e limiares |
| `teste` | `liepe2` | 18 | 2524 / 569 / 417 | matriz de confusão |
| `youtube` | `piso-desgastado` (12) e `piso` (6) | 18 | 2595 / 667 / 248 | casos difíceis: desgaste, outra cor, perspectiva |

Calibração e teste vêm de vídeos diferentes: quadros vizinhos do mesmo vídeo são quase iguais e deixariam o resultado otimista. Os blocos contados são os da região de interesse. Como a classe comum é a maioria, relatar a acurácia **por classe**, e não só a geral.

## Rótulos (`labels/`)

Classes: 0 = comum, 1 = direcional, 2 = alerta.

```
labels/
├── anotacoes.json   vídeo, número do quadro, conjunto e polígonos
├── calibracao/      máscaras PNG (cada pixel vale 0, 1 ou 2)
├── teste/
└── youtube/
```

Nome dos arquivos: `<vídeo>_f<número do quadro>`, igual na foto (`.jpg`) e na máscara (`.png`).

Para gerar tudo de novo a partir dos vídeos: `python -m src.dataset`. Para corrigir um rótulo, editar o polígono em `anotacoes.json` e rodar o comando. Quem não tem os vídeos do YouTube só fica sem as fotos desse conjunto.

Como usar no código:

```python
from src.dataset import block_labels, load_split

for name, image, mask in load_split("calibracao"):
    true_labels = block_labels(mask, config.BLOCK_SIZE)  # mesma grade de classify_blocks
```

**Como foram feitos.** São rótulos semiautomáticos. Nos vídeos do grupo, a cor azul dá o contorno do piso, e polígonos manuais separam o alerta e o que é só tinta, sem relevo (vaga, tampa). Nos do YouTube, só polígonos. O sistema trabalha em cinza, então usar a cor no gabarito não favorece o resultado.

Regras adotadas:

- piso desgastado continua com a classe original, mesmo sem tinta;
- vaga e tampa pintadas de azul, sem relevo, são comum;
- pé e perna sobre a trilha são comum.

A máscara não depende do tamanho do bloco nem da região de interesse: o código calcula a classe de cada bloco pela maioria dos pixels.

## Interrupções reais

Contadas só quando aparecem na região de interesse (metade inferior do quadro).

| Vídeo | Interrupções | Onde |
|---|---|---|
| `liepe1` | 1 | 75,5 s a 76,8 s: tampa pintada de azul, sem relevo |
| `liepe2` | 0 | a trilha sempre termina ou vira em piso de alerta |
| `piso-desgastado` | 0 | travessia de rua (52 s a 57 s) começa e termina em alerta. De 21 s a 36 s o piso está muito gasto e pode gerar aviso |
| `piso` | 0 | |

Nos trechos em que a câmera sai da trilha (`piso-desgastado`, 66 s a 74 s e depois de 83 s), um aviso não deve contar como acerto nem como erro.

## Degraus reais

Só `piso-desgastado`: descida do meio-fio em 50,5 s a 52,6 s e subida em 56,6 s a 59,2 s.

Resultado de `detect_step` com `confirm_step` nos quatro vídeos, quadro a quadro: 2 de 2 degraus sinalizados e 5 alarmes falsos em 315 s (`liepe1` em 10,8 s e 76,3 s; `piso-desgastado` em 44,1 s, 67,2 s e 67,9 s). As causas são faixa de alerta atravessada, borda de tampa, junta de calçada e muro. Os parâmetros foram escolhidos nesses mesmos vídeos, então o resultado é otimista.

## TODO (todos): coleta

- [x] Vídeos caminhando sobre trilha tátil (2 próprios + 2 do YouTube)
- [x] Casos já cobertos: sombra, piso desgastado, cores diferentes (azul, amarelo, vermelho)
- [ ] **Vídeo próprio com trilha interrompida ou obstruída**, que não seja o de calibração (ex.: mochila sobre a trilha, 2 ou 3 falhas). Hoje só há 1 interrupção real, e ela está no vídeo de calibração: não dá para montar a tabela de acertos e perdas
- [ ] Vídeo próprio curto com 2 ou 3 **degraus** (só se os degraus não forem cortados). Os 2 que existem vêm do YouTube e foram usados para escolher os parâmetros

## TODO (Georgiana): organização

- [x] Extrair os quadros de cada vídeo para `raw/fotos/`
- [x] Rotular os quadros
- [x] Anotar as interrupções reais de cada vídeo
- [ ] Conferir as máscaras, principalmente as divisas entre alerta e direcional
- [ ] Confirmar com Beatriz o formato de `labels/`
- [ ] Preencher o local exato dos vídeos próprios
- [ ] Preencher as datas de acesso dos vídeos do YouTube
