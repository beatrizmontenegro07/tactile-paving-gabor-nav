# Dados

Vídeos de piso tátil: dois gravados pelo grupo no campus e dois tirados do YouTube.

**Coleta:** todos · **Organização e rótulos:** Georgiana

## Pastas

| Pasta | Conteúdo | No Git? |
|---|---|---|
| `raw/videos/liepe/` | vídeos gravados pelo grupo | sim |
| `raw/videos/youtube/` | vídeos de terceiros | **não** (ver abaixo) |
| `raw/fotos/` | quadros extraídos dos vídeos | sim |
| `labels/` | blocos rotulados (gabarito) | sim |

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

## Uso de cada fonte (a confirmar com o grupo)

| Fonte | Uso |
|---|---|
| `liepe1` | calibração: quadros rotulados para o gráfico energia × anisotropia e os limiares |
| `liepe2` | teste: matriz de confusão e contagem de interrupções |
| YouTube | casos difíceis (desgaste, outra cor, perspectiva), só qualitativo |

Calibração e teste vêm de vídeos diferentes: quadros vizinhos do mesmo vídeo são quase iguais e deixariam o resultado otimista.

## Rótulos (`labels/`)

Classes: 0 = comum, 1 = direcional, 2 = alerta.

Estrutura proposta, com uma máscara PNG (cada pixel vale 0, 1 ou 2) ao lado de cada quadro:

```
labels/
├── calibracao/   quadros do liepe1
└── teste/        quadros do liepe2
```

A máscara não depende do tamanho do bloco nem da região de interesse: o código calcula a classe de cada bloco pela maioria dos pixels.

## TODO (todos): coleta

- [x] Vídeos caminhando sobre trilha tátil (2 próprios + 2 do YouTube)
- [x] Casos já cobertos: sombra, piso desgastado, cores diferentes (azul, amarelo, vermelho)
- [ ] Vídeo curto com trilha **interrompida ou obstruída** (ex.: mochila sobre a trilha)
- [ ] Pelo menos um **degrau** (só se os degraus não forem cortados)

## TODO (Georgiana): organização

- [ ] Combinar com Beatriz o formato dos arquivos de `labels/`
- [ ] Extrair cerca de 15 quadros espaçados de cada vídeo (`liepe1` e `liepe2`) para `raw/fotos/`, incluindo alerta, sombra e a vaga pintada
- [ ] Rotular os blocos desses quadros
- [ ] Preencher o local exato dos vídeos próprios e as interrupções reais de cada vídeo
- [ ] Preencher os links e as datas de acesso dos vídeos do YouTube
