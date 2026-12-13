# Documento de detalhamento das funções matemáticas de Gabor para consulta do Grupo

## Filtro de Gabor (gabor_kernel)

A função `gabor_kernel` cria uma pequena matriz de valores, chamada kernel, que pode ser aplicada à imagem. Ela combina uma onda com uma janela gaussiana: a onda representa listras e a janela faz com que os valores diminuam perto das bordas do kernel. O código usa uma grade centrada, com raio de aproximadamente três vezes `sigma`.

Os parâmetros definem o padrão procurado:   
- `lam` controla a distância entre as listras;
- `theta`, sua orientação;
- `sigma`, o tamanho da janela;
- `gamma`, seu alongamento;
- `psi`, a fase da onda.

Na prática do projeto, ao aplicar kernels com orientações e distâncias diferentes à imagem do chão, padrões parecidos com cada kernel tendem a produzir respostas mais fortes. Comparar essas respostas ajuda a identificar a orientação e a textura do piso. A função apenas cria um kernel: sozinha, ela não filtra a imagem nem classifica o piso.

## Criação dos Bancos (build_bank)

### Por que criar um banco de kernels?

Uma única função de Gabor procura um tipo específico de padrão local: uma
orientação e um espaçamento entre listras. O piso, porém, pode aparecer em
direções diferentes e as suas marcas podem ter espaçamentos diferentes na
imagem. Por isso, `build_bank` cria várias versões do kernel, combinando cada
orientação com cada escala configurada.

Matematicamente, cada kernel é definido por:

$$
G_{\lambda,\theta,\sigma,\gamma,\psi}(x,y)
=
\exp\left(-\frac{x'^2+\gamma^2y'^2}{2\sigma^2}\right)
\cos\left(\frac{2\pi x'}{\lambda}+\psi\right),
$$

com as coordenadas rotacionadas

$$
x'=x\cos\theta+y\sin\theta,\qquad
y'=-x\sin\theta+y\cos\theta.
$$

O cosseno cria as faixas claras e escuras do filtro. A exponencial gaussiana
reduz os pesos longe do centro, de modo que cada kernel analisa uma vizinhança
limitada da imagem. A rotação faz o padrão responder a uma direção escolhida.
No código, `theta` é a direção em que o cosseno varia, perpendicular às faixas:
por exemplo, `theta = 0°` responde a faixas verticais.

### Como `build_bank` organiza as combinações

Seja $\Theta$ a lista de orientações em graus de
`config.ORIENTATIONS_DEG`, e $\Lambda$ a lista de comprimentos de onda em
pixels de `config.LAMBDAS`. O banco corresponde ao produto dessas listas:

$$
\mathcal{B}
=
\left\{
G_{\lambda_j,\,\theta_i,\,\sigma,\,\gamma,\,\psi}
\;|\;
\theta_i=\operatorname{rad}(\Theta_i),\
\Theta_i\in\Theta,\
\lambda_j\in\Lambda
\right\}.
$$

`build_bank` percorre primeiro as orientações e, para cada uma, percorre todos
os valores de $\lambda$. Assim, `bank[i][j]` contém o kernel da orientação
`config.ORIENTATIONS_DEG[i]` e do comprimento de onda `config.LAMBDAS[j]`.
Todos os kernels compartilham `SIGMA`, `GAMMA` e `PSI`; o que muda entre eles é
a orientação ou a escala.

Por exemplo, a configuração atual tem quatro ângulos (`0°`, `45°`, `90°` e
`135°`) e dois comprimentos de onda (`12` e `18` pixels, ambos provisórios).
Isso gera $4\times2=8$ kernels: duas escalas para cada orientação. Os ângulos
são convertidos para radianos antes da chamada a `gabor_kernel` — por exemplo,
`90°` corresponde a $\pi/2$. Se a quantidade de orientações ou de escalas
mudar em `config.py`, o número de kernels acompanha essa alteração; não é
necessário fixar o banco em quatro orientações ou duas escalas.

O comprimento de onda $\lambda$ representa o período espacial da onda do
kernel: em termos simples, quantos pixels há entre repetições do padrão. Ele
ajuda a selecionar marcas com espaçamentos diferentes. Como está em pixels,
seu valor depende do tamanho e do pré-processamento da imagem; não representa
diretamente uma distância física no piso. `SIGMA` controla a extensão da
janela gaussiana e, neste código, define um raio de aproximadamente
$3\sigma$ pixels para a matriz do kernel. `GAMMA` controla o alongamento dessa
janela, e `PSI` desloca a fase do cosseno. Esses parâmetros também influenciam
o padrão ao qual cada kernel responde e devem ser calibrados com imagens
representativas já pré-processadas.

### Como o banco ajuda a analisar o piso

Criar os kernels ainda não analisa a imagem: prepara um conjunto ordenado de
filtros para a etapa seguinte. Ao aplicar um kernel à imagem em uma posição,
os pixels da vizinhança são multiplicados pelos pesos do kernel e somados.
Essa soma é uma resposta local. Um padrão com listras e espaçamento parecidos
com os do kernel tende a produzir uma resposta de maior magnitude; um padrão
diferente tende a produzir uma resposta menor. Repetir a operação em todas as
posições gera um mapa de respostas para aquele kernel.

Ter várias orientações permite verificar se a textura é mais forte em uma
direção do que nas outras. Ter várias escalas permite procurar espaçamentos
diferentes sem escolher um único tamanho de listra como se fosse adequado a
todas as imagens. Essas duas comparações são úteis para o problema do projeto:

- o piso direcional tem barras predominantemente alinhadas, então espera-se
  que certas orientações respondam mais do que as demais;
- o piso de alerta tem relevos em várias direções, então pode gerar respostas
  mais distribuídas entre as orientações;
- uma região de calçada comum pode gerar respostas menores, se tiver menos
  textura semelhante aos padrões procurados.

Esses comportamentos são expectativas a verificar nos dados, não garantias:
perspectiva, iluminação, resolução, desgaste e escala aparente podem alterar
as respostas. Por isso, os parâmetros e os limiares precisam ser avaliados
com exemplos pré-processados e rotulados.

## Cálculo do Mapa de Energia (gabor_energy):
A função `gabor_energy` aplica os kernels do banco à imagem em tons de cinza e
resume a intensidade das respostas em mapas de energia, um para cada
orientação. Em cada pixel, uma energia alta indica que a vizinhança tem uma
textura mais parecida com o padrão procurado por aquela orientação. O
suavizamento reduz variações locais, e, entre as escalas, é mantida a resposta
mais forte para que uma escala compatível não seja diluída por outra.

Esses mapas ajudam a comparar a presença e a direção das texturas do piso.
Assim, fornecem informações para as etapas seguintes distinguirem o piso tátil
direcional, o piso de alerta e a calçada comum. Essa análise é importante para
o objetivo do projeto: apoiar a navegação de pessoas com baixa visão e
identificar possíveis interrupções na trilha tátil. A energia, por si só, não
classifica o piso; ela é uma das informações usadas pelo restante do sistema.