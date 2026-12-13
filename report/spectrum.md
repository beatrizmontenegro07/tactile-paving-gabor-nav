# Documento de detalhamento do espectro de potência para consulta do Grupo

## Espectro de potência 2D (`power_spectrum`)

A função `power_spectrum` recebe um bloco da imagem em tons de cinza e mostra
como a intensidade desse bloco varia entre diferentes frequências espaciais.
Em termos simples, ela transforma a imagem do domínio espacial (pixels
organizados por posição) para o domínio da frequência (padrões organizados
pela rapidez com que variam de um pixel para o próximo). O resultado é uma
representação útil para observar a repetição e a orientação das texturas.

### O que a função faz

Primeiro, o bloco é convertido para ponto flutuante (`float64`). Isso permite
fazer os cálculos da transformada sem limitar os valores ao tipo de dado
original da imagem. Em seguida, a função prepara o bloco para que suas bordas
não introduzam variações bruscas artificiais:

1. Subtrai a média dos pixels. Assim, o brilho médio — que corresponde à
   frequência zero — não domina a visualização.
2. Multiplica o bloco por uma janela de Hann 2D, que reduz gradualmente os
   valores perto das bordas. Isso diminui os artefatos causados por tratar um
   bloco finito como se ele se repetisse indefinidamente.
3. Calcula a Transformada de Fourier rápida 2D (FFT), que decompõe o bloco em
   componentes de frequência.
4. Usa `fftshift` para colocar a frequência zero no centro do resultado,
   facilitando a leitura do espectro.
5. Calcula a potência de cada componente e aplica `log1p`, isto é,
   $\log(1+x)$. A escala logarítmica comprime a faixa de valores para que
   componentes fortes e fracos possam ser vistos na mesma figura; `log1p`
   também lida com valores iguais a zero.

Em forma resumida, se $I_w$ é o bloco após remover a média e aplicar a janela,
a função retorna:

$$
P(u,v)=\log\left(1+\left|\mathcal{F}\{I_w\}(u,v)\right|^2\right),
$$

em que $\mathcal{F}$ representa a FFT 2D e $(u,v)$ identifica uma frequência
espacial. A potência é o quadrado do módulo da transformada: ela informa a
intensidade de cada frequência, sem preservar sua fase.

### Como interpretar o espectro

Na figura do espectro, o centro representa frequências baixas, associadas a
variações lentas; quanto mais longe do centro, mais altas são as frequências,
associadas a variações rápidas. Picos afastados do centro indicam frequências
que aparecem com força no bloco. Para imagens reais, os picos periódicos
aparecem em pares simétricos em relação ao centro.

A direção dos picos também é informativa: eles ficam na direção em que a
intensidade da imagem varia. Portanto, para listras paralelas, os picos ficam
aproximadamente perpendiculares às listras. A distância dos picos ao centro
está relacionada à frequência e, inversamente, ao espaçamento entre as
repetições: picos mais distantes indicam um padrão que se repete em intervalos
menores.

O código descreve as seguintes expectativas para as classes do projeto:

- **Piso direcional:** duas faixas de picos simétricos, aproximadamente
  perpendiculares à direção das listras.
- **Piso de alerta:** vários picos, que podem formar uma grade devido às
  repetições em mais de uma direção.
- **Calçada comum:** energia mais espalhada e sem picos tão marcados, quando
  não há uma textura periódica dominante.

Esses formatos são referências para inspecionar os dados, não regras
infalíveis. Iluminação, desgaste, perspectiva, tamanho do bloco e resolução
podem mudar a aparência do espectro. Além disso, uma textura irregular pode
produzir picos, e um padrão real pode não apresentá-los claramente.

### Importância no problema do projeto

O objetivo do sistema é distinguir piso tátil direcional, piso de alerta e
calçada comum para apoiar a navegação de pessoas com baixa visão e ajudar a
identificar interrupções na trilha tátil. A `power_spectrum` ajuda a verificar
se os blocos de cada classe realmente apresentam padrões de frequência e
orientação diferentes. Essa inspeção pode orientar a escolha de parâmetros e
ajudar a entender por que os filtros de Gabor respondem mais a algumas
texturas do que a outras.

No projeto, o espectro é um ramo de apoio para gerar figuras por classe e
conferir o comportamento do Gabor. Ele não faz parte da sequência principal
de classificação em tempo real descrita no README, nem atribui sozinho um
rótulo ao bloco ou detecta uma interrupção. Sua importância está em oferecer
uma forma visual e quantitativa de estudar as texturas que o sistema precisa
distinguir e de apoiar a avaliação dos filtros e dos dados.