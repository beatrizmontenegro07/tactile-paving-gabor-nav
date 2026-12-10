# Filtro de Gabor

A função `gabor_kernel` cria uma pequena matriz de valores, chamada kernel, que pode ser aplicada à imagem. Ela combina uma onda com uma janela gaussiana: a onda representa listras e a janela faz com que os valores diminuam perto das bordas do kernel. O código usa uma grade centrada, com raio de aproximadamente três vezes `sigma`.

Os parâmetros definem o padrão procurado: `lam` controla a distância entre as listras; `theta`, sua orientação; `sigma`, o tamanho da janela; `gamma`, seu alongamento; e `psi`, a fase da onda.

Na prática do projeto, ao aplicar kernels com orientações e distâncias diferentes à imagem do chão, padrões parecidos com cada kernel tendem a produzir respostas mais fortes. Comparar essas respostas ajuda a identificar a orientação e a textura do piso. A função apenas cria um kernel: sozinha, ela não filtra a imagem nem classifica o piso.