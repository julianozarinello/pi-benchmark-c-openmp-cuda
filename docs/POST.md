# O que muda ao calcular PI com Serial, OpenMP e CUDA?

Uma mesma série matemática pode ser executada de formas muito diferentes.
Neste projeto, implementei o cálculo de PI pela série de Leibniz em C, com
três caminhos: serial, OpenMP na CPU e CUDA na GPU. A pergunta é: **quanto
tempo cada estratégia leva para realizar a mesma quantidade de trabalho?**

O código e os dados estão no
[repositório público](https://github.com/julianozarinello/pi-benchmark-c-openmp-cuda).

## A matemática permanece igual

$$
\pi_N = 4\sum_{k=0}^{N-1}\frac{(-1)^k}{2k+1}
$$

Cada execução recebe a mesma quantidade `N` de termos e usa precisão `double`.
Leibniz converge lentamente, mas seus termos podem ser calculados de forma
independente. Isso permite distribuir o trabalho e estudar o custo de somar
os resultados parciais.

O objetivo é comparar estratégias de execução. A série não foi escolhida por
ser o método mais eficiente para calcular muitos dígitos de PI.

## Serial: um acumulador na CPU

O caminho serial percorre todos os índices em um único thread:

```c
for (uint64_t k = 0; k < terms; ++k)
    sum += pi_term(k);
```

É a referência da comparação. Não há distribuição de trabalho nem redução
entre threads; há uma sequência de somas no acumulador `sum`.

## OpenMP: dividir as faixas e reunir as somas

No OpenMP, threads da CPU recebem faixas de índices por `schedule(static)`.
Cada thread acumula sua parte e a redução `reduction(+:sum)` reúne os valores.

Este é o trecho central, simplificado a partir da implementação:

```c
#pragma omp parallel for num_threads(threads) schedule(static) reduction(+:sum)
for (uint64_t k = 0; k < terms; ++k)
    sum += pi_term(k);
```

O ganho depende dos recursos realmente disponíveis. Criar uma região paralela,
coordenar os threads e reduzir as somas tem custo. Com pouco trabalho, esse
custo pode superar a economia obtida pela execução simultânea.

## CUDA: distribuir entre blocos da GPU

CUDA usa uma hierarquia diferente: a CPU lança kernels e a GPU executa blocos
de threads. Nesta implementação, cada bloco tem 256 threads. Um laço com passo
da grade permite cobrir todos os termos mesmo quando `N` supera o número de
threads lançados:

```cuda
for (uint64_t k = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
     k < terms; k += (uint64_t)blockDim.x * gridDim.x)
    sum += pi_term(k);
```

Depois há uma redução em memória compartilhada por bloco e novas etapas para
reunir os blocos. O resultado final volta à CPU. Os termos são gerados na GPU;
não é necessário copiar um vetor de entrada com a série.

Muitos threads lançados não significam o mesmo número de núcleos físicos
executando simultaneamente. O desempenho também depende da capacidade de
cálculo em dupla precisão (FP64) da GPU, que varia entre modelos.

## As diferenças, lado a lado

| | Serial | OpenMP | CUDA |
|---|---|---|---|
| Processador | CPU | CPU | GPU NVIDIA |
| Distribuição | Um thread | Faixas entre threads | Blocos e passo da grade |
| Soma final | Acumulador único | Redução OpenMP | Redução por bloco e entre blocos |
| Custos de coordenação | Sem redução paralela | Região paralela e sincronização | Lançamentos, reduções e retorno do resultado |
| Principal cuidado | Serve de referência | Threads devem corresponder aos recursos disponíveis | Medir a operação completa, além dos kernels |

## Medir de forma comparável

Cada configuração faz um aquecimento completo e depois nove repetições.
O resumo usa mediana e faixa mínimo–máximo. O relógio é monotônico, e impressão
de resultados e gravação dos arquivos ficam fora da medição.

Para CUDA, a comparação principal inclui os lançamentos, todas as reduções e
a cópia final para a CPU. Contexto, buffers e eventos são preparados antes.
Portanto, é o tempo de uma operação com recursos preparados, e não o custo de
iniciar um processo CUDA a frio. O intervalo de eventos da GPU aparece
separadamente; ele não substitui o tempo total no cálculo do speedup.

As métricas respondem a perguntas diferentes:

- **Mediana:** quanto tempo o método demorou nesta coleta?
- **Speedup:** quantas vezes o tempo serial cabe no tempo do método?
- **Redução percentual:** qual fração do tempo serial foi economizada?
- **Eficiência CPU:** qual o speedup por thread efetivo de OpenMP?
- **Erro absoluto:** quão próximo o resultado está da referência `double` de PI?

Por exemplo, passar de 100 ms para 40 ms significa **2,5× de speedup e 60% de
redução do tempo**. Esses valores são um exemplo de cálculo, não um resultado
experimental do projeto.

## O que os dados mostraram na CPU

![Resultados medidos: tempos e speedup](images/comparacao.svg)

Nesta coleta, a VM expõe 3 CPUs lógicas, mas tem quota de processamento
equivalente a 2 CPUs. O nome do processador informado pelo sistema é AMD EPYC
9V45 96-Core Processor; isso não significa que a VM tenha 96 cores dedicados.
Usei GCC 14.2.0, otimização `-O3`, OpenMP e afinidade por cores.

Para **100 milhões de termos**:

| Método | Mediana | Speedup | Redução do tempo | Eficiência CPU |
|---|---:|---:|---:|---:|
| Serial | 108,761 ms | 1,00× | Referência | 100,0% |
| OpenMP com 1 thread | 111,712 ms | 0,97× | −2,7% | 97,4% |
| OpenMP com 2 threads | 95,726 ms | 1,14× | +12,0% | 56,8% |
| OpenMP com 4 threads | 75,860 ms | 1,43× | +30,3% | 35,8% |
| CUDA | Não medido | — | — | Não se aplica |

O caminho OpenMP com 1 thread ficou próximo do serial, com custo adicional.
Com 4 threads, o tempo caiu cerca de 32,9 ms, mas o ganho ficou longe de 4×.
Ao passar de 2 para 4 threads, a eficiência por thread caiu.

Com apenas **10 mil termos**, OpenMP com 4 threads levou cerca de 59,47 µs,
contra 9,40 µs do serial: speedup de **0,16×**, ou aproximadamente 6,3 vezes
o tempo serial. Nesse tamanho, paralelizar foi mais lento.

O comportamento também não foi monotônico: com 100 mil termos, OpenMP com 2
threads chegou a 1,95×, enquanto com 100 milhões ficou em 1,14×. Há custos de
coordenação, quota, afinidade, escalonamento e carga concorrente. A coleta
não isola a contribuição de cada fator, portanto não atribuo essa queda a
uma causa única nem generalizo os números para outras máquinas.

Os métodos deram erro absoluto próximo de `10^-8` no caso de 100 milhões de
termos. Isso é coerente com a convergência lenta da série. A ordem das somas
paralelas muda o arredondamento, então os últimos dígitos não precisam coincidir.

## E o resultado CUDA?

A implementação CUDA passou pela compilação automatizada no GitHub Actions.
O ambiente da coleta não tem uma GPU NVIDIA disponível, portanto **ainda não
há medição CUDA nem afirmação de que a GPU venceu a CPU**.

O coletor aceita `--cuda` em uma máquina compatível. Ao receber dados reais,
os gráficos incluem a curva e a barra CUDA automaticamente. Sem execução
válida, o coletor interrompe a coleta em vez de estimar números GPU.

## Como reproduzir e ampliar

O [README](../README.md#gerar-sua-própria-comparação-e-os-gráficos) contém os
comandos de compilação, coleta e exportação PNG/SVG. Os
[dados desta coleta](results/cloud-cpu/summary.csv), o
[contexto de hardware e compilação](results/cloud-cpu/metadata.json) e os
[logs e CSVs por configuração](results/cloud-cpu/raw) estão versionados.

Para ampliar o estudo, vale medir numa máquina dedicada, variar o número de
threads e de termos, alternar a ordem das configurações entre coletas e
comparar GPUs com capacidades FP64 diferentes. Mínimo–máximo mostra dispersão
observada, não um intervalo de confiança estatístico.

O resultado mais útil deste experimento é enxergar a relação entre trabalho,
coordenação e recursos disponíveis: **mais paralelismo só vira menos tempo
quando o ganho compensa os custos de distribuir e reunir o trabalho**.
