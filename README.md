# Benchmark de PI: C, OpenMP e CUDA

[![Verificações](https://github.com/julianozarinello/pi-benchmark-c-openmp-cuda/actions/workflows/ci.yml/badge.svg)](https://github.com/julianozarinello/pi-benchmark-c-openmp-cuda/actions/workflows/ci.yml)

Projeto didático que calcula **a mesma série de Leibniz** de três formas e
compara os tempos de processamento:

- **Serial:** laço sequencial em C11, usando um thread.
- **OpenMP:** laço paralelo em C11 com `schedule(static)` e `reduction(+:sum)`.
- **CUDA:** kernel na GPU com laço de passo da grade e redução em árvore.

O programa mostra PI, erro absoluto, mediana, mínimo, máximo e aceleração
(*speedup*). Os resultados podem ser exportados para CSV. Licença [MIT](LICENSE).

## Série matemática

$$
\pi_N = 4\sum_{k=0}^{N-1}\frac{(-1)^k}{2k+1}
$$

Todas as versões usam os mesmos `N` termos, índices inteiros de 64 bits e
aritmética `double`. O sinal é calculado pela paridade, sem `pow()`.
O erro de truncamento em aritmética exata satisfaz:

$$
|\pi-\pi_N| \leq \frac{4}{2N+1}
$$

Leibniz tem convergência lenta: este projeto serve para estudar paralelismo,
não para calcular bilhões de dígitos de PI. O erro exibido é medido contra
`acos(-1.0)`, uma referência na precisão `double`, e inclui arredondamento.
Como a adição de ponto flutuante não é associativa, as reduções paralelas podem
produzir valores ligeiramente diferentes do serial. Não usamos `fast-math`.

## Requisitos

Para CPU: Linux/POSIX, GCC com OpenMP, GNU Make. Python 3 é necessário apenas
para os testes. Em Debian/Ubuntu, os pacotes são `build-essential` e `python3`.

Para GPU, também são necessários uma GPU NVIDIA compatível, driver e CUDA
Toolkit com `nvcc`, além do compilador C++ de host compatível com o Toolkit.
O código CPU é C11; o arquivo `.cu` usa a extensão CUDA e é compilado por
`nvcc` em modo C++14. CUDA não faz parte do C ISO.

## Compilar e executar

```sh
git clone https://github.com/julianozarinello/pi-benchmark-c-openmp-cuda.git
cd pi-benchmark-c-openmp-cuda
make
./build/pi-bench --terms 100000000 --repeats 5 --threads 4
```

`make` compila apenas CPU e não precisa de CUDA. O backend `all` executa todos
os métodos disponíveis e avisa quando CUDA não está incluído ou não há GPU.

Para comparar os três métodos:

```sh
make cuda
./build/pi-bench-cuda --terms 100000000 --repeats 7 --threads 4
```

A arquitetura CUDA padrão é `sm_75`. Escolha a arquitetura da sua GPU e uma
versão do Toolkit que a suporte. Por exemplo, para uma GPU de capacidade 8.6:

```sh
make clean
make cuda CUDA_ARCH=sm_86
```

Ao trocar flags ou arquitetura, execute `make clean`: Make não detecta mudanças
em variáveis de compilação. A GPU usada é a de índice zero, respeitando
`CUDA_VISIBLE_DEVICES`.

## Opções

| Opção | Padrão | Descrição |
|---|---|---|
| `--terms N` | `10000000` | Quantidade de termos, de 1 a 10¹² |
| `--repeats R` | `5` | Repetições medidas, de 1 a 1000 |
| `--threads T` | Máximo do runtime OpenMP | Threads CPU solicitados, de 1 a 65536 |
| `--backend B` | `all` | `all`, `serial`, `openmp` ou `cuda` |
| `--csv ARQUIVO` | Nenhum | Exporta resumo; sobrescreve o arquivo |
| `--help` | — | Mostra a ajuda |

O número real de threads OpenMP pode ser limitado pelo runtime, por exemplo,
por `OMP_THREAD_LIMIT`. A coluna `Workers` informa o número real utilizado.
Para CUDA, ela informa **threads por bloco**, não o total de threads da GPU:
são 256 por bloco, com até 4096 blocos na primeira etapa.

```sh
mkdir -p results
./build/pi-bench-cuda --terms 100000000 --repeats 7 --threads 8 \
  --csv results/comparacao.csv

# Medir um método isoladamente:
./build/pi-bench --backend openmp --threads 4 --terms 10000000

# Variar o tamanho do problema:
for n in 1000000 10000000 100000000; do
  ./build/pi-bench-cuda --terms "$n" --repeats 7 --threads 4 \
    --csv "results/pi-$n.csv"
done
```

## Como os tempos são medidos

1. CUDA inicializa contexto, buffers e eventos antes das medições.
2. Cada método executa **um aquecimento completo** com os mesmos `N` termos.
3. O programa executa as repetições medidas na ordem serial, OpenMP, CUDA.
4. Os tempos de parede usam `clock_gettime(CLOCK_MONOTONIC)`. A saída e a
   gravação de CSV acontecem fora do intervalo medido.
5. O resumo usa a mediana; com uma quantidade par de repetições, calcula a
   média dos dois tempos centrais. Mínimo e máximo mostram a dispersão.

| Método | Intervalo usado na comparação principal |
|---|---|
| Serial | Soma da série e multiplicação final por 4 |
| OpenMP | Região paralela, distribuição do trabalho, soma, redução e multiplicação final |
| CUDA | Registro dos eventos, lançamentos, todas as reduções, cópia bloqueante do resultado para CPU e multiplicação final |

O tempo principal CUDA é o tempo total **da operação com recursos já
preparados**. Não inclui criação do contexto, alocação/liberação dos buffers
ou compilação inicial de kernels: não representa o custo de uma execução a
frio. Não há vetor de termos para transferir da CPU à GPU; os termos são
calculados diretamente no dispositivo.

CUDA também mostra `kernel_s`, o intervalo entre eventos no stream da GPU,
da primeira soma até a última redução, sem a cópia final. Esse intervalo pode
incluir lacunas entre lançamentos. Ele é uma informação complementar;
o speedup sempre usa o tempo de parede da operação completa.

PI, erro, workers e `kernel_s` pertencem à amostra central ordenada pelo tempo
de parede (a central superior quando há número par de repetições).
`kernel_s` não é uma mediana independente.

$$
\text{speedup} = \frac{\text{mediana serial}}{\text{mediana do método}}
$$

Um valor maior que 1 indica aceleração; menor que 1 indica desaceleração.
Se o serial não for executado, o speedup aparece como `n/a` na tela e vazio
no CSV. O programa não pressupõe que CUDA ou OpenMP sejam mais rápidos:
problemas pequenos sofrem com custos de paralelização; desempenho `double`
na GPU varia muito conforme o modelo.

Para comparações reproduzíveis, registre CPU, GPU, RAM, sistema, compiladores,
driver, flags, threads e carga concorrente. Evite outras tarefas pesadas,
use várias repetições e varie `N`. Não compare tempos de máquinas diferentes
como se fossem uma comparação isolada entre métodos. Para avaliar afinidade,
experimente `OMP_PROC_BIND=true OMP_PLACES=cores` e registre essa configuração.

## CSV

Uma linha por método executado, com ponto como separador decimal e tempos em
segundos. Os campos são:

```text
backend,terms,repeats,workers,pi,abs_error,median_s,min_s,max_s,speedup,kernel_s
```

`kernel_s` fica vazio para métodos CPU; speedup fica vazio sem referência serial.
O diretório do arquivo deve existir. Se houver falha de execução ou escrita,
o programa retorna erro e o arquivo pode estar parcial; descarte-o nesse caso.

## Testes e integração contínua

```sh
make test          # testes funcionais serial/OpenMP, sem bibliotecas Python extras
make test-cuda     # mesmos testes incluindo GPU; requer hardware NVIDIA e driver
```

Os testes conferem a série contra uma soma de referência com `math.fsum`, o
limite do erro de truncamento com tolerância numérica, intervalos das medições,
speedup, CSV e rejeição de argumentos inválidos. Os tamanhos incluem caudas de
bloco, múltiplas etapas de redução e o passo da grade CUDA. Os testes não impõem
metas de desempenho, que dependem do hardware.

O GitHub Actions compila e testa CPU com avisos tratados como erros e **compila**
CUDA em uma imagem do Toolkit. O runner hospedado não executa kernels porque
não tem GPU. Execute `make test-cuda` em uma máquina NVIDIA para validar o
resultado e medir o desempenho CUDA.

## Organização

```text
include/pi.h              Expressão da série e interface dos backends
src/cpu.c                 Serial, OpenMP e relógio monotônico
src/cuda.cu               Soma CUDA e redução em múltiplas etapas
src/main.c                CLI, aquecimento, medições, estatísticas e CSV
tests/test_benchmark.py   Testes funcionais e numéricos
Makefile                  Build CPU e CUDA independente
.github/workflows/ci.yml  Verificações automáticas
```
