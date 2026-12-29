# Resultados medidos

CPU: AMD EPYC 9V45 96-Core Processor.
CPUs lógicas visíveis: 3; cpu.max: `200000 100000`.
Repetições: 9; um aquecimento completo por configuração.
Tempos de parede com contexto/buffers CUDA preparados, quando aplicável.

## Maior problema: 100,000,000 termos

| Método | Mediana (ms) | Min–max (ms) | Speedup | Redução do tempo | Eficiência CPU | Erro absoluto |
|---|---:|---:|---:|---:|---:|---:|
| Serial | 108.761 | 104.860–113.641 | 1.00× | +0.0% | 100.0% | 1.00e-08 |
| OpenMP 1T | 111.712 | 108.442–126.460 | 0.97× | -2.7% | 97.4% | 1.00e-08 |
| OpenMP 2T | 95.726 | 83.190–96.894 | 1.14× | +12.0% | 56.8% | 1.00e-08 |
| OpenMP 4T | 75.860 | 73.471–86.547 | 1.43× | +30.3% | 35.8% | 1.00e-08 |

Redução negativa significa que o método demorou mais que o serial.
Eficiência CPU = speedup / threads efetivos; não se aplica à GPU.
As faixas min–max são dispersão observada, não intervalos de confiança.

CUDA: não medido; nenhum resultado GPU foi estimado.

Veja summary.csv, metadata.json e raw/ para auditar os dados.
Máquina compartilhada e quota de CPU podem limitar o ganho; os resultados não são universais.
